"""Tinker HTTP routes and the node daemon's msgpack RPC."""

import asyncio
import contextlib
import time
import uuid
from functools import partial

import msgspec
import uvicorn
from fastapi import APIRouter, Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel

from tinyrl import wire
from tinyrl.api.resources import check_ttl, install_resources, required
from tinyrl.control import estimator
from tinyrl.control.controller import TICK_MS, Controller
from tinyrl.control.db import COUNTERS, SessionFinishedError
from tinyrl.control.samples import QueueFullError, RequestGoneError
from tinyrl.helpers import getenv, logger
from tinyrl.types import SAVE_KINDS, DisplacedError, FencedError, NodeStatus, Op, Role, Run, parse_uri

WAIT = getenv("WAIT", 30.0)  # how long retrieve_future waits for a reply; the SDK gives up after 45s
CKPT_TTL = getenv("CKPT_TTL", 0)  # default TTL for unowned saves (>= 3600s; 0 keeps until deleted)
ERRORS = {
  ValueError: 400,
  KeyError: 400,
  LookupError: 404,
  FencedError: 409,
  DisplacedError: 410,
  RequestGoneError: 410,
  SessionFinishedError: 410,
  QueueFullError: 429,
}


class NewTrainerReq(BaseModel):
  session_id: str | None = None
  model_seq_id: int | None = None
  user_metadata: dict | None = None
  base_model: str | None = None


class CreateModelReq(NewTrainerReq):
  base_model: str
  lora_config: dict | None = None


class LoadWeightsReq(NewTrainerReq):
  path: str
  model_id: str | None = None
  seq_id: int | None = None
  optimizer: bool = False


class ModelReq(BaseModel):
  model_id: str
  seq_id: int | None = None


class SaveReq(ModelReq):
  path: str | None = None
  sampling_session_seq_id: int | None = None
  ttl_seconds: int | None = None


class SamplingReq(BaseModel):
  sampling_session_id: str | None = None
  base_model: str | None = None
  model_path: str | None = None
  session_id: str | None = None


def ckpt_uri(run: str, kind: str, name: str) -> str:
  uri = name if name.startswith("tinker://") else f"tinker://{run}/{kind}/{name}"
  _, cid = parse_uri(uri)
  if not cid.partition("/")[2]:
    raise ValueError(f"bad checkpoint name {name}")
  return uri


def install_methods(api: APIRouter, controller: Controller, *, inference_only: bool):
  db = controller.db

  async def reject_training():
    raise HTTPException(403, "This gateway is reserved for inference. Send training requests to the batch gateway.")

  training = APIRouter(dependencies=[Depends(reject_training)] if inference_only else [])

  def require_run(run_id):
    return required(controller.model(run_id) if run_id else None, f"no model {run_id}")

  def submit(run, op, body, seq_id=None, cost=1, **options):
    run_id = run.id if isinstance(run, Run) else run
    key = controller.submit_command(run, op, body, seq_id, cost, **options)
    return {"request_id": required(key, f"no model {run_id}"), "model_id": run_id}

  async def make_sampler(
    base_model: str | None, model_path: str | None, session_id: str = "", *, producer: Run | None = None
  ) -> Run:
    path = model_path or None
    train_run_id = parse_uri(path)[0] if path else None
    source = producer or (controller.model(train_run_id) if train_run_id else None)
    base = (source.base if source else None) or base_model
    lora = source.rank > 0 if source else not path
    if path and not producer and (checkpoint := db.get_checkpoint(path)):
      base, lora = checkpoint.sampling_model(base, lora)
    if not base:
      raise ValueError("could not resolve base_model" if path else "base_model required when model_path is None")
    session_meta = db.session_metadata(session_id) if session_id else {}
    account = str((source.account if source else "") or session_meta.get("openrl.account") or "")
    gpus = await asyncio.to_thread(estimator.gpus, base, "vllm")
    db.require_open_session(session_id)
    sid = f"samp-{uuid.uuid4().hex[:12]}"
    exclusive = bool(source and source.exclusive)
    placement = dict(exclusive=exclusive, train_run=train_run_id, gpus=gpus, account=account)
    return Run(sid, base, int(lora), session_id, path, role=Role.SAMPLER, **placement)

  async def make_trainer(run_id: str, req: NewTrainerReq, base_model: str, lora: dict, rank=None) -> Run:
    session = req.session_id or ""
    if "/" in session:
      raise ValueError("session_id must not contain '/'")
    meta = db.session_metadata(session) | (req.user_metadata or {})
    if rank is None:
      rank = 0 if meta.get("openrl.fine_tuning_type") == "full" else int(lora.get("rank", 16))
    width = meta.get("openrl.gpus")
    if width is None:
      width = 1 if rank else await asyncio.to_thread(estimator.gpus, base_model, "full")
    gpus = int(width)
    if gpus < 1:
      raise ValueError(f"openrl.gpus must be at least 1, got {gpus}")
    db.require_open_session(session)
    exclusive, account = str(meta.get("openrl.exclusive")).lower() == "true", str(meta.get("openrl.account") or "")
    return Run(run_id, base_model, rank, session, None, lora, exclusive, gpus=gpus, account=account)

  @training.post("/create_custom_loss")
  async def create_custom_loss(req: dict):
    req_id, _ = controller.create_custom_loss(req["session_id"], int(req["custom_loss_seq_id"]), req)
    return {"request_id": req_id}

  @api.post("/session_heartbeat")
  async def session_heartbeat(session_id: str = Body(embed=True)):
    db.heartbeat_session(session_id)
    return {"type": "session_heartbeat"}

  @training.post("/create_model")
  async def create_model(req: CreateModelReq):
    numbered = req.session_id and req.model_seq_id is not None
    run_id = f"{req.session_id}-{req.model_seq_id}" if numbered else str(uuid.uuid4())
    run = await make_trainer(run_id, req, req.base_model, req.lora_config or {})
    return submit(run, Op.CREATE_MODEL, {}, -1 if numbered else None)

  @api.post("/get_info")
  async def get_info(req: ModelReq):
    rec = require_run(req.model_id)
    model = dict(model_name=rec.base, tokenizer_id=rec.base)
    return dict(
      type="get_info", model_id=rec.id, model_name=rec.base, is_lora=True, lora_rank=rec.rank or 16, model_data=model
    )

  @training.post("/forward_backward")
  async def forward_backward(request: Request):
    body = await request.body()
    req = wire.parse(body)
    refs = wire.referenced_sequences(req) if req.loss_fn == "stable_reinforce" else None
    loss_id = None
    if req.loss_fn == "custom":
      loss_id = wire.loss_config(req).get("loss_id")
      if not isinstance(loss_id, str) or (spec := controller.get_custom_loss(loss_id)) is None:
        raise ValueError(f"unknown custom loss_id {loss_id!r}")
      rec = require_run(req.model_id)
      if rec.session and spec.get("session_id") and spec["session_id"] != rec.session:
        raise ValueError(f"custom loss {loss_id!r} belongs to another session")
    return submit(
      req.model_id, Op.FORWARD_BACKWARD, body, req.seq_id or None, wire.cost(req), uri=loss_id, stability_refs=refs
    )

  @training.post("/optim_step")
  async def optim_step(model_id: str = Body(), seq_id: int | None = Body(None), adam_params: dict = Body({})):
    return submit(model_id, Op.OPTIM_STEP, {"adam_params": adam_params}, seq_id)

  async def save_weights(op: Op, req: SaveReq):
    for_sampler = op == Op.SAVE_WEIGHTS_FOR_SAMPLER
    if for_sampler and (existing := controller.seen_request(req.model_id, req.seq_id)):
      return {"request_id": existing, "model_id": req.model_id}
    owned = for_sampler and (req.path is None or req.sampling_session_seq_id is not None)
    step = req.sampling_session_seq_id if req.sampling_session_seq_id is not None else req.seq_id
    name = req.path or f"step-{step if step is not None else time.time_ns()}"
    ttl = req.ttl_seconds if req.ttl_seconds is not None or owned else CKPT_TTL or None
    args = {"uri": ckpt_uri(req.model_id, SAVE_KINDS[op], name), "ttl_seconds": check_ttl(ttl)}
    sampler = None
    if owned:
      source = require_run(req.model_id)
      sampler = await make_sampler(source.base, args["uri"], source.session, producer=source)
      args.update(sampling_session_id=sampler.id, owned=True)
    return submit(req.model_id, op, args, req.seq_id, sampler=sampler)

  for op in SAVE_KINDS:
    training.post(f"/{op}", name=op)(partial(save_weights, op))

  @training.post("/load_weights")
  async def load_weights(req: LoadWeightsReq):
    model_id, seq_id = req.model_id, req.seq_id
    target = model_id
    if model_id is None:
      if not req.session_id or req.model_seq_id is None:
        raise ValueError("load_weights requires model_id or session_id and model_seq_id")
      model_id, seq_id = f"{req.session_id}:train:{req.model_seq_id}", -1
      if existing := controller.seen_request(model_id, seq_id):
        return {"request_id": existing, "model_id": model_id}
      if (ckpt := db.get_checkpoint(req.path)) is None:
        raise LookupError(f"no checkpoint at {req.path}")
      base, rank, lora = db.definition(ckpt)
      base = req.base_model or base
      if not base or rank is None:
        raise ValueError(f"checkpoint {req.path} does not identify its base model and rank")
      target = await make_trainer(model_id, req, base, lora, rank)
    uri = ckpt_uri(model_id, "weights", req.path)
    return submit(target, Op.LOAD_WEIGHTS, {"uri": uri, "optimizer": req.optimizer}, seq_id, uri=uri)

  @api.post("/weights_info")
  async def weights_info(tinker_path: str = Body(embed=True)):
    meta = ckpt.meta if (ckpt := db.get_checkpoint(tinker_path)) else {}
    if "base" not in meta:
      raise HTTPException(404, f"no checkpoint {tinker_path} that names its base model")
    rank = int(meta.get("rank") or 0)
    return {"base_model": meta["base"], "is_lora": True, "lora_rank": rank or 16} | (
      meta.get("flags", {}) if rank else {}
    )

  @training.post("/delete_model")
  async def delete_model(req: ModelReq):
    submit(req.model_id, Op.DELETE_MODEL, {}, req.seq_id)
    return {"status": "ok"}

  api.include_router(training)

  @api.post("/retrieve_future")
  async def retrieve_future(request_id: str = Body(embed=True)):
    if (reply := await controller.wait_for_reply(request_id, WAIT)) is None:
      return {"type": "try_again", "request_id": request_id, "queue_state": controller.queue_state(request_id)}
    return Response(reply.body, media_type=reply.content_type)

  @api.post("/cancel_future")
  async def cancel_future(request_id: str = Body(embed=True)):
    controller.cancel_request(request_id)
    return {"status": "ok"}

  @api.post("/retrieve_futures")
  async def retrieve_futures(req: dict):
    target = req.get("target") or {}
    if not (sid := target.get("sampling_session_id")):
      raise ValueError("target.sampling_session_id is required")
    timeout = WAIT if req.get("timeout") is None else float(req["timeout"])
    clone, after = int(target.get("cloned_sampler_id") or 0), int(req.get("prev_cursor") or 0)
    retrieved = req.get("retrieved_request_ids") or ()
    items, cursor = await controller.retrieve_futures(sid, clone, after, timeout, retrieved)
    return {"completions": items, "cursor": cursor}

  @api.post("/create_sampling_session")
  async def create_sampling_session(req: SamplingReq):
    run = req.sampling_session_id and controller.model(req.sampling_session_id)
    if not run:
      run = await make_sampler(req.base_model, req.model_path, req.session_id or "")
      controller.create_run(run)
    return {"type": "create_sampling_session", "sampling_session_id": run.id}

  @api.post("/join_sampling_session")
  async def join_sampling_session(req: SamplingReq):
    require_run(req.sampling_session_id)
    return dict(type="join_sampling_session", client_counter=controller.join_sampling_session(req.sampling_session_id))

  @api.post("/asample")
  async def asample(request: Request):
    body = msgspec.json.decode(await request.body())
    job = wire.sample_options(body)
    sampler = body.get("sampling_session_id") or await make_sampler(body.get("base_model"), body.get("model_path"))
    cost = len(job.prompt) + job.num_samples * job.max_tokens
    req_id = submit(sampler, Op.SAMPLE, msgspec.json.encode(job), body.get("seq_id"), cost)["request_id"]
    return {"request_id": req_id, "sample_sequence_ids": [f"{req_id}:{i}" for i in range(job.num_samples)]}


def app(
  controller: Controller | None = None, *, control: bool = False, store=None, inference_only: bool = False
) -> FastAPI:
  if controller is None:
    controller = Controller()

  @contextlib.asynccontextmanager
  async def lifespan(_: FastAPI):
    async def maintain_loop():
      while True:
        try:
          controller.maintain()
        except Exception as exc:
          logger.warning(f"controller maintain failed: {exc!r}")
        await asyncio.sleep(TICK_MS / 1000)

    # Lease deadlines live in memory. A second gateway would expire nodes that only heartbeat to the first.
    path = controller.db.scalar("SELECT file FROM pragma_database_list WHERE name='main'")
    try:
      lock = FileLock(f"{path}.gateway.lock").acquire(timeout=0) if path else contextlib.nullcontext()
    except Timeout:
      raise RuntimeError(f"another gateway is already using {path}") from None

    with lock:
      maint = asyncio.create_task(maintain_loop())
      try:
        yield
      finally:
        maint.cancel()
        with contextlib.suppress(asyncio.CancelledError):
          await maint
        await transfers.close()
        await controller.aclose()

  api = FastAPI(title="tiny-open-rl", lifespan=lifespan if control else None)
  sdk = APIRouter(prefix="/api/v1")
  transfers = api.state.transfers = install_resources(sdk, controller, store=store)
  install_methods(sdk, controller, inference_only=inference_only)
  api.include_router(sdk)
  for exc, code in ERRORS.items():
    api.add_exception_handler(exc, lambda _, err, c=code: JSONResponse({"error": f"{type(err).__name__}: {err}"}, c))

  @api.post("/internal/take")
  async def take(request: Request):
    node, boot, status, wait = msgspec.msgpack.decode(await request.body(), type=tuple[str, str, NodeStatus, int])
    plan = await controller.take(node, boot, status, wait)
    return Response(msgspec.msgpack.encode(plan), media_type="application/msgpack")

  @api.get("/api/v1/scheduling")
  async def scheduling():
    nodes = controller.live_nodes()
    return {"nodes": nodes, "state": controller.state().describe(nodes), "inference_only": inference_only}

  api.get("/api/v1/healthz")(lambda: {"status": "ok"})
  api.post("/api/v1/telemetry")(lambda: {"status": "accepted"})
  training = dict(parallel_fwdbwd_chunks=False, custom_loss_server_side=not inference_only)
  sampling = dict(sample_use_retrieve_futures=True, sample_join_sampling_session=True)
  api.post("/api/v1/client/config")(lambda: training | sampling)
  api.post("/api/v1/client/dynamic_config")(lambda: {"sample_cancel_enabled": True})
  api.get("/api/v1/get_server_capabilities")(lambda: {"supported_models": []})

  @api.get("/api/v1/samplers/{sampler_id}")
  async def get_sampler(sampler_id: str):
    rec = required(controller.model(sampler_id), f"no model {sampler_id}")
    return {"sampler_id": sampler_id, "base_model": rec.base, "model_path": rec.model_path}

  @api.get("/api/v1/runs/{run_id}")
  async def run_info(run_id: str):
    run = required(controller.get_run(run_id), f"no model {run_id}")
    # An owned trainer already has a unique worker, even before its first heartbeat.
    ps = [run["owner"][0]] if "owner" in run else controller.state(active=True).procs_of(run_id)
    return {**run, "procs": ps, **({"worker": ps[0]} if ps else {}), **controller.queued_and_in_flight(run_id)}

  @api.get("/metrics")
  async def metrics():
    nodes, state, lines = controller.node_status(), controller.state(active=True), []
    for run, item in state.runs.items():
      if ps := state.procs_of(run):
        info = item.row.counters
        for k in COUNTERS:
          lbl, v = (f"{k[:-3]}_seconds", info[k] / 1000) if k.endswith("_ms") else (k, info[k])
          lines.append(f'tinyrl_{lbl}_total{{worker="{ps[0]}",run="{run}"}} {v}')
    lines += [
      f'tinyrl_account_service_total{{account="{a}"}} {float(v)}' for a, v in sorted(controller.service.items())
    ]
    lines += [f'tinyrl_node_loop_lag_seconds{{node="{n}"}} {s.lag}' for n, s in nodes.items()]
    return PlainTextResponse("\n".join(lines) + "\n")

  return api


def main():
  gateway = app(control=True, inference_only=bool(getenv("INFERENCE_ONLY", 0)))
  uvicorn.run(gateway, host="0.0.0.0", port=getenv("PORT", 8000))


if __name__ == "__main__":
  main()
