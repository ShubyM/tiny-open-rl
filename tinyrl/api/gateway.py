"""The Tinker HTTP API and the controller's typed `/internal/{method}` node RPC."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import sys
import time
import typing
import uuid
from typing import Any

import msgspec
import uvicorn
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from tinyrl import wire
from tinyrl.api.resources import check_ttl, checkpoint_meta, install_resources
from tinyrl.control import estimator
from tinyrl.control.ledger import COUNTERS, TICK_MS, Ledger
from tinyrl.control.samples import QueueFullError, RequestGoneError
from tinyrl.helpers import getenv
from tinyrl.types import RPC_TYPES, FencedError, Op, Role, Run, parse_uri

WAIT = getenv("WAIT", 30.0)  # how long retrieve_future waits for a reply; the SDK gives up after 45s
CKPT_TTL = getenv("CKPT_TTL", 0)  # default TTL for unowned saves (>= 3600s; 0 keeps until deleted)
ERRORS = {
  ValueError: 400,
  KeyError: 400,
  LookupError: 404,
  FencedError: 409,
  RequestGoneError: 410,
  QueueFullError: 429,
}


class ModelReq(BaseModel):
  model_id: str
  seq_id: int | None = None


class SaveReq(ModelReq):
  path: str | None = None
  sampling_session_seq_id: int | None = None
  ttl_seconds: int | None = None

  def checkpoint(self, kind: str, *, owned: bool = False) -> dict:
    seq = self.sampling_session_seq_id if self.sampling_session_seq_id is not None else self.seq_id
    name = self.path or f"step-{seq if seq is not None else time.time_ns()}"
    ttl = self.ttl_seconds if (self.ttl_seconds is not None or owned) else (CKPT_TTL or None)
    return {"uri": ckpt_uri(self.model_id, kind, name), "ttl_seconds": check_ttl(ttl)}


class SamplingReq(BaseModel):
  sampling_session_id: str | None = None
  base_model: str | None = None
  model_path: str | None = None
  session_id: str | None = None


def ckpt_uri(run: str, kind: str, name: str) -> str:
  owner, cid = parse_uri(name if name.startswith("tinker://") else f"tinker://{run}/{kind}/{name}")
  if not cid.partition("/")[2]:
    raise ValueError(f"bad checkpoint name {name}")
  return f"tinker://{owner}/{cid}"


def required(value, detail):
  if value is None or value is False:
    raise HTTPException(404, detail)
  return value


class Tinker:
  """Public methods implement the named Tinker RPCs. FastAPI validates their annotated request bodies."""

  def __init__(self, ctrl):
    self.ctrl = ctrl

  def _require_run(self, run_id):
    return required(self.ctrl.model(run_id) if run_id else None, f"no model {run_id}")

  def _submit(self, run, op, body, seq_id=None, cost=1, **options):
    run_id = run.id if isinstance(run, Run) else run
    if (req_id := self.ctrl.submit_command(run, op, body, seq_id, cost, **options)) is None:
      raise HTTPException(404, f"no model {run_id}")
    return {"request_id": req_id, "model_id": run_id}

  async def _make_sampler(self, base_model: str | None, model_path: str | None, session_id: str = "") -> Run:
    path = model_path or None
    train_run_id = parse_uri(path)[0] if path else None
    source = self.ctrl.model(train_run_id) if train_run_id else None
    meta = await checkpoint_meta(self.ctrl.get_checkpoint(path)) if path and not (source and source.base) else {}
    base = (source.base if source else "") or meta.get("base") or base_model
    if not base:
      raise ValueError("could not resolve base_model" if path else "base_model required when model_path is None")
    lora = source.rank > 0 if source and source.base else (not path or bool(meta.get("lora")))
    session_meta = self.ctrl.session_metadata(session_id) if session_id else {}
    account = str((source.account if source else "") or session_meta.get("openrl.account") or "")
    gpus = await asyncio.to_thread(estimator.gpus, base, "vllm")
    return Run(
      f"samp-{uuid.uuid4().hex[:12]}",
      base,
      int(lora),
      session_id,
      path,
      exclusive=bool(source and source.exclusive),
      role=Role.SAMPLER,
      train_run=train_run_id,
      gpus=gpus,
      account=account,
    )

  async def _make_trainer(self, run_id, base_model, session, lora, user_metadata, rank=None) -> Run:
    if "/" in session:
      raise ValueError("session_id must not contain '/'")
    meta = self.ctrl.session_metadata(session) | (user_metadata or {})
    if rank is None:
      rank = 0 if meta.get("openrl.fine_tuning_type") == "full" else int(lora.get("rank", 16))
    raw_gpus = meta.get("openrl.gpus")
    gpus = (
      int(raw_gpus)
      if raw_gpus is not None
      else (1 if rank else await asyncio.to_thread(estimator.gpus, base_model, "full"))
    )
    if gpus < 1:
      raise ValueError(f"openrl.gpus must be at least 1, got {gpus}")
    exclusive, account = str(meta.get("openrl.exclusive")).lower() == "true", str(meta.get("openrl.account") or "")
    return Run(run_id, base_model, rank, session, None, lora, exclusive, gpus=gpus, account=account)

  async def create_custom_loss(self, req: dict[str, Any] = Body()):
    req_id, _ = self.ctrl.create_custom_loss(req["session_id"], int(req["custom_loss_seq_id"]), req)
    return {"request_id": req_id}

  async def session_heartbeat(self, session_id: str = Body(embed=True)):
    self.ctrl.heartbeat_session(session_id)
    return {"type": "session_heartbeat"}

  async def create_model(
    self,
    base_model: str = Body(),
    session_id: str | None = Body(None),
    lora_config: dict | None = Body(None),
    user_metadata: dict | None = Body(None),
    model_seq_id: int | None = Body(None),
  ):
    session = session_id or ""
    run_id = f"{session}-{model_seq_id}" if session and model_seq_id is not None else str(uuid.uuid4())
    run = await self._make_trainer(run_id, base_model, session, lora_config or {}, user_metadata)
    dedup_seq = -1 if (session and model_seq_id is not None) else None
    return self._submit(run, Op.CREATE_MODEL, {}, dedup_seq)

  async def get_info(self, req: ModelReq):
    rec = self._require_run(req.model_id)
    base = rec.base
    return {
      "type": "get_info",
      "model_id": req.model_id,
      "model_name": base,
      "is_lora": True,
      "lora_rank": rec.rank or 16,
      "model_data": {"model_name": base, "tokenizer_id": base},
    }

  async def forward_backward(self, request: Request):
    body = await request.body()
    parsed = wire.parse(body)
    refs = wire.referenced_sequences(parsed) if parsed.loss_fn == "stable_reinforce" else None
    loss_uri = None
    if parsed.loss_fn == "custom":
      loss_id = wire.loss_config(parsed).get("loss_id")
      if not isinstance(loss_id, str) or (spec := self.ctrl.get_custom_loss(loss_id)) is None:
        raise ValueError(f"unknown custom loss_id {loss_id!r}")
      rec = self._require_run(parsed.model_id)
      if rec.session and spec.get("session_id") and spec["session_id"] != rec.session:
        raise ValueError(f"custom loss {loss_id!r} belongs to another session")
      loss_uri = loss_id
    return self._submit(
      parsed.model_id,
      Op.FORWARD_BACKWARD,
      body,
      parsed.seq_id or None,
      wire.cost(parsed),
      uri=loss_uri,
      stability_refs=refs,
    )

  async def optim_step(
    self, model_id: str = Body(), seq_id: int | None = Body(None), adam_params: dict[str, Any] = Body({})
  ):
    return self._submit(model_id, Op.OPTIM_STEP, {"adam_params": adam_params}, seq_id)

  async def save_weights(self, req: SaveReq):
    return self._submit(req.model_id, Op.SAVE_WEIGHTS, req.checkpoint("weights"), req.seq_id)

  async def save_weights_for_sampler(self, req: SaveReq):
    if existing := self.ctrl.seen_request(req.model_id, req.seq_id):
      return {"request_id": existing, "model_id": req.model_id}
    owned = req.path is None or req.sampling_session_seq_id is not None
    args, sampler = req.checkpoint("sampler_weights", owned=owned), None
    if owned:
      source = self._require_run(req.model_id)
      sampler = await self._make_sampler(source.base, args["uri"], source.session)
      args.update(sampling_session_id=sampler.id, owned=True)
    return self._submit(req.model_id, Op.SAVE_WEIGHTS_FOR_SAMPLER, args, req.seq_id, sampler=sampler)

  async def save_weights_external(self, req: SaveReq):
    return self._submit(req.model_id, Op.SAVE_WEIGHTS_EXTERNAL, req.checkpoint("external_weights"), req.seq_id)

  async def load_weights(
    self,
    path: str = Body(),
    model_id: str | None = Body(None),
    seq_id: int | None = Body(None),
    optimizer: bool = Body(False),
    session_id: str | None = Body(None),
    model_seq_id: int | None = Body(None),
    base_model: str | None = Body(None),
    user_metadata: dict | None = Body(None),
  ):
    target = model_id
    if model_id is None:
      if not session_id or model_seq_id is None:
        raise ValueError("load_weights requires model_id or session_id and model_seq_id")
      model_id, seq_id = f"{session_id}:train:{model_seq_id}", -1
      if existing := self.ctrl.seen_request(model_id, seq_id):
        return {"request_id": existing, "model_id": model_id}
      if (ckpt := self.ctrl.get_checkpoint(path)) is None:
        raise LookupError(f"no checkpoint at {path}")
      source = self.ctrl.model(parse_uri(path)[0])
      base, rank, lora = ckpt.definition(source)
      base = base_model or base
      if not base or rank is None:
        raise ValueError(f"checkpoint {path} does not identify its base model and rank")
      target = await self._make_trainer(model_id, base, session_id, lora, user_metadata, rank)
    uri = ckpt_uri(model_id, "weights", path)
    return self._submit(target, Op.LOAD_WEIGHTS, {"uri": uri, "optimizer": optimizer}, seq_id, uri=uri)

  async def weights_info(self, tinker_path: str = Body(embed=True)):
    meta = await checkpoint_meta(self.ctrl.get_checkpoint(tinker_path))
    if "base" not in meta:
      raise HTTPException(404, f"no checkpoint {tinker_path} that names its base model")
    rank = int(meta.get("rank") or 0)
    return {"base_model": meta["base"], "is_lora": True, "lora_rank": rank or 16} | (
      meta.get("flags", {}) if rank else {}
    )

  async def delete_model(self, req: ModelReq):
    self._submit(req.model_id, Op.DELETE_MODEL, {}, req.seq_id)
    return {"status": "ok"}

  async def retrieve_future(self, request_id: str = Body(embed=True)):
    if (reply := await self.ctrl.wait_for_reply(request_id, WAIT)) is None:
      return {"type": "try_again", "request_id": request_id, "queue_state": self.ctrl.queue_state(request_id)}
    return Response(reply.body, media_type=reply.content_type)

  async def cancel_future(self, request_id: str = Body(embed=True)):
    self.ctrl.cancel_request(request_id)
    return {"status": "ok"}

  async def retrieve_futures(self, req: dict[str, Any] = Body()):
    target = req.get("target") or {}
    if not (sid := target.get("sampling_session_id")):
      raise ValueError("target.sampling_session_id is required")
    timeout = WAIT if req.get("timeout") is None else float(req["timeout"])
    items, cursor = await self.ctrl.retrieve_futures(
      sid,
      int(target.get("cloned_sampler_id") or 0),
      int(req.get("prev_cursor") or 0),
      timeout,
      req.get("retrieved_request_ids") or (),
    )
    return {"completions": items, "cursor": cursor}

  async def create_sampling_session(self, req: SamplingReq):
    sampler_id = req.sampling_session_id
    if not (sampler_id and self.ctrl.model(sampler_id)):
      run = await self._make_sampler(req.base_model, req.model_path, req.session_id or "")
      self.ctrl.create_run(run)
      sampler_id = run.id
    return {"type": "create_sampling_session", "sampling_session_id": sampler_id}

  async def join_sampling_session(self, req: SamplingReq):
    self._require_run(req.sampling_session_id)
    return {"type": "join_sampling_session", "client_counter": self.ctrl.join_sampling_session(req.sampling_session_id)}

  async def asample(self, request: Request):
    body = await request.json()
    job = wire.sample_options(body)
    sampler = body.get("sampling_session_id") or await self._make_sampler(
      body.get("base_model"), body.get("model_path")
    )
    num_samples = job.num_samples
    cost = len(job.prompt) + num_samples * job.max_tokens
    req_id = self._submit(sampler, Op.SAMPLE, msgspec.json.encode(job), body.get("seq_id"), cost)["request_id"]
    return {"request_id": req_id, "sample_sequence_ids": [f"{req_id}:{i}" for i in range(num_samples)]}


def app(ledger: Ledger | None = None, *, control: bool = False, store=None) -> FastAPI:
  ledger = ledger if ledger is not None else Ledger()

  @contextlib.asynccontextmanager
  async def lifespan(_: FastAPI):
    async def maintain_loop():
      while True:
        try:
          ledger.maintain()
          resources.collect()
        except Exception as exc:
          print(f"ledger maintain failed: {exc!r}", file=sys.stderr, flush=True)
        await asyncio.sleep(TICK_MS / 1000)

    maint = asyncio.create_task(maintain_loop())
    try:
      yield
    finally:
      maint.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await maint
      await resources.close()
      await ledger.aclose()

  api = FastAPI(title="tiny-open-rl", lifespan=lifespan if control else None, dependencies=[Depends(ledger.refresh)])
  resources = install_resources(api, ledger, store=store)
  ledger.transfer_pins = resources.pins
  service = Tinker(ledger)
  for name in vars(Tinker):
    if not name.startswith("_"):
      api.post(f"/api/v1/{name}")(getattr(service, name))
  rpc = {name: (fn := getattr(ledger, name), inspect.signature(fn), typing.get_type_hints(fn)) for name in RPC_TYPES}
  for exc, code in ERRORS.items():
    api.add_exception_handler(exc, lambda _, err, c=code: JSONResponse({"error": f"{type(err).__name__}: {err}"}, c))

  @api.post("/internal/{method}")
  async def internal(method: str, request: Request) -> Response:
    if (entry := rpc.get(method)) is None:
      raise HTTPException(404)
    fn, sig, hints = entry
    args, kw = msgspec.msgpack.decode(await request.body())
    bound = sig.bind(*args, **kw)
    for k, v in bound.arguments.items():
      if k in hints:
        bound.arguments[k] = msgspec.convert(v, hints[k])
    res = fn(*bound.args, **bound.kwargs)
    out = await res if asyncio.iscoroutine(res) else res
    return Response(msgspec.msgpack.encode(out), media_type="application/msgpack")

  @api.get("/api/v1/scheduling")
  async def scheduling():
    nodes, state = ledger.node_status(), dataclasses.asdict(ledger.state())
    for proc, placed in state["procs"].items():
      if (status := nodes.get(placed["node"])) and (worker := status.workers.get(proc)):
        if worker.pid is not None:
          placed["pid"] = worker.pid
        if worker.current:
          placed["gpus"] = list(worker.current)
    return {"nodes": {n: s.gpus for n, s in nodes.items()}, "state": state}

  api.get("/api/v1/healthz")(lambda: {"status": "ok"})
  api.post("/api/v1/telemetry")(lambda: {"status": "accepted"})
  api.post("/api/v1/client/config")(
    lambda: {
      "parallel_fwdbwd_chunks": False,
      "custom_loss_server_side": True,
      "sample_use_retrieve_futures": True,
      "sample_join_sampling_session": True,
    }
  )
  api.post("/api/v1/client/dynamic_config")(lambda: {"sample_cancel_enabled": True})
  api.get("/api/v1/get_server_capabilities")(lambda: {"supported_models": []})

  @api.get("/api/v1/samplers/{sampler_id}")
  async def get_sampler(sampler_id: str):
    rec = service._require_run(sampler_id)
    return {"sampler_id": sampler_id, "base_model": rec.base, "model_path": rec.model_path}

  @api.get("/api/v1/runs/{run_id}")
  async def run_info(run_id: str):
    run, ps = required(ledger.get_run(run_id), f"no model {run_id}"), ledger.state().procs_of(run_id)
    return {**run, "procs": ps, **({"worker": ps[0]} if ps else {}), **ledger.queued_and_in_flight(run_id)}

  @api.get("/metrics")
  async def metrics():
    nodes, state, lines = ledger.node_status(), ledger.state(), []
    for run in state.jobs:
      if ps := state.procs_of(run):
        info = ledger.get_run(run)
        for k in COUNTERS:
          lbl, v = (f"{k[:-3]}_seconds", info[k] / 1000) if k.endswith("_ms") else (k, info[k])
          lines.append(f'tinyrl_{lbl}_total{{worker="{ps[0]}",run="{run}"}} {v}')
    lines += [f'tinyrl_account_service_total{{account="{a}"}} {float(v)}' for a, v in sorted(ledger.service.items())]
    lines += [f'tinyrl_node_loop_lag_seconds{{node="{n}"}} {s.lag}' for n, s in nodes.items()]
    return PlainTextResponse("\n".join(lines) + "\n")

  return api


def main():
  uvicorn.run(app(control=True), host="0.0.0.0", port=getenv("PORT", 8000))


if __name__ == "__main__":
  main()
