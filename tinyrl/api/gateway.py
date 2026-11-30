"""Tinker HTTP API and full-duplex `/internal/ws` node channel (zero ML imports; lazy Store only for external weights)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import msgspec
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from tinyrl import wire
from tinyrl.control import estimator
from tinyrl.control.controller import COUNTERS, TICK_MS, Controller
from tinyrl.control.db import CHECKPOINT_KINDS
from tinyrl.helpers import getenv
from tinyrl.types import (
  Checkpoint,
  FencedError,
  NodeSnapshot,
  Op,
  QueueFullError,
  RequestGoneError,
  Role,
  Run,
  RunStatus,
  parse_uri,
)

WAIT, CKPT_TTL, MAX_TTL_SECONDS = getenv("WAIT", 30.0), getenv("CKPT_TTL", 0), 10 * 365 * 24 * 3600
ERROR_CODES = {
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


def check_ttl(seconds: int | None) -> int | None:
  if seconds is not None and not 3600 <= seconds <= MAX_TTL_SECONDS:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


def iso(timestamp: float | None) -> str | None:
  return datetime.datetime.fromtimestamp(timestamp, datetime.UTC).isoformat() if timestamp else None


def ckpt_uri(run: str, kind: str, name: str) -> str:
  owner, cid = parse_uri(name if name.startswith("tinker://") else f"tinker://{run}/{kind}/{name}")
  if not cid.partition("/")[2]:
    raise ValueError(f"bad checkpoint name {name}")
  return f"tinker://{owner}/{cid}"


def public(ckpt: Checkpoint) -> dict:
  _, cid = parse_uri(ckpt.uri)
  prefix = cid.split("/", 1)[0]
  return {
    "checkpoint_id": cid,
    "checkpoint_type": CHECKPOINT_KINDS.get(prefix, prefix),
    "tinker_path": ckpt.uri,
    "size_bytes": ckpt.size,
    "time": iso(ckpt.time or time.time()),
    "expires_at": iso(ckpt.expires_at),
    "public": bool(ckpt.meta.get("public", False)),
    "base_model": ckpt.meta.get("base"),
    "user_metadata": ckpt.meta.get("user_metadata"),
  }


def validate_target_prompt_logprobs(raw: Any, prompt_len: int) -> dict | None:
  if raw is None:
    return None
  if not isinstance(raw, dict):
    raise ValueError("target_prompt_logprobs must be a TensorData object")
  if raw.get("dtype") != "int64":
    raise ValueError("target_prompt_logprobs dtype must be int64")
  shape = raw.get("shape")
  if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(d, int) and d >= 0 for d in shape)):
    raise ValueError("target_prompt_logprobs shape must be [prompt_len - 1, k]")
  if shape[0] != prompt_len - 1:
    raise ValueError(f"target_prompt_logprobs rows {shape[0]} != prompt_len - 1 ({prompt_len - 1})")
  data = raw.get("data")
  if not isinstance(data, list):
    raise ValueError("target_prompt_logprobs data must be a list of ints")
  crow, col = raw.get("sparse_crow_indices"), raw.get("sparse_col_indices")
  if (crow is None) != (col is None):
    raise ValueError("target_prompt_logprobs requires both sparse_crow_indices and sparse_col_indices")
  if crow is not None:
    if not (isinstance(crow, list) and isinstance(col, list) and len(crow) == shape[0] + 1 and len(col) == len(data)):
      raise ValueError("invalid CSR indices in target_prompt_logprobs")
  elif len(data) != shape[0] * shape[1]:
    raise ValueError("target_prompt_logprobs data length does not match shape")
  return raw


def purge_transfers(
  downloads: dict[str, tuple[str, float]], uploads: dict[str, dict[str, Any]], now: float | None = None
) -> None:
  cutoff = time.time() if now is None else now
  for token in [t for t, (_, exp) in downloads.items() if exp <= cutoff]:
    downloads.pop(token, None)
  for uid in [u for u, entry in uploads.items() if entry["expires"] <= cutoff]:
    shutil.rmtree(uploads.pop(uid)["dir"], ignore_errors=True)


def session_status(active: bool, reason: str | None) -> dict:
  if active:
    return {"type": "active"}
  return {
    "type": "client_finished",
    "reason": {"type": reason if reason in ("success", "errored", "interrupted") else "success"},
    "detail": None,
  }


def training_run_view(run_id: str, state, ckpts: list[Checkpoint], sess: dict | None) -> dict:
  tr = [c for c in ckpts if parse_uri(c.uri)[1].startswith("weights/")]
  sp = [c for c in ckpts if parse_uri(c.uri)[1].startswith("sampler_weights/")]
  return {
    "training_run_id": run_id,
    "base_model": state.run.base,
    "model_owner": state.run.account or "local",
    "is_lora": state.run.rank > 0,
    "corrupted": state.status == RunStatus.LOST,
    "lora_rank": state.run.rank if state.run.rank > 0 else None,
    "last_request_time": iso(state.created or time.time()),
    "last_checkpoint": public(max(tr, key=lambda c: c.time)) if tr else None,
    "last_sampler_checkpoint": public(max(sp, key=lambda c: c.time)) if sp else None,
    "user_metadata": sess.get("user_metadata") if sess else None,
  }


def app(ctrl: Controller | None = None, *, control: bool = False, store=None) -> FastAPI:
  ctrl = Controller() if ctrl is None else ctrl
  live_ws: dict[str, tuple[WebSocket, asyncio.Task | None]] = {}
  closing: set[asyncio.Task] = set()
  ext_downloads: dict[str, tuple[str, float]] = {}
  ext_uploads: dict[str, dict[str, Any]] = {}
  lazy_store = [store]

  def get_store():
    if lazy_store[0] is None:
      from tinyrl.storage.store import Store

      lazy_store[0] = Store()
    return lazy_store[0]

  @contextlib.asynccontextmanager
  async def lifespan(_: FastAPI):
    async def maintain_loop() -> None:
      tick_s = TICK_MS / 1000
      while True:
        try:
          ctrl.maintain()
          purge_transfers(ext_downloads, ext_uploads)
        except Exception as exc:
          print(f"controller maintain failed: {exc!r}", file=sys.stderr, flush=True)
        due = ctrl.next_wake - time.monotonic() if ctrl.next_wake is not None else tick_s
        await asyncio.sleep(min(tick_s, max(0.001, due)))

    maint_task = asyncio.create_task(maintain_loop())
    try:
      yield
    finally:
      maint_task.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await maint_task
      purge_transfers(ext_downloads, ext_uploads, float("inf"))
      await ctrl.aclose()

  api = FastAPI(title="tiny-open-rl", lifespan=lifespan if control else None)
  for exc_type, status_code in ERROR_CODES.items():
    api.add_exception_handler(
      exc_type, lambda _, err, code=status_code: JSONResponse({"error": f"{type(err).__name__}: {err}"}, code)
    )

  def close_later(old: WebSocket) -> None:
    async def _close() -> None:
      with contextlib.suppress(BaseException):
        await old.close()

    t = asyncio.create_task(_close())
    closing.add(t)
    t.add_done_callback(closing.discard)

  @api.websocket("/internal/ws")
  async def node_ws(ws: WebSocket) -> None:
    await ws.accept()
    bound_node: tuple[str, str] | None = None
    pusher: asyncio.Task | None = None
    send_lock = asyncio.Lock()

    async def push_loop(node_id: str, boot_id: str) -> None:
      while (node := ctrl.nodes.get(node_id)) is not None and node.boot_id == boot_id:
        await node.push_ev.wait()
        async with send_lock:
          if live_ws.get(node_id, (None, None))[0] is not ws:
            return
          if (payload := ctrl.poll_push(node_id, boot_id)) is not None:
            await ws.send_bytes(payload)

    try:
      while True:
        snap = msgspec.msgpack.decode(await ws.receive_bytes(), type=NodeSnapshot)
        async with send_lock:
          if bound_node is not None and live_ws.get(bound_node[0], (None, None))[0] is not ws:
            await ws.close()
            return
          plan = ctrl.sync(snap)
          if not plan.reset:
            old_ws, old_pusher = live_ws.get(snap.node, (None, None))
            if old_ws is not None and old_ws is not ws:
              if old_pusher is not None:
                old_pusher.cancel()
              close_later(old_ws)
            live_ws[snap.node] = (ws, pusher if bound_node == (snap.node, snap.boot_id) else None)
          await ws.send_bytes(msgspec.msgpack.encode(plan))
          if plan.reset or live_ws.get(snap.node, (None, None))[0] is not ws:
            await ws.close()
            return
          if bound_node != (snap.node, snap.boot_id):
            if pusher is not None:
              pusher.cancel()
            bound_node = (snap.node, snap.boot_id)
            pusher = asyncio.create_task(push_loop(*bound_node))
            live_ws[snap.node] = (ws, pusher)
    except (WebSocketDisconnect, RuntimeError):
      pass
    finally:
      if pusher is not None:
        pusher.cancel()
        with contextlib.suppress(BaseException):
          await pusher
      if bound_node is not None and live_ws.get(bound_node[0], (None, None))[0] is ws:
        live_ws.pop(bound_node[0], None)

  def require_run(run_id: str | None) -> dict:
    if not run_id or (record := ctrl.get_run(run_id)) is None:
      raise HTTPException(404, f"no model {run_id}")
    return record

  def submit(
    run: str,
    op: Op,
    body: bytes | dict,
    seq_id: int | None = None,
    cost: int = 1,
    uri: str | None = None,
    refs: set[str] | None = None,
  ) -> dict[str, str]:
    payload = json.dumps(body).encode() if isinstance(body, dict) else body
    if (req_id := ctrl.submit_command(run, op, payload, seq_id, cost, uri, refs)) is None:
      raise HTTPException(404, f"no model {run}")
    return {"request_id": req_id, "model_id": run}

  async def make_sampler(
    base_model: str | None, model_path: str | None, session_id: str = "", *, create: bool = True
  ) -> Run:
    path = model_path or None
    train_run_id = parse_uri(path)[0] if path else None
    train_run = (ctrl.get_run(train_run_id) or {}) if train_run_id else {}
    ckpt_meta = (ckpt.meta if (ckpt := ctrl.get_checkpoint(path)) else {}) if path and not train_run.get("base") else {}

    base = train_run.get("base") or ckpt_meta.get("base") or base_model
    if not base:
      raise ValueError("could not resolve base_model" if path else "base_model required when model_path is None")
    lora = (train_run["rank"] > 0) if train_run.get("base") else (bool(ckpt_meta.get("lora")) if path else True)
    session_meta = (ctrl.get_session(session_id) or {}).get("metadata", {}) if session_id else {}
    account = str(train_run.get("account") or session_meta.get("openrl.account") or "")
    gpus = await asyncio.to_thread(estimator.gpus, base, "vllm")
    run = Run(
      f"samp-{uuid.uuid4().hex[:12]}",
      base,
      int(lora),
      session_id,
      path,
      exclusive=bool(train_run.get("exclusive")),
      role=Role.SAMPLER,
      train_run=train_run_id,
      gpus=gpus,
      account=account,
    )
    if create:
      ctrl.create_run(run)
    return run

  @api.get("/api/v1/scheduling")
  async def get_scheduling():
    return ctrl.snapshot_scheduling()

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

  @api.post("/api/v1/sessions/{session_id}/finish")
  async def finish_session(session_id: str, req: dict[str, Any] | None = Body(None)):
    reason = (req or {}).get("reason")
    rtype = reason.get("type") if isinstance(reason, dict) else reason
    ctrl.heartbeat_session(session_id, finish=True, finish_reason=rtype or "success")
    return {"status": "ok"}

  @api.post("/api/v1/create_session")
  async def create_session(req: dict[str, Any] | None = Body(None)):
    session_id, body = f"sess-{uuid.uuid4().hex[:12]}", req or {}
    tag_meta = dict(tag.partition("=")[::2] for tag in (body.get("tags") or ()))
    user_meta = body.get("user_metadata") or {}
    ctrl.heartbeat_session(
      session_id,
      tag_meta | user_meta,
      display_name=body.get("display_name"),
      project_id=body.get("project_id") or "default",
      user_metadata={str(k): str(v) for k, v in user_meta.items()},
    )
    return {"type": "create_session", "session_id": session_id}

  @api.post("/api/v1/create_custom_loss")
  async def create_custom_loss(req: dict[str, Any] = Body()):
    req_id, _ = ctrl.create_custom_loss(req["session_id"], int(req["custom_loss_seq_id"]), req)
    return {"request_id": req_id}

  @api.post("/api/v1/session_heartbeat")
  async def session_heartbeat(session_id: str = Body(embed=True)):
    ctrl.heartbeat_session(session_id)
    return {"type": "session_heartbeat"}

  async def make_trainer(run_id, base_model, session, lora, user_metadata, rank=None) -> Run:
    if "/" in session:
      raise ValueError("session_id must not contain '/'")
    meta = (ctrl.get_session(session) or {}).get("metadata", {}) | (user_metadata or {})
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
    run = Run(run_id, base_model, rank, session, None, lora, exclusive, gpus=gpus, account=account)
    if not ctrl.get_run(run_id):
      ctrl.create_run(run)
    return run

  @api.post("/api/v1/create_model")
  async def create_model(
    base_model: str = Body(),
    session_id: str | None = Body(None),
    lora_config: dict | None = Body(None),
    user_metadata: dict | None = Body(None),
    model_seq_id: int | None = Body(None),
  ):
    session = session_id or ""
    run_id = f"{session}-{model_seq_id}" if session and model_seq_id is not None else str(uuid.uuid4())
    run = await make_trainer(run_id, base_model, session, lora_config or {}, user_metadata)
    dedup_seq = -1 if (session and model_seq_id is not None) else None
    return submit(run.id, Op.CREATE_MODEL, {"base_model": run.base, "rank": run.rank, "lora": run.lora}, dedup_seq)

  @api.post("/api/v1/get_info")
  async def get_info(req: ModelReq):
    rec = require_run(req.model_id)
    base = rec["base"]
    return {
      "type": "get_info",
      "model_id": req.model_id,
      "model_name": base,
      "is_lora": True,
      "lora_rank": rec["rank"] or 16,
      "model_data": {"model_name": base, "tokenizer_id": base},
    }

  @api.post("/api/v1/forward_backward")
  async def forward_backward(request: Request):
    body = await request.body()
    parsed = wire.parse(body)
    refs = wire.referenced_sequences(parsed) if parsed.loss_fn == "stable_reinforce" else None
    loss_uri = None
    if parsed.loss_fn == "custom":
      loss_id = wire.loss_config(parsed).get("loss_id")
      if not isinstance(loss_id, str) or (spec := ctrl.get_custom_loss(loss_id)) is None:
        raise ValueError(f"unknown custom loss_id {loss_id!r}")
      rec = require_run(parsed.model_id)
      if rec.get("session") and spec.get("session_id") and spec["session_id"] != rec["session"]:
        raise ValueError(f"custom loss {loss_id!r} belongs to another session")
      loss_uri = loss_id
    return submit(
      parsed.model_id, Op.FORWARD_BACKWARD, body, parsed.seq_id or None, wire.cost(parsed), uri=loss_uri, refs=refs
    )

  @api.post("/api/v1/optim_step")
  async def optim_step(model_id: str = Body(), seq_id: int | None = Body(None), adam_params: dict[str, Any] = Body({})):
    return submit(model_id, Op.OPTIM_STEP, {"adam_params": adam_params}, seq_id)

  @api.post("/api/v1/save_weights")
  async def save_weights(req: SaveReq):
    return submit(req.model_id, Op.SAVE_WEIGHTS, req.checkpoint("weights"), req.seq_id)

  @api.post("/api/v1/save_weights_for_sampler")
  async def save_weights_for_sampler(req: SaveReq):
    if existing := ctrl.seen_request(req.model_id, req.seq_id):
      return {"request_id": existing, "model_id": req.model_id}
    train_run = require_run(req.model_id)
    owned = req.path is None or req.sampling_session_seq_id is not None
    args = req.checkpoint("sampler_weights", owned=owned)
    if owned:
      sampler = await make_sampler(train_run["base"], args["uri"], train_run.get("session") or "", create=False)
      if existing := ctrl.seen_request(req.model_id, req.seq_id):
        return {"request_id": existing, "model_id": req.model_id}
      if (rec := ctrl.get_run(req.model_id)) is None or rec["status"] == str(RunStatus.DELETED):
        raise HTTPException(404, f"no model {req.model_id}")
      ctrl.create_run(sampler)
      args |= {"sampling_session_id": sampler.id, "owned": True}
    return submit(req.model_id, Op.SAVE_WEIGHTS_FOR_SAMPLER, args, req.seq_id)

  @api.post("/api/v1/save_weights_external")
  async def save_weights_external(req: SaveReq):
    return submit(req.model_id, Op.SAVE_WEIGHTS_EXTERNAL, req.checkpoint("external_weights"), req.seq_id)

  @api.post("/api/v1/load_weights")
  async def load_weights(
    path: str = Body(),
    model_id: str | None = Body(None),
    seq_id: int | None = Body(None),
    optimizer: bool = Body(False),
    session_id: str | None = Body(None),
    model_seq_id: int | None = Body(None),
    base_model: str | None = Body(None),
    user_metadata: dict | None = Body(None),
  ):
    if model_id is None:
      if not session_id or model_seq_id is None:
        raise ValueError("load_weights requires model_id or session_id and model_seq_id")
      model_id, seq_id = f"{session_id}:train:{model_seq_id}", -1
      if existing := ctrl.seen_request(model_id, seq_id):
        return {"request_id": existing, "model_id": model_id}
      if (ckpt := ctrl.get_checkpoint(path)) is None:
        raise LookupError(f"no checkpoint at {path}")
      source = ctrl.get_run(parse_uri(path)[0]) or {}
      base = base_model or ckpt.meta.get("base") or source.get("base")
      rank = ckpt.meta.get("rank", source.get("rank"))
      if not base or rank is None:
        raise ValueError(f"checkpoint {path} does not identify its base model and rank")
      lora = source.get("lora", {}) | ckpt.meta.get("flags", {}) | {"rank": int(rank)}
      await make_trainer(model_id, base, session_id, lora, user_metadata, int(rank))
    uri = ckpt_uri(model_id, "weights", path)
    return submit(model_id, Op.LOAD_WEIGHTS, {"uri": uri, "optimizer": optimizer}, seq_id, uri=uri)

  @api.post("/api/v1/weights_info")
  async def weights_info(tinker_path: str = Body(embed=True)):
    meta = ckpt.meta if (ckpt := ctrl.get_checkpoint(tinker_path)) else {}
    if "base" not in meta:
      raise HTTPException(404, f"no checkpoint {tinker_path} that names its base model")
    rank = int(meta.get("rank") or 0)
    return {"base_model": meta["base"], "is_lora": True, "lora_rank": rank or 16} | (
      meta.get("flags", {}) if rank else {}
    )

  @api.post("/api/v1/delete_model")
  async def delete_model(req: ModelReq):
    submit(req.model_id, Op.DELETE_MODEL, {}, req.seq_id)
    return {"status": "ok"}

  @api.post("/api/v1/retrieve_future")
  async def retrieve_future(request_id: str = Body(embed=True)):
    if (reply := await ctrl.wait_for_reply(request_id, WAIT)) is None:
      return {"type": "try_again", "request_id": request_id, "queue_state": ctrl.queue_state(request_id)}
    return Response(reply.body, media_type=reply.content_type)

  @api.post("/api/v1/cancel_future")
  async def cancel_future(request_id: str = Body(embed=True)):
    ctrl.cancel_request(request_id)
    return {"status": "ok"}

  @api.post("/api/v1/retrieve_futures")
  async def retrieve_futures(req: dict[str, Any] = Body()):
    target = req.get("target") or {}
    if not (sid := target.get("sampling_session_id")):
      raise ValueError("target.sampling_session_id is required")
    timeout = WAIT if req.get("timeout") is None else float(req["timeout"])
    items, cursor = await ctrl.retrieve_futures(
      sid,
      int(target.get("cloned_sampler_id") or 0),
      int(req.get("prev_cursor") or 0),
      timeout,
      req.get("retrieved_request_ids") or (),
    )
    return {"completions": items, "cursor": cursor}

  @api.post("/api/v1/create_sampling_session")
  async def create_sampling_session(req: SamplingReq):
    sampler_id = req.sampling_session_id
    if not (sampler_id and ctrl.get_run(sampler_id)):
      sampler_id = (await make_sampler(req.base_model, req.model_path, req.session_id or "")).id
    return {"type": "create_sampling_session", "sampling_session_id": sampler_id}

  @api.post("/api/v1/join_sampling_session")
  async def join_sampling_session(req: SamplingReq):
    require_run(req.sampling_session_id)
    return {"type": "join_sampling_session", "client_counter": ctrl.join_sampling_session(req.sampling_session_id)}

  @api.get("/api/v1/samplers/{sampler_id}")
  async def get_sampler(sampler_id: str):
    rec = require_run(sampler_id)
    return {"sampler_id": sampler_id, "base_model": rec["base"], "model_path": rec.get("model_path")}

  @api.post("/api/v1/asample")
  async def asample(request: Request):
    body = await request.json()
    chunks = (body.get("prompt") or {}).get("chunks", [])
    if any(c.get("type", "encoded_text") != "encoded_text" for c in chunks):
      raise ValueError("only encoded_text prompt chunks are supported")
    tokens = [int(tok) for c in chunks for tok in c.get("tokens", [])]
    if not tokens:
      raise ValueError("empty prompt is not supported")
    target_plp = validate_target_prompt_logprobs(body.get("target_prompt_logprobs"), len(tokens))
    alt_k = int(body.get("prompt_alt_tokens_k") or 0)
    if alt_k < 0:
      raise ValueError("prompt_alt_tokens_k must be >= 0")
    last_n = body.get("prompt_logprobs_last_n")
    if last_n is not None and (not body.get("prompt_logprobs") or not 1 <= last_n <= len(tokens) - 1):
      raise ValueError("invalid prompt_logprobs_last_n")

    sampler_id = (
      body.get("sampling_session_id") or (await make_sampler(body.get("base_model"), body.get("model_path"))).id
    )
    num_samples, params = int(body.get("num_samples", 1)), body.get("sampling_params") or {}
    max_tokens = params.get("max_tokens") or 128
    job = {
      "prompt": tokens,
      "num_samples": num_samples,
      "max_tokens": max_tokens,
      "seed": params.get("seed"),
      "stop": params.get("stop"),
      "temperature": float(params.get("temperature", 1.0)),
      "top_k": int(params.get("top_k", -1)),
      "top_p": float(params.get("top_p", 1.0)),
      "prompt_logprobs": bool(body.get("prompt_logprobs")),
      "prompt_logprobs_last_n": last_n,
      "topk_prompt": int(body.get("topk_prompt_logprobs", 0)),
      "topk_sample": int(body.get("topk_sample_logprobs", 0)),
      "target_prompt_logprobs": target_plp,
      "prompt_alt_tokens_k": alt_k,
      "record_stability_info": bool(body.get("record_stability_info")),
    }
    req_id = submit(sampler_id, Op.SAMPLE, job, body.get("seq_id"), len(tokens) + num_samples * max_tokens)[
      "request_id"
    ]
    return {"request_id": req_id, "sample_sequence_ids": [f"{req_id}:{i}" for i in range(num_samples)]}

  # --- catalog, search & streaming external-weight transfers ---

  @api.get("/api/v1/training_runs")
  async def list_training_runs(
    limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None
  ):
    ckpts_by_run: dict[str, list[Checkpoint]] = {}
    for c in ctrl.list_checkpoints():
      ckpts_by_run.setdefault(parse_uri(c.uri)[0], []).append(c)
    sessions = ctrl.all_sessions()
    rows = []
    for tr in ctrl.list_training_runs():
      rid = tr.run.id
      ckpts = ckpts_by_run.get(rid, [])
      sess = sessions.get(tr.run.session) if tr.run.session else None
      eff_proj = (
        sess["project_id"]
        if sess is not None
        else next((str(c.meta["project_id"]) for c in ckpts if c.meta.get("project_id")), "default")
      )
      if project_id and eff_proj != project_id:
        continue
      rows.append(training_run_view(rid, tr, ckpts, sess))
    window = rows[offset : offset + limit] if limit > 0 else []
    return {"training_runs": window, "cursor": {"offset": offset, "limit": limit, "total_count": len(rows)}}

  @api.get("/api/v1/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
  async def get_external_weights_urls(run: str, cid: str, request: Request):
    purge_transfers(ext_downloads, ext_uploads)
    if not cid.startswith("external_weights/"):
      raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
    if (ckpt := ctrl.get_checkpoint(f"tinker://{run}/{cid}")) is None:
      raise HTTPException(404, f"no checkpoint {cid} in {run}")
    folder, _ = await asyncio.to_thread(get_store().local_folder, ckpt.version)
    token, expires = uuid.uuid4().hex, time.time() + 3600
    ext_downloads[token] = (folder, expires)
    base = str(request.base_url).rstrip("/")
    files = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
    return {"urls": {f: f"{base}/api/v1/external_weights/download/{token}/{f}" for f in files}, "expires": iso(expires)}

  @api.get("/api/v1/external_weights/download/{token}/{filename:path}")
  async def download_external_weight_file(token: str, filename: str):
    purge_transfers(ext_downloads, ext_uploads)
    if (entry := ext_downloads.get(token)) is None:
      raise HTTPException(404, "download link expired or invalid")
    root, target = Path(entry[0]).resolve(), (Path(entry[0]).resolve() / filename).resolve()
    if root not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @api.post("/api/v1/external_weights_upload_start")
  async def external_weights_upload_start(request: Request, req: dict[str, Any] = Body()):
    purge_transfers(ext_downloads, ext_uploads)
    if not (base_model := req.get("base_model")):
      raise ValueError("base_model is required")
    upload_id, expires = uuid.uuid4().hex, time.time() + 3600
    files = ["adapter_config.json", "adapter_model.safetensors"]
    ext_uploads[upload_id] = {
      "base_model": base_model,
      "lora_config": req.get("lora_config") or {},
      "project_id": req.get("destination_project_id"),
      "dir": tempfile.mkdtemp(prefix="tinyrl-ext-up-"),
      "files": files,
      "expires": expires,
      "tinker_path": None,
    }
    base = str(request.base_url).rstrip("/")
    return {
      "upload_id": upload_id,
      "urls": {f: f"{base}/api/v1/external_weights/upload/{upload_id}/{f}" for f in files},
      "expires": iso(expires),
    }

  @api.put("/api/v1/external_weights/upload/{upload_id}/{filename:path}")
  async def external_weights_upload_file(upload_id: str, filename: str, request: Request):
    purge_transfers(ext_downloads, ext_uploads)
    if (entry := ext_uploads.get(upload_id)) is None:
      raise HTTPException(404, "upload expired or unknown")
    if filename not in entry["files"]:
      raise HTTPException(400, f"unexpected file {filename}")
    dest = Path(entry["dir"]) / filename
    tmp = dest.with_suffix(dest.suffix + f".{uuid.uuid4().hex[:8]}.part")
    fh = await asyncio.to_thread(open, tmp, "wb")
    try:
      async for chunk in request.stream():
        if chunk:
          await asyncio.to_thread(fh.write, chunk)
      await asyncio.to_thread(fh.close)
      await asyncio.to_thread(os.replace, tmp, dest)
    except BaseException:
      await asyncio.to_thread(fh.close)
      tmp.unlink(missing_ok=True)
      raise
    return Response(status_code=200)

  @api.post("/api/v1/external_weights_upload_finish")
  async def external_weights_upload_finish(upload_id: str = Body(embed=True)):
    purge_transfers(ext_downloads, ext_uploads)
    if (entry := ext_uploads.get(upload_id)) is None:
      raise HTTPException(404, f"unknown upload_id {upload_id}")
    if entry["tinker_path"]:
      return {"tinker_path": entry["tinker_path"]}
    src_dir = Path(entry["dir"])
    if missing := [f for f in entry["files"] if not (src_dir / f).is_file()]:
      raise ValueError(f"missing uploaded files: {', '.join(missing)}")

    def _publish() -> tuple[str, int]:
      st = get_store()
      size = sum((src_dir / f).stat().st_size for f in entry["files"])
      ver = st.publish(None, lambda folder: [shutil.copy2(src_dir / f, folder / f) for f in entry["files"]])
      if st.remote:
        st.upload_version(ver.partition("@")[0])
      return ver, size

    version, size = await asyncio.to_thread(_publish)
    run_id, lora = str(uuid.uuid4()), entry["lora_config"] or {}
    rank = int(lora.get("rank", 16))
    uri = f"tinker://{run_id}/external_weights/uploaded"
    meta = {
      "base": entry["base_model"],
      "lora": rank > 0,
      "rank": rank,
      "flags": {k: bool(lora.get(k, True)) for k in ("train_unembed", "train_mlp", "train_attn")},
      "optimizer": False,
      **({"project_id": entry["project_id"]} if entry.get("project_id") else {}),
    }
    ctrl.register_external_weights(run_id, entry["base_model"], rank, lora, uri, version, size, meta)
    entry["tinker_path"] = uri
    shutil.rmtree(src_dir, ignore_errors=True)
    return {"tinker_path": uri}

  @api.post("/api/v1/copy_weights")
  async def copy_weights(req: dict[str, Any] = Body()):
    return {
      "tinker_path": ctrl.copy_weights(
        req["source_path"],
        session_id=req.get("session_id"),
        model_seq_id=req.get("model_seq_id"),
        destination_project_id=req.get("destination_project_id"),
        ttl_seconds=check_ttl(req.get("ttl_seconds")),
      )
    }

  @api.post("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def publish_checkpoint(run: str, cid: str, request: Request):
    if not ctrl.set_checkpoint_public(f"tinker://{run}/{cid}", request.method == "POST"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.put("/api/v1/training_runs/{run}/checkpoints/{cid:path}/ttl")
  async def set_checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    if not ctrl.set_checkpoint_ttl(f"tinker://{run}/{cid}", check_ttl(ttl_seconds)):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}")
  async def delete_checkpoint(run: str, cid: str):
    if not ctrl.delete_checkpoint(f"tinker://{run}/{cid}"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.get("/api/v1/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return {"checkpoints": [public(c) for c in ctrl.list_checkpoints(run)]}

  @api.get("/api/v1/training_runs/{run_id}")
  async def get_training_run(run_id: str, access_scope: str = "owned"):
    tr = next((t for t in ctrl.list_training_runs() if t.run.id == run_id), None)
    if tr is None:
      raise HTTPException(404, f"no training run {run_id}")
    sess = ctrl.get_session(tr.run.session) if tr.run.session else None
    return training_run_view(run_id, tr, ctrl.list_checkpoints(run_id), sess)

  @api.post("/api/v1/checkpoints/search")
  async def search_checkpoints(req: dict[str, Any] = Body({})):
    cur = req.get("cursor")
    cursor = (
      (round(datetime.datetime.fromisoformat(cur["last_created_at"]).timestamp(), 6), cur["last_checkpoint_uuid"])
      if cur
      else None
    )
    page, nxt = ctrl.search_checkpoints(
      limit=max(1, int(req.get("limit") or 50)),
      project_ids=req.get("project_ids") or None,
      checkpoint_type=req.get("checkpoint_type"),
      base_models=req.get("base_models") or None,
      user_metadata=req.get("user_metadata") or None,
      cursor=cursor,
    )
    return {
      "checkpoints": [public(c) for c in page],
      "next_cursor": {"last_created_at": iso(nxt[0]), "last_checkpoint_uuid": nxt[1]} if nxt else None,
    }

  @api.get("/api/v1/checkpoints")
  async def list_user_checkpoints(limit: int = 100, offset: int = 0):
    visible = ctrl.list_checkpoints()
    window = visible[offset : offset + limit] if limit > 0 else []
    return {
      "checkpoints": [public(c) for c in window],
      "cursor": {"offset": offset, "limit": limit, "total_count": len(visible)},
    }

  @api.get("/api/v1/runs/{run_id}")
  async def run_info(run_id: str):
    rec, workers = require_run(run_id), ctrl.workers_of(run_id)
    return {**rec, "procs": workers, **ctrl.queued_and_in_flight(run_id), **({"worker": workers[0]} if workers else {})}

  @api.get("/api/v1/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    return {"sessions": ctrl.list_sessions(limit, offset)}

  @api.post("/api/v1/sessions/search")
  async def search_sessions(req: dict[str, Any] = Body({})):
    cur = req.get("cursor")
    cursor = (
      (round(datetime.datetime.fromisoformat(cur["last_created_at"]).timestamp(), 6), cur["last_session_id"])
      if cur
      else None
    )
    statuses = {s.get("type") for s in (req.get("statuses") or []) if isinstance(s, dict)} or None
    page, nxt = ctrl.search_sessions(
      limit=max(1, int(req.get("limit") or 50)),
      session_id=req.get("session_id"),
      project_ids=req.get("project_ids") or None,
      display_name=req.get("display_name"),
      user_metadata=req.get("user_metadata") or None,
      status_types=statuses,
      cursor=cursor,
    )
    rows = [
      {
        "session_id": s["session_id"],
        "created_at": iso(s["created"]),
        "owner": "local",
        "project_id": s["project_id"],
        "status": session_status(s["active"], s["finish_reason"]),
        "checkpoints_count": s["checkpoints_count"],
        "display_name": s["display_name"],
        "user_metadata": s["user_metadata"],
        "checkpoint_storage_bytes": s["checkpoint_storage_bytes"],
      }
      for s in page
    ]
    return {
      "sessions": rows,
      "next_cursor": {"last_created_at": iso(nxt[0]), "last_session_id": nxt[1]} if nxt else None,
    }

  @api.put("/api/v1/sessions/{session_id}/project")
  async def assign_session_project(session_id: str, project_id: str = Body(embed=True)):
    if not ctrl.assign_session_project(session_id, project_id):
      raise HTTPException(404, f"no session {session_id}")

  @api.get("/api/v1/sessions/{session_id}/trace_export/download")
  async def download_session_trace(session_id: str):
    if (sess := ctrl.get_session(session_id)) is None:
      raise HTTPException(404, f"no session {session_id}")
    run_set = set(sess["runs"])
    events = [
      {
        "name": ev.kind,
        "cat": "tinyrl",
        "ph": "i",
        "ts": int(ev.t * 1_000_000),
        "pid": session_id,
        "tid": ev.body.get("run", "session"),
        "args": ev.body,
      }
      for ev in ctrl.events
      if ev.body.get("run") in run_set or ev.body.get("session") == session_id
    ]
    return JSONResponse({"traceEvents": events})

  @api.get("/api/v1/sessions/{session_id}/trace_export")
  async def export_session_trace(session_id: str, request: Request):
    if ctrl.get_session(session_id) is None:
      raise HTTPException(404, f"no session {session_id}")
    return {
      "status": "ready",
      "url": f"{str(request.base_url).rstrip('/')}/api/v1/sessions/{session_id}/trace_export/download",
    }

  @api.get("/api/v1/sessions/{session_id}")
  async def session_info(session_id: str, access_scope: str = "owned"):
    if (session := ctrl.get_session(session_id)) is None:
      raise HTTPException(404, f"no session {session_id}")
    return session

  @api.get("/metrics")
  async def metrics():
    ctrl.expire_nodes()
    sampler_worker: dict[Any, str] = {}
    for n in ctrl.nodes.values():
      if n.gpus:
        for wid, g in n.plan.workers.items():
          if g.spec not in sampler_worker or wid < sampler_worker[g.spec]:
            sampler_worker[g.spec] = wid
    lines: list[str] = []
    entries = [
      (tr.run.id, tr.owner[0] if tr.owner else None, tr.counters) for tr in ctrl.list_training_runs() if tr.live
    ] + [(rid, sampler_worker.get(ep.run.spec), ep.counters) for rid, ep in ctrl.samples.endpoints.items() if ep.live]
    for run_id, wid, counters in sorted(entries):
      if wid:
        for key in COUNTERS:
          label = f"{key[:-3]}_seconds" if key.endswith("_ms") else key
          val = counters[key] / 1000 if key.endswith("_ms") else counters[key]
          lines.append(f'tinyrl_{label}_total{{worker="{wid}",run="{run_id}"}} {val}')
    service = ctrl.snapshot_scheduling()["state"]["service"]
    lines += [f'tinyrl_account_service_total{{account="{a}"}} {float(t)}' for a, t in sorted(service.items())]
    lines += [
      f'tinyrl_node_loop_lag_seconds{{node="{nid}"}} {n.lag}' for nid, n in sorted(ctrl.nodes.items()) if n.gpus
    ]
    return PlainTextResponse("\n".join(lines) + "\n")

  return api


def main() -> None:
  uvicorn.run(
    app(control=True), host="0.0.0.0", port=getenv("PORT", 8000), ws_max_size=getenv("WS_MAX_BYTES", 64 * 2**20)
  )


if __name__ == "__main__":
  main()
