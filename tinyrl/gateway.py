"""Tinker HTTP API (full SDK parity) and `/internal/ws` msgpack channel (zero top-level ML imports)."""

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

from tinyrl import types as T
from tinyrl import wire
from tinyrl.control import TICK_MS, Controller, estimate_gpus
from tinyrl.db import CHECKPOINT_KINDS
from tinyrl.types import Checkpoint, Op, Role, Run, RunStatus, check, getenv, parse_uri

WAIT, CKPT_TTL, MAX_TTL = getenv("WAIT", 30.0), getenv("CKPT_TTL", 0), 10 * 365 * 24 * 3600
ERROR_CODES = {ValueError: 400, KeyError: 400, LookupError: 404}
ERROR_CODES |= {T.FencedError: 409, T.RequestGoneError: 410, T.QueueFullError: 429}
_CFG = {"parallel_fwdbwd_chunks": False, "custom_loss_server_side": True}
_CFG |= {"sample_use_retrieve_futures": True, "sample_join_sampling_session": True}
_EXT_FILES = ["adapter_config.json", "adapter_model.safetensors"]


def check_ttl(s: int | None) -> int | None:
  if s is not None and not 3600 <= s <= MAX_TTL:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return s


def iso(ts: float | None) -> str | None:
  return datetime.datetime.fromtimestamp(ts, datetime.UTC).isoformat() if ts else None


def ckpt_uri(run: str, kind: str, name: str) -> str:
  owner, cid = parse_uri(name if name.startswith("tinker://") else f"tinker://{run}/{kind}/{name}")
  check(cid.partition("/")[2], f"bad checkpoint name {name}")
  return f"tinker://{owner}/{cid}"


def save_args(req: dict[str, Any], kind: str, *, owned: bool = False) -> dict:
  seq = req["sampling_session_seq_id"] if req.get("sampling_session_seq_id") is not None else req.get("seq_id")
  name = req.get("path") or f"step-{seq if seq is not None else time.time_ns()}"
  ttl = req.get("ttl_seconds") if (req.get("ttl_seconds") is not None or owned) else (CKPT_TTL or None)
  return {"uri": ckpt_uri(req["model_id"], kind, name), "ttl_seconds": check_ttl(ttl)}


def public(c: Checkpoint) -> dict:
  _, cid = parse_uri(c.uri)
  p = cid.split("/", 1)[0]
  d = {"checkpoint_id": cid, "checkpoint_type": CHECKPOINT_KINDS.get(p, p), "tinker_path": c.uri, "size_bytes": c.size}
  d |= {"time": iso(c.time or time.time()), "expires_at": iso(c.expires_at), "public": bool(c.meta.get("public"))}
  return d | {"base_model": c.meta.get("base"), "user_metadata": c.meta.get("user_metadata")}


def validate_target_prompt_logprobs(raw: Any, prompt_len: int) -> dict | None:
  if raw is None:
    return None
  check(
    isinstance(raw, dict) and raw.get("dtype") == "int64", "target_prompt_logprobs must be an int64 TensorData object"
  )
  sh, data = raw.get("shape"), raw.get("data")
  ok_s = isinstance(sh, list) and len(sh) == 2 and all(isinstance(d, int) and d >= 0 for d in sh)
  check(ok_s and sh[0] == prompt_len - 1, f"target_prompt_logprobs shape must be [{prompt_len - 1}, k]")
  check(isinstance(data, list), "target_prompt_logprobs data must be a list of ints")
  crow, col = raw.get("sparse_crow_indices"), raw.get("sparse_col_indices")
  check(
    (crow is None) == (col is None), "target_prompt_logprobs requires both sparse_crow_indices and sparse_col_indices"
  )
  if crow is not None:
    ok_csr = isinstance(crow, list) and isinstance(col, list) and len(crow) == sh[0] + 1 and len(col) == len(data)
    check(ok_csr, "invalid CSR indices in target_prompt_logprobs")
  else:
    check(len(data) == sh[0] * sh[1], "target_prompt_logprobs data length does not match shape")
  return raw


def purge_transfers(downloads: dict, uploads: dict, now: float | None = None) -> None:
  cutoff = time.time() if now is None else now
  for tok in [t for t, (_, exp) in downloads.items() if exp <= cutoff]:
    downloads.pop(tok, None)
  for uid in [u for u, e in uploads.items() if e["expires"] <= cutoff]:
    shutil.rmtree(uploads.pop(uid)["dir"], ignore_errors=True)


def parse_cursor(cur: dict | None, id_key: str) -> tuple[float, str] | None:
  if not cur:
    return None
  return round(datetime.datetime.fromisoformat(cur["last_created_at"]).timestamp(), 6), cur[id_key]


def fmt_cursor(nxt, id_key: str) -> dict | None:
  return {"last_created_at": iso(nxt[0]), id_key: nxt[1]} if nxt else None


def training_run_view(rid: str, tr, ckpts: list[Checkpoint], sess: dict | None) -> dict:
  wt = [c for c in ckpts if parse_uri(c.uri)[1].startswith("weights/")]
  sp = [c for c in ckpts if parse_uri(c.uri)[1].startswith("sampler_weights/")]
  d = {"training_run_id": rid, "base_model": tr.run.base, "model_owner": tr.run.account or "local"}
  d |= {"is_lora": tr.run.rank > 0, "corrupted": tr.status == RunStatus.LOST, "lora_rank": tr.run.rank or None}
  lw = public(max(wt, key=lambda c: c.time)) if wt else None
  ls = public(max(sp, key=lambda c: c.time)) if sp else None
  d |= {"last_request_time": iso(tr.created or time.time()), "last_checkpoint": lw, "last_sampler_checkpoint": ls}
  return d | {"user_metadata": sess.get("user_metadata") if sess else None}


def _must(val, msg: str):
  if not val:
    raise HTTPException(404, msg)
  return val


def _page(rows: list, limit: int, offset: int, key: str) -> dict:
  sub = rows[offset : offset + limit] if limit > 0 else []
  return {key: sub, "cursor": {"offset": offset, "limit": limit, "total_count": len(rows)}}


def _session_status(s: dict) -> dict:
  if s["active"]:
    return {"type": "active"}
  reason = s["finish_reason"] if s["finish_reason"] in ("success", "errored", "interrupted") else "success"
  return {"type": "client_finished", "reason": {"type": reason}, "detail": None}


def app(ctrl: Controller | None = None, *, control: bool = False, store=None) -> FastAPI:
  ctrl = Controller() if ctrl is None else ctrl
  live_ws, live_push, closing, ext_dl, ext_up, lazy_store = {}, {}, set(), {}, {}, [store]

  def get_store():
    if lazy_store[0] is None:
      from tinyrl.store import Store

      lazy_store[0] = Store()
    return lazy_store[0]

  @contextlib.asynccontextmanager
  async def lifespan(_: FastAPI):
    async def loop() -> None:
      tick_s = TICK_MS / 1000
      while True:
        try:
          ctrl.maintain()
          purge_transfers(ext_dl, ext_up)
        except Exception as exc:
          print(f"controller maintain failed: {exc!r}", file=sys.stderr, flush=True)
        delay = (ctrl.next_wake - time.monotonic()) if ctrl.next_wake is not None else tick_s
        await asyncio.sleep(min(tick_s, max(0.001, delay)))

    task = asyncio.create_task(loop())
    try:
      yield
    finally:
      task.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await task
      purge_transfers(ext_dl, ext_up, float("inf"))
      await ctrl.aclose()

  api = FastAPI(title="tiny-open-rl", lifespan=lifespan if control else None)
  for exc_type, code in ERROR_CODES.items():
    api.add_exception_handler(exc_type, lambda _, e, c=code: JSONResponse({"error": f"{type(e).__name__}: {e}"}, c))

  @api.websocket("/internal/ws")
  async def node_ws(ws: WebSocket) -> None:
    await ws.accept()
    bound, pusher, send_lock = None, None, asyncio.Lock()

    async def push_loop(nid: str, bid: str) -> None:
      while (node := ctrl.nodes.get(nid)) is not None and node.boot_id == bid:
        await node.push_ev.wait()
        async with send_lock:
          if live_ws.get(nid) is not ws:
            return
          if (payload := ctrl.poll_push(nid, bid)) is not None:
            await ws.send_bytes(payload)

    try:
      while True:
        snap = msgspec.msgpack.decode(await ws.receive_bytes(), type=T.NodeSnapshot)
        async with send_lock:
          if bound is not None and live_ws.get(bound[0]) is not ws:
            return await ws.close()
          plan = ctrl.sync(snap)
          if not plan.reset:
            if (old_ws := live_ws.get(snap.node)) is not None and old_ws is not ws:
              if old_p := live_push.pop(snap.node, None):
                old_p.cancel()
              t = asyncio.create_task(old_ws.close())
              closing.add(t)
              t.add_done_callback(lambda d: (closing.discard(d), d.exception() if not d.cancelled() else None))
            live_ws[snap.node] = ws
          await ws.send_bytes(msgspec.msgpack.encode(plan))
          if plan.reset or live_ws.get(snap.node) is not ws:
            return await ws.close()
          if bound != (snap.node, snap.boot_id):
            if pusher:
              pusher.cancel()
            bound = (snap.node, snap.boot_id)
            pusher = live_push[snap.node] = asyncio.create_task(push_loop(*bound))
    except (WebSocketDisconnect, RuntimeError):
      pass
    finally:
      if pusher:
        pusher.cancel()
        with contextlib.suppress(BaseException):
          await pusher
      if bound and live_ws.get(bound[0]) is ws:
        live_ws.pop(bound[0], None)
        live_push.pop(bound[0], None)

  def require_run(run_id: str | None) -> dict:
    return _must(run_id and ctrl.get_run(run_id), f"no model {run_id}")

  def submit(run: str, op: Op, body: bytes | dict, seq_id=None, cost: int = 1, uri=None, refs=None) -> dict[str, str]:
    payload = json.dumps(body).encode() if isinstance(body, dict) else body
    req_id = _must(ctrl.submit_command(run, op, payload, seq_id, cost, uri, refs), f"no model {run}")
    return {"request_id": req_id, "model_id": run}

  async def make_sampler(base_model, model_path, session_id: str = "", *, create: bool = True) -> Run:
    path = model_path or None
    train_id = parse_uri(path)[0] if path else None
    tr = (ctrl.get_run(train_id) or {}) if train_id else {}
    cmeta = (ckpt.meta if (ckpt := ctrl.get_checkpoint(path)) else {}) if path and not tr.get("base") else {}
    base = tr.get("base") or cmeta.get("base") or base_model
    check(base, "could not resolve base_model" if path else "base_model required when model_path is None")
    lora = (tr["rank"] > 0) if tr.get("base") else (bool(cmeta.get("lora")) if path else True)
    smeta = (ctrl.get_session(session_id) or {}).get("metadata", {}) if session_id else {}
    gpus = await asyncio.to_thread(estimate_gpus, base, "vllm")
    kw = dict(exclusive=bool(tr.get("exclusive")), role=Role.SAMPLER, train_run=train_id, gpus=gpus)
    kw["account"] = str(tr.get("account") or smeta.get("openrl.account") or "")
    run = Run(f"samp-{uuid.uuid4().hex[:12]}", base, int(lora), session_id, path, **kw)
    if create:
      ctrl.create_run(run)
    return run

  def _tx_entry(tbl: dict, key: str, msg: str):
    purge_transfers(ext_dl, ext_up)
    return _must(tbl.get(key), msg)

  def _file_urls(req: Request, kind: str, tok: str, files: list[str]) -> dict[str, str]:
    base = str(req.base_url).rstrip("/")
    return {f: f"{base}/api/v1/external_weights/{kind}/{tok}/{f}" for f in files}

  for method, path, fn in (
    ("get", "/api/v1/healthz", lambda: {"status": "ok"}),
    ("post", "/api/v1/telemetry", lambda: {"status": "accepted"}),
    ("post", "/api/v1/client/config", lambda: _CFG),
    ("post", "/api/v1/client/dynamic_config", lambda: {"sample_cancel_enabled": True}),
    ("get", "/api/v1/get_server_capabilities", lambda: {"supported_models": []}),
  ):
    getattr(api, method)(path)(fn)

  @api.get("/api/v1/scheduling")
  async def get_scheduling():
    return ctrl.snapshot_scheduling()

  @api.post("/api/v1/sessions/{session_id}/finish")
  async def finish_session(session_id: str, req: dict[str, Any] | None = Body(None)):
    r = (req or {}).get("reason")
    reason = (r.get("type") if isinstance(r, dict) else r) or "success"
    ctrl.heartbeat_session(session_id, finish=True, finish_reason=reason)
    return {"status": "ok"}

  @api.post("/api/v1/create_session")
  async def create_session(req: dict[str, Any] | None = Body(None)):
    sid, body = f"sess-{uuid.uuid4().hex[:12]}", req or {}
    tags, um = dict(t.partition("=")[::2] for t in (body.get("tags") or ())), body.get("user_metadata") or {}
    kw = dict(display_name=body.get("display_name"), project_id=body.get("project_id") or "default")
    ctrl.heartbeat_session(sid, tags | um, user_metadata={str(k): str(v) for k, v in um.items()}, **kw)
    return {"type": "create_session", "session_id": sid}

  @api.post("/api/v1/create_custom_loss")
  async def create_custom_loss(req: dict[str, Any] = Body()):
    return {"request_id": ctrl.create_custom_loss(req["session_id"], int(req["custom_loss_seq_id"]), req)[0]}

  @api.post("/api/v1/session_heartbeat")
  async def session_heartbeat(session_id: str = Body(embed=True)):
    ctrl.heartbeat_session(session_id)
    return {"type": "session_heartbeat"}

  @api.post("/api/v1/create_model")
  async def create_model(req: dict[str, Any] = Body()):
    base_model, session, mseq = req["base_model"], req.get("session_id") or "", req.get("model_seq_id")
    check("/" not in session, "session_id must not contain '/'")
    smeta = (ctrl.get_session(session) or {}).get("metadata", {})
    lora, meta = req.get("lora_config") or {}, smeta | (req.get("user_metadata") or {})
    rank = 0 if meta.get("openrl.fine_tuning_type") == "full" else int(lora.get("rank", 16))
    run_id = f"{session}-{mseq}" if session and mseq is not None else str(uuid.uuid4())
    raw_g = meta.get("openrl.gpus")
    gpus = (
      int(raw_g) if raw_g is not None else (1 if rank else await asyncio.to_thread(estimate_gpus, base_model, "full"))
    )
    check(gpus >= 1, f"openrl.gpus must be at least 1, got {gpus}")
    if not ctrl.get_run(run_id):
      excl, acct = str(meta.get("openrl.exclusive")).lower() == "true", str(meta.get("openrl.account") or "")
      ctrl.create_run(Run(run_id, base_model, rank, session, None, lora, excl, gpus=gpus, account=acct))
    seq = -1 if (session and mseq is not None) else None
    return submit(run_id, Op.CREATE_MODEL, {"base_model": base_model, "rank": rank, "lora": lora}, seq)

  @api.post("/api/v1/get_info")
  async def get_info(req: dict[str, Any] = Body()):
    rec = require_run(req["model_id"])
    d = {"type": "get_info", "model_id": req["model_id"], "model_name": rec["base"], "is_lora": True}
    return d | {"lora_rank": rec["rank"] or 16, "model_data": {"model_name": rec["base"], "tokenizer_id": rec["base"]}}

  @api.post("/api/v1/forward_backward")
  async def forward_backward(request: Request):
    body = await request.body()
    parsed = wire.parse(body)
    refs = wire.referenced_sequences(parsed) if parsed.loss_fn == "stable_reinforce" else None
    loss_uri = None
    if parsed.loss_fn == "custom":
      loss_id = wire.loss_config(parsed).get("loss_id")
      spec = ctrl.db.get_custom_loss(loss_id) if isinstance(loss_id, str) else None
      check(spec is not None, f"unknown custom loss_id {loss_id!r}")
      rec = require_run(parsed.model_id)
      same = not (rec.get("session") and spec.get("session_id") and spec["session_id"] != rec["session"])
      check(same, f"custom loss {loss_id!r} belongs to another session")
      loss_uri = loss_id
    seq, cst = parsed.seq_id or None, wire.cost(parsed)
    return submit(parsed.model_id, Op.FORWARD_BACKWARD, body, seq, cst, uri=loss_uri, refs=refs)

  @api.post("/api/v1/optim_step")
  async def optim_step(model_id: str = Body(), seq_id: int | None = Body(None), adam_params: dict[str, Any] = Body({})):
    return submit(model_id, Op.OPTIM_STEP, {"adam_params": adam_params}, seq_id)

  @api.post("/api/v1/save_weights")
  async def save_weights(req: dict[str, Any] = Body()):
    return submit(req["model_id"], Op.SAVE_WEIGHTS, save_args(req, "weights"), req.get("seq_id"))

  @api.post("/api/v1/save_weights_for_sampler")
  async def save_weights_for_sampler(req: dict[str, Any] = Body()):
    mid, seq_id = req["model_id"], req.get("seq_id")
    if existing := ctrl.seen_request(mid, seq_id):
      return {"request_id": existing, "model_id": mid}
    train_run = require_run(mid)
    owned = req.get("path") is None or req.get("sampling_session_seq_id") is not None
    args = save_args(req, "sampler_weights", owned=owned)
    if owned:
      sampler = await make_sampler(train_run["base"], args["uri"], train_run.get("session") or "", create=False)
      if existing := ctrl.seen_request(mid, seq_id):
        return {"request_id": existing, "model_id": mid}
      rec = ctrl.get_run(mid)
      _must(rec is not None and rec["status"] != str(RunStatus.DELETED), f"no model {mid}")
      ctrl.create_run(sampler)
      args |= {"sampling_session_id": sampler.id, "owned": True}
    return submit(mid, Op.SAVE_WEIGHTS_FOR_SAMPLER, args, seq_id)

  @api.post("/api/v1/save_weights_external")
  async def save_weights_external(req: dict[str, Any] = Body()):
    return submit(req["model_id"], Op.SAVE_WEIGHTS_EXTERNAL, save_args(req, "external_weights"), req.get("seq_id"))

  @api.post("/api/v1/load_weights")
  async def load_weights(req: dict[str, Any] = Body()):
    mid, uri = req["model_id"], ckpt_uri(req["model_id"], "weights", req["path"])
    return submit(
      mid, Op.LOAD_WEIGHTS, {"uri": uri, "optimizer": bool(req.get("optimizer", False))}, req.get("seq_id"), uri=uri
    )

  @api.post("/api/v1/weights_info")
  async def weights_info(tinker_path: str = Body(embed=True)):
    meta = ckpt.meta if (ckpt := ctrl.get_checkpoint(tinker_path)) else {}
    _must("base" in meta, f"no checkpoint {tinker_path} that names its base model")
    rank = int(meta.get("rank") or 0)
    flags = meta.get("flags", {}) if rank else {}
    return {"base_model": meta["base"], "is_lora": True, "lora_rank": rank or 16} | flags

  @api.post("/api/v1/delete_model")
  async def delete_model(req: dict[str, Any] = Body()):
    submit(req["model_id"], Op.DELETE_MODEL, {}, req.get("seq_id"))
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
    check(sid := target.get("sampling_session_id"), "target.sampling_session_id is required")
    timeout = WAIT if req.get("timeout") is None else float(req["timeout"])
    cid, cur = int(target.get("cloned_sampler_id") or 0), int(req.get("prev_cursor") or 0)
    items, cursor = await ctrl.samples.retrieve_futures(sid, cid, cur, timeout, req.get("retrieved_request_ids") or ())
    return {"completions": items, "cursor": cursor}

  @api.post("/api/v1/create_sampling_session")
  async def create_sampling_session(req: dict[str, Any] = Body()):
    sid = req.get("sampling_session_id")
    if not (sid and ctrl.get_run(sid)):
      sid = (await make_sampler(req.get("base_model"), req.get("model_path"), req.get("session_id") or "")).id
    return {"type": "create_sampling_session", "sampling_session_id": sid}

  @api.post("/api/v1/join_sampling_session")
  async def join_sampling_session(req: dict[str, Any] = Body()):
    require_run(sid := req.get("sampling_session_id"))
    ep = ctrl.samples.endpoints.get(sid)
    if ep is not None:
      ep.clients += 1
    return {"type": "join_sampling_session", "client_counter": ep.clients if ep else 1}

  @api.get("/api/v1/samplers/{sampler_id}")
  async def get_sampler(sampler_id: str):
    rec = require_run(sampler_id)
    return {"sampler_id": sampler_id, "base_model": rec["base"], "model_path": rec.get("model_path")}

  @api.post("/api/v1/asample")
  async def asample(request: Request):
    body = await request.json()
    chunks = (body.get("prompt") or {}).get("chunks", [])
    check(
      all(c.get("type", "encoded_text") == "encoded_text" for c in chunks),
      "only encoded_text prompt chunks are supported",
    )
    check(tokens := [int(t) for c in chunks for t in c.get("tokens", [])], "empty prompt is not supported")
    target_plp = validate_target_prompt_logprobs(body.get("target_prompt_logprobs"), len(tokens))
    check((alt_k := int(body.get("prompt_alt_tokens_k") or 0)) >= 0, "prompt_alt_tokens_k must be >= 0")
    last_n = body.get("prompt_logprobs_last_n")
    check(
      last_n is None or (body.get("prompt_logprobs") and 1 <= last_n <= len(tokens) - 1),
      "invalid prompt_logprobs_last_n",
    )
    sid = body.get("sampling_session_id") or (await make_sampler(body.get("base_model"), body.get("model_path"))).id
    n_samp, p = int(body.get("num_samples", 1)), body.get("sampling_params") or {}
    max_tok = p.get("max_tokens") or 128
    job = {"prompt": tokens, "num_samples": n_samp, "max_tokens": max_tok, "seed": p.get("seed"), "stop": p.get("stop")}
    job |= {
      "temperature": float(p.get("temperature", 1.0)),
      "top_k": int(p.get("top_k", -1)),
      "top_p": float(p.get("top_p", 1.0)),
    }
    job |= {"prompt_logprobs": bool(body.get("prompt_logprobs")), "prompt_logprobs_last_n": last_n}
    job |= {
      "topk_prompt": int(body.get("topk_prompt_logprobs", 0)),
      "topk_sample": int(body.get("topk_sample_logprobs", 0)),
    }
    job |= {"target_prompt_logprobs": target_plp, "prompt_alt_tokens_k": alt_k}
    job["record_stability_info"] = bool(body.get("record_stability_info"))
    req_id = submit(sid, Op.SAMPLE, job, body.get("seq_id"), len(tokens) + n_samp * max_tok)["request_id"]
    return {"request_id": req_id, "sample_sequence_ids": [f"{req_id}:{i}" for i in range(n_samp)]}

  @api.get("/api/v1/training_runs")
  async def list_training_runs(
    limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None
  ):
    ckpts_by_run: dict[str, list[Checkpoint]] = {}
    for c in ctrl.list_checkpoints():
      ckpts_by_run.setdefault(parse_uri(c.uri)[0], []).append(c)
    sessions, rows = ctrl.db.all_sessions(), []
    for tr in ctrl.list_training_runs():
      ckpts, sess = ckpts_by_run.get(tr.run.id, []), sessions.get(tr.run.session) if tr.run.session else None
      c_proj = next((str(c.meta["project_id"]) for c in ckpts if c.meta.get("project_id")), "default")
      if not project_id or (sess["project_id"] if sess else c_proj) == project_id:
        rows.append(training_run_view(tr.run.id, tr, ckpts, sess))
    return _page(rows, limit, offset, "training_runs")

  @api.get("/api/v1/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
  async def get_external_weights_urls(run: str, cid: str, request: Request):
    purge_transfers(ext_dl, ext_up)
    check(cid.startswith("external_weights/"), "get_external_weights_urls only accepts external_weights checkpoints")
    ckpt = _must(ctrl.get_checkpoint(f"tinker://{run}/{cid}"), f"no checkpoint {cid} in {run}")
    folder, _ = await asyncio.to_thread(get_store().local_folder, ckpt.version)
    tok, exp = uuid.uuid4().hex, time.time() + 3600
    ext_dl[tok] = (folder, exp)
    files = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
    return {"urls": _file_urls(request, "download", tok, files), "expires": iso(exp)}

  @api.get("/api/v1/external_weights/download/{token}/{filename:path}")
  async def download_external_weight_file(token: str, filename: str):
    root = Path(_tx_entry(ext_dl, token, "download link expired or invalid")[0]).resolve()
    target = (root / filename).resolve()
    _must(root in target.parents and target.is_file(), f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @api.post("/api/v1/external_weights_upload_start")
  async def external_weights_upload_start(request: Request, req: dict[str, Any] = Body()):
    purge_transfers(ext_dl, ext_up)
    check(base_model := req.get("base_model"), "base_model is required")
    uid, exp = uuid.uuid4().hex, time.time() + 3600
    entry = {"base_model": base_model, "lora_config": req.get("lora_config") or {}, "files": _EXT_FILES}
    entry |= {"project_id": req.get("destination_project_id"), "dir": tempfile.mkdtemp(prefix="tinyrl-ext-up-")}
    ext_up[uid] = entry | {"expires": exp, "tinker_path": None}
    return {"upload_id": uid, "urls": _file_urls(request, "upload", uid, _EXT_FILES), "expires": iso(exp)}

  @api.put("/api/v1/external_weights/upload/{upload_id}/{filename:path}")
  async def external_weights_upload_file(upload_id: str, filename: str, request: Request):
    entry = _tx_entry(ext_up, upload_id, "upload expired or unknown")
    if filename not in entry["files"]:
      raise HTTPException(400, f"unexpected file {filename}")
    dest = Path(entry["dir"]) / filename
    tmp = dest.with_suffix(f"{dest.suffix}.{uuid.uuid4().hex[:8]}.part")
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
    entry = _tx_entry(ext_up, upload_id, f"unknown upload_id {upload_id}")
    if entry["tinker_path"]:
      return {"tinker_path": entry["tinker_path"]}
    src = Path(entry["dir"])
    missing = [f for f in entry["files"] if not (src / f).is_file()]
    check(not missing, f"missing uploaded files: {', '.join(missing)}")

    def publish() -> tuple[str, int]:
      st = get_store()
      ver = st.publish(None, lambda d: [shutil.copy2(src / f, d / f) for f in entry["files"]])
      if st.remote:
        st.upload_version(ver.partition("@")[0])
      return ver, sum((src / f).stat().st_size for f in entry["files"])

    ver, size = await asyncio.to_thread(publish)
    run_id, lora, now = str(uuid.uuid4()), entry["lora_config"] or {}, time.time()
    rank, uri = int(lora.get("rank", 16)), f"tinker://{run_id}/external_weights/uploaded"
    flags = {k: bool(lora.get(k, True)) for k in ("train_unembed", "train_mlp", "train_attn")}
    meta = {"base": entry["base_model"], "lora": rank > 0, "rank": rank, "flags": flags, "optimizer": False}
    if entry.get("project_id"):
      meta["project_id"] = entry["project_id"]
    tr = T.TrainingRun(Run(run_id, entry["base_model"], rank, "", None, lora), now, status=RunStatus.SAVED)
    with ctrl.db:
      ctrl.db.insert_run(tr)
      ctrl.db.save_checkpoint(Checkpoint(uri, ver, size, now, None, False, meta))
    entry["tinker_path"] = uri
    shutil.rmtree(src, ignore_errors=True)
    return {"tinker_path": uri}

  @api.post("/api/v1/copy_weights")
  async def copy_weights(req: dict[str, Any] = Body()):
    kw = {k: req.get(k) for k in ("session_id", "model_seq_id", "destination_project_id")}
    return {"tinker_path": ctrl.copy_weights(req["source_path"], ttl_seconds=check_ttl(req.get("ttl_seconds")), **kw)}

  def _set_public(run: str, cid: str, val: bool) -> None:
    ok = ctrl._tx(ctrl.db.update_checkpoint, f"tinker://{run}/{cid}", "public", int(val), time.time())
    _must(ok, f"no checkpoint {cid} in {run}")

  @api.post("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def publish_checkpoint(run: str, cid: str):
    _set_public(run, cid, True)

  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def unpublish_checkpoint(run: str, cid: str):
    _set_public(run, cid, False)

  @api.put("/api/v1/training_runs/{run}/checkpoints/{cid:path}/ttl")
  async def set_checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    _must(ctrl.set_checkpoint_ttl(f"tinker://{run}/{cid}", check_ttl(ttl_seconds)), f"no checkpoint {cid} in {run}")

  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}")
  async def delete_checkpoint(run: str, cid: str):
    _must(ctrl.delete_checkpoint(f"tinker://{run}/{cid}"), f"no checkpoint {cid} in {run}")

  @api.get("/api/v1/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return {"checkpoints": [public(c) for c in ctrl.list_checkpoints(run)]}

  @api.get("/api/v1/training_runs/{run_id}")
  async def get_training_run(run_id: str, access_scope: str = "owned"):
    tr = _must(ctrl.db.get_run(run_id), f"no training run {run_id}")
    sess = ctrl.get_session(tr.run.session) if tr.run.session else None
    return training_run_view(run_id, tr, ctrl.list_checkpoints(run_id), sess)

  @api.post("/api/v1/checkpoints/search")
  async def search_checkpoints(req: dict[str, Any] = Body({})):
    kw = {k: req.get(k) or None for k in ("project_ids", "base_models", "user_metadata")}
    kw |= {"limit": max(1, int(req.get("limit") or 50)), "checkpoint_type": req.get("checkpoint_type")}
    page, nxt = ctrl.search_checkpoints(cursor=parse_cursor(req.get("cursor"), "last_checkpoint_uuid"), **kw)
    return {"checkpoints": [public(c) for c in page], "next_cursor": fmt_cursor(nxt, "last_checkpoint_uuid")}

  @api.get("/api/v1/checkpoints")
  async def list_user_checkpoints(limit: int = 100, offset: int = 0):
    return _page([public(c) for c in ctrl.list_checkpoints()], limit, offset, "checkpoints")

  @api.get("/api/v1/runs/{run_id}")
  async def run_info(run_id: str):
    rec, ws = require_run(run_id), ctrl.workers_of(run_id)
    return {**rec, "procs": ws, **ctrl.queued_and_in_flight(run_id), **({"worker": ws[0]} if ws else {})}

  @api.get("/api/v1/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    return {"sessions": ctrl.db.list_sessions(limit, offset)}

  @api.post("/api/v1/sessions/search")
  async def search_sessions(req: dict[str, Any] = Body({})):
    statuses = {s.get("type") for s in (req.get("statuses") or []) if isinstance(s, dict)} or None
    kw = {"session_id": req.get("session_id"), "display_name": req.get("display_name"), "status_types": statuses}
    kw |= {k: req.get(k) or None for k in ("project_ids", "user_metadata")}
    kw |= {"limit": max(1, int(req.get("limit") or 50)), "cursor": parse_cursor(req.get("cursor"), "last_session_id")}
    page, nxt = ctrl.search_sessions(**kw)
    keep = (
      "session_id",
      "project_id",
      "checkpoints_count",
      "display_name",
      "user_metadata",
      "checkpoint_storage_bytes",
    )
    rows = []
    for s in page:
      rows.append(
        {k: s[k] for k in keep} | {"created_at": iso(s["created"]), "owner": "local", "status": _session_status(s)}
      )
    return {"sessions": rows, "next_cursor": fmt_cursor(nxt, "last_session_id")}

  @api.put("/api/v1/sessions/{session_id}/project")
  async def assign_session_project(session_id: str, project_id: str = Body(embed=True)):
    check(project_id, "project_id is required")
    _must(ctrl._tx(ctrl.db.assign_session_project, session_id, project_id, time.time()), f"no session {session_id}")

  @api.get("/api/v1/sessions/{session_id}/trace_export/download")
  async def download_session_trace(session_id: str):
    rset = set(_must(ctrl.get_session(session_id), f"no session {session_id}")["runs"])
    evs = []
    for e in ctrl.events:
      if e.body.get("run") in rset or e.body.get("session") == session_id:
        ev = {"name": e.kind, "cat": "tinyrl", "ph": "i", "ts": int(e.t * 1_000_000), "pid": session_id}
        evs.append(ev | {"tid": e.body.get("run", "session"), "args": e.body})
    return JSONResponse({"traceEvents": evs})

  @api.get("/api/v1/sessions/{session_id}/trace_export")
  async def export_session_trace(session_id: str, request: Request):
    _must(ctrl.get_session(session_id), f"no session {session_id}")
    base = str(request.base_url).rstrip("/")
    return {"status": "ready", "url": f"{base}/api/v1/sessions/{session_id}/trace_export/download"}

  @api.get("/api/v1/sessions/{session_id}")
  async def session_info(session_id: str, access_scope: str = "owned"):
    return _must(ctrl.get_session(session_id), f"no session {session_id}")

  @api.get("/metrics")
  async def metrics():
    ctrl.expire_nodes()
    sw = {}
    for n in ctrl.nodes.values():
      for wid, g in n.plan.workers.items() if n.gpus else ():
        sw[g.spec] = min(wid, sw[g.spec]) if g.spec in sw else wid
    entries = [
      (tr.run.id, tr.owner[0] if tr.owner else None, tr.counters) for tr in ctrl.list_training_runs() if tr.live
    ]
    entries += [(r, sw.get(ep.run.spec), ep.counters) for r, ep in ctrl.samples.endpoints.items() if ep.live]
    lines = []
    for r, w, c in sorted(entries):
      for k in T.COUNTERS if w else ():
        metric = f"{k[:-3]}_seconds" if k.endswith("_ms") else k
        lines.append(f'tinyrl_{metric}_total{{worker="{w}",run="{r}"}} {c[k] / 1000 if k.endswith("_ms") else c[k]}')
    lines += [
      f'tinyrl_account_service_total{{account="{a}"}} {float(t)}' for a, t in sorted(ctrl.db.load_accounts()[0].items())
    ]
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
