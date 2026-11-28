"""Catalog, search, trace export, and streaming external-weight transfer routes."""

from __future__ import annotations

import asyncio
import datetime
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from tinyrl.control.controller import Controller
from tinyrl.types import Checkpoint, Role, RunStatus, parse_uri

MAX_TTL_SECONDS = 10 * 365 * 24 * 3600
CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}


def check_ttl(seconds: int | None) -> int | None:
  if seconds is not None and not 3600 <= seconds <= MAX_TTL_SECONDS:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


def iso(timestamp: float | None) -> str | None:
  return datetime.datetime.fromtimestamp(timestamp, datetime.UTC).isoformat() if timestamp else None


def norm_ts(ts: float) -> float:
  return datetime.datetime.fromisoformat(iso(ts or time.time())).timestamp()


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


def session_status_view(sess: dict) -> dict:
  if sess.get("active"):
    return {"type": "active"}
  reason = sess.get("finish_reason")
  rtype = reason if reason in ("success", "errored", "interrupted") else "success"
  return {"type": "client_finished", "reason": {"type": rtype}, "detail": None}


def run_project_id(state, ckpts: list[Checkpoint], sess: dict | None) -> str:
  if sess is not None:
    return sess.get("project_id") or "default"
  for c in ckpts:
    if pid := c.meta.get("project_id"):
      return str(pid)
  return "default"


def training_run_view(run_id: str, state, ckpts: list[Checkpoint], sess: dict | None) -> dict:
  tr_ckpts = [c for c in ckpts if parse_uri(c.uri)[1].startswith("weights/")]
  sp_ckpts = [c for c in ckpts if parse_uri(c.uri)[1].startswith("sampler_weights/")]
  return {
    "training_run_id": run_id,
    "base_model": state.run.base,
    "model_owner": state.run.account or "local",
    "is_lora": state.run.rank > 0,
    "corrupted": state.status == RunStatus.LOST,
    "lora_rank": state.run.rank if state.run.rank > 0 else None,
    "last_request_time": iso(state.created or time.time()),
    "last_checkpoint": public(max(tr_ckpts, key=lambda c: c.time)) if tr_ckpts else None,
    "last_sampler_checkpoint": public(max(sp_ckpts, key=lambda c: c.time)) if sp_ckpts else None,
    "user_metadata": sess.get("user_metadata") if sess else None,
  }


class ExternalTransfers:
  """Bounded, TTL-evicted staging state for external weight uploads/downloads."""

  def __init__(self, store=None) -> None:
    self._store = store
    self.downloads: dict[str, tuple[str, float]] = {}
    self.uploads: dict[str, dict[str, Any]] = {}

  def store(self):
    if self._store is None:
      from tinyrl.storage.store import Store

      self._store = Store()
    return self._store

  def purge_expired(self, now: float | None = None) -> None:
    now = time.time() if now is None else now
    for token in [t for t, (_, exp) in self.downloads.items() if exp <= now]:
      self.downloads.pop(token, None)
    for uid in [u for u, entry in self.uploads.items() if entry["expires"] <= now]:
      entry = self.uploads.pop(uid)
      shutil.rmtree(entry["dir"], ignore_errors=True)

  def close(self) -> None:
    self.downloads.clear()
    for entry in self.uploads.values():
      shutil.rmtree(entry["dir"], ignore_errors=True)
    self.uploads.clear()


def router(ctrl: Controller, *, store=None) -> tuple[APIRouter, ExternalTransfers]:
  r = APIRouter()
  transfers = ExternalTransfers(store)

  def group_checkpoints() -> dict[str, list[Checkpoint]]:
    grouped: dict[str, list[Checkpoint]] = {}
    for c in ctrl.list_checkpoints():
      grouped.setdefault(parse_uri(c.uri)[0], []).append(c)
    return grouped

  def session_map() -> dict[str, dict]:
    return {s["session_id"]: s for s in ctrl.list_session_records()}

  @r.get("/api/v1/training_runs")
  async def list_training_runs(
    limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None
  ):
    ckpts_by_run, sessions = group_checkpoints(), session_map()
    rows = []
    for rid, st in sorted(ctrl.runs.items(), key=lambda kv: (-kv[1].created, kv[0])):
      if st.run.role != Role.TRAINER:
        continue
      ckpts = ckpts_by_run.get(rid, [])
      sess = sessions.get(st.run.session) if st.run.session else None
      if project_id and run_project_id(st, ckpts, sess) != project_id:
        continue
      rows.append(training_run_view(rid, st, ckpts, sess))
    window = rows[offset : offset + limit] if limit > 0 else []
    return {"training_runs": window, "cursor": {"offset": offset, "limit": limit, "total_count": len(rows)}}

  @r.get("/api/v1/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
  async def get_external_weights_urls(run: str, cid: str, request: Request):
    transfers.purge_expired()
    if not cid.startswith("external_weights/"):
      raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
    ckpt = ctrl.get_checkpoint(f"tinker://{run}/{cid}")
    if ckpt is None:
      raise HTTPException(404, f"no checkpoint {cid} in {run}")
    folder, _ = await asyncio.to_thread(transfers.store().local_folder, ckpt.version)
    token, expires = uuid.uuid4().hex, time.time() + 3600
    transfers.downloads[token] = (folder, expires)
    base = str(request.base_url).rstrip("/")
    files = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
    return {
      "urls": {f: f"{base}/api/v1/external_weights/download/{token}/{f}" for f in files},
      "expires": iso(expires),
    }

  @r.get("/api/v1/external_weights/download/{token}/{filename:path}")
  async def download_external_weight_file(token: str, filename: str):
    transfers.purge_expired()
    entry = transfers.downloads.get(token)
    if entry is None:
      raise HTTPException(404, "download link expired or invalid")
    root = Path(entry[0]).resolve()
    target = (root / filename).resolve()
    if root not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @r.post("/api/v1/external_weights_upload_start")
  async def external_weights_upload_start(request: Request, req: dict[str, Any] = Body()):
    transfers.purge_expired()
    base_model = req.get("base_model")
    if not base_model:
      raise ValueError("base_model is required")
    lora_cfg = req.get("lora_config") or {}
    upload_id, expires = uuid.uuid4().hex, time.time() + 3600
    stage_dir = tempfile.mkdtemp(prefix="tinyrl-ext-up-")
    files = ["adapter_config.json", "adapter_model.safetensors"]
    transfers.uploads[upload_id] = {
      "base_model": base_model,
      "lora_config": lora_cfg,
      "project_id": req.get("destination_project_id"),
      "dir": stage_dir,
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

  @r.put("/api/v1/external_weights/upload/{upload_id}/{filename:path}")
  async def external_weights_upload_file(upload_id: str, filename: str, request: Request):
    transfers.purge_expired()
    entry = transfers.uploads.get(upload_id)
    if entry is None:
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

  @r.post("/api/v1/external_weights_upload_finish")
  async def external_weights_upload_finish(upload_id: str = Body(embed=True)):
    transfers.purge_expired()
    entry = transfers.uploads.get(upload_id)
    if entry is None:
      raise HTTPException(404, f"unknown upload_id {upload_id}")
    if entry["tinker_path"]:
      return {"tinker_path": entry["tinker_path"]}
    src_dir = Path(entry["dir"])
    missing = [f for f in entry["files"] if not (src_dir / f).is_file()]
    if missing:
      raise ValueError(f"missing uploaded files: {', '.join(missing)}")

    def _publish() -> tuple[str, int]:
      st = transfers.store()
      size = sum((src_dir / f).stat().st_size for f in entry["files"])

      def _write(folder: Path) -> None:
        for f in entry["files"]:
          shutil.copy2(src_dir / f, folder / f)

      ver = st.publish(None, _write)
      if st.remote:
        st.upload_version(ver.partition("@")[0])
      return ver, size

    version, size = await asyncio.to_thread(_publish)
    run_id = str(uuid.uuid4())
    lora = entry["lora_config"] or {}
    rank = int(lora.get("rank", 16))
    flags = {k: bool(lora.get(k, True)) for k in ("train_unembed", "train_mlp", "train_attn")}
    uri = f"tinker://{run_id}/external_weights/uploaded"
    meta = {
      "base": entry["base_model"],
      "lora": rank > 0,
      "rank": rank,
      "flags": flags,
      "optimizer": False,
      **({"project_id": entry["project_id"]} if entry.get("project_id") else {}),
    }
    ctrl.register_external_weights(run_id, entry["base_model"], rank, lora, uri, version, size, meta)
    entry["tinker_path"] = uri
    shutil.rmtree(src_dir, ignore_errors=True)
    return {"tinker_path": uri}

  @r.post("/api/v1/copy_weights")
  async def copy_weights(req: dict[str, Any] = Body()):
    tinker_path = ctrl.copy_weights(
      req["source_path"],
      session_id=req.get("session_id"),
      model_seq_id=req.get("model_seq_id"),
      destination_project_id=req.get("destination_project_id"),
      ttl_seconds=check_ttl(req.get("ttl_seconds")),
    )
    return {"tinker_path": tinker_path}

  @r.post("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def publish_checkpoint(run: str, cid: str):
    if not ctrl.set_checkpoint_public(f"tinker://{run}/{cid}", True):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @r.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def unpublish_checkpoint(run: str, cid: str):
    if not ctrl.set_checkpoint_public(f"tinker://{run}/{cid}", False):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @r.put("/api/v1/training_runs/{run}/checkpoints/{cid:path}/ttl")
  async def set_checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    if not ctrl.set_checkpoint_ttl(f"tinker://{run}/{cid}", check_ttl(ttl_seconds)):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @r.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}")
  async def delete_checkpoint(run: str, cid: str):
    if not ctrl.delete_checkpoint(f"tinker://{run}/{cid}"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @r.get("/api/v1/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return {"checkpoints": [public(c) for c in ctrl.list_checkpoints(run)]}

  @r.get("/api/v1/training_runs/{run_id}")
  async def get_training_run(run_id: str, access_scope: str = "owned"):
    st = ctrl.runs.get(run_id)
    if st is None or st.run.role != Role.TRAINER:
      raise HTTPException(404, f"no training run {run_id}")
    sess = ctrl.get_session(st.run.session) if st.run.session else None
    return training_run_view(run_id, st, ctrl.list_checkpoints(run_id), sess)

  @r.post("/api/v1/checkpoints/search")
  async def search_checkpoints(req: dict[str, Any] = Body({})):
    limit = max(1, int(req.get("limit") or 50))
    proj_filter = set(req["project_ids"]) if req.get("project_ids") else None
    type_filter = req.get("checkpoint_type")
    base_filter = set(req["base_models"]) if req.get("base_models") else None
    meta_filter = req.get("user_metadata") or {}
    cur = req.get("cursor")
    cur_key = (
      (datetime.datetime.fromisoformat(cur["last_created_at"]).timestamp(), cur["last_checkpoint_uuid"])
      if cur
      else None
    )
    sessions = session_map()
    matched: list[tuple[float, str, dict]] = []
    for c in ctrl.list_checkpoints():
      pub = public(c)
      if type_filter and pub["checkpoint_type"] != type_filter:
        continue
      if base_filter and pub["base_model"] not in base_filter:
        continue
      st = ctrl.runs.get(parse_uri(c.uri)[0])
      sess = sessions.get(st.run.session) if st and st.run.session else None
      proj = c.meta.get("project_id") or (sess.get("project_id") if sess else None) or "default"
      if proj_filter and proj not in proj_filter:
        continue
      umeta = pub["user_metadata"] or (sess.get("user_metadata") if sess else None) or {}
      if any(umeta.get(k) != v for k, v in meta_filter.items()):
        continue
      ts = norm_ts(c.time)
      if cur_key is not None and (ts, c.uri) >= cur_key:
        continue
      matched.append((ts, c.uri, pub))
    matched.sort(key=lambda x: (x[0], x[1]), reverse=True)
    page = matched[:limit]
    next_cursor = (
      {"last_created_at": iso(page[-1][0]), "last_checkpoint_uuid": page[-1][1]} if len(matched) > limit else None
    )
    return {"checkpoints": [pub for _, _, pub in page], "next_cursor": next_cursor}

  @r.get("/api/v1/checkpoints")
  async def list_user_checkpoints(limit: int = 100, offset: int = 0):
    visible = ctrl.list_checkpoints()
    window = visible[offset : offset + limit] if limit > 0 else []
    return {
      "checkpoints": [public(c) for c in window],
      "cursor": {"offset": offset, "limit": limit, "total_count": len(visible)},
    }

  @r.get("/api/v1/runs/{run_id}")
  async def run_info(run_id: str):
    if (rec := ctrl.get_run(run_id)) is None:
      raise HTTPException(404, f"no model {run_id}")
    workers = ctrl.workers_of(run_id)
    return {**rec, "procs": workers, **ctrl.queued_and_in_flight(run_id), **({"worker": workers[0]} if workers else {})}

  @r.get("/api/v1/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    return {"sessions": ctrl.list_sessions(limit, offset)}

  @r.post("/api/v1/sessions/search")
  async def search_sessions(req: dict[str, Any] = Body({})):
    limit = max(1, int(req.get("limit") or 50))
    sid_filter = req.get("session_id")
    proj_filter = set(req["project_ids"]) if req.get("project_ids") else None
    name_filter = req.get("display_name")
    meta_filter = req.get("user_metadata") or {}
    status_types = {s.get("type") for s in (req.get("statuses") or []) if isinstance(s, dict)} or None
    cur = req.get("cursor")
    cur_key = (
      (datetime.datetime.fromisoformat(cur["last_created_at"]).timestamp(), cur["last_session_id"]) if cur else None
    )
    ckpts_by_run = group_checkpoints()
    matched: list[tuple[float, str, dict]] = []
    for sess in ctrl.list_session_records():
      sid = sess["session_id"]
      if sid_filter and sid != sid_filter:
        continue
      if proj_filter and sess["project_id"] not in proj_filter:
        continue
      if name_filter is not None and sess.get("display_name") != name_filter:
        continue
      umeta = sess.get("user_metadata") or {}
      if any(umeta.get(k) != v for k, v in meta_filter.items()):
        continue
      status = session_status_view(sess)
      if status_types and status["type"] not in status_types:
        continue
      ts = norm_ts(sess["created"])
      if cur_key is not None and (ts, sid) >= cur_key:
        continue
      s_ckpts = [c for rid in sess["runs"] for c in ckpts_by_run.get(rid, ())]
      summary = {
        "session_id": sid,
        "created_at": iso(ts),
        "owner": "local",
        "project_id": sess["project_id"],
        "status": status,
        "checkpoints_count": len(s_ckpts),
        "display_name": sess.get("display_name"),
        "user_metadata": sess.get("user_metadata"),
        "checkpoint_storage_bytes": sum(c.size for c in s_ckpts),
      }
      matched.append((ts, sid, summary))
    matched.sort(key=lambda x: (x[0], x[1]), reverse=True)
    page = matched[:limit]
    next_cursor = (
      {"last_created_at": iso(page[-1][0]), "last_session_id": page[-1][1]} if len(matched) > limit else None
    )
    return {"sessions": [s for _, _, s in page], "next_cursor": next_cursor}

  @r.put("/api/v1/sessions/{session_id}/project")
  async def assign_session_project(session_id: str, project_id: str = Body(embed=True)):
    if not ctrl.assign_session_project(session_id, project_id):
      raise HTTPException(404, f"no session {session_id}")

  @r.get("/api/v1/sessions/{session_id}/trace_export/download")
  async def download_session_trace(session_id: str):
    sess = ctrl.get_session(session_id)
    if sess is None:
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

  @r.get("/api/v1/sessions/{session_id}/trace_export")
  async def export_session_trace(session_id: str, request: Request):
    if ctrl.get_session(session_id) is None:
      raise HTTPException(404, f"no session {session_id}")
    base = str(request.base_url).rstrip("/")
    return {"status": "ready", "url": f"{base}/api/v1/sessions/{session_id}/trace_export/download"}

  @r.get("/api/v1/sessions/{session_id}")
  async def session_info(session_id: str, access_scope: str = "owned"):
    if (session := ctrl.get_session(session_id)) is None:
      raise HTTPException(404, f"no session {session_id}")
    return session

  return r, transfers
