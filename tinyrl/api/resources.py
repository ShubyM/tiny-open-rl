"""SDK catalog routes and expiring external-weight URLs."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse

from tinyrl.control import catalog
from tinyrl.control.catalog import iso, page, public, user_metadata
from tinyrl.types import Checkpoint

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def check_ttl(seconds: int | None):
  if seconds is not None and not 3600 <= seconds <= 10 * 365 * 24 * 3600:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


@dataclass
class Transfer:
  folder: Path
  files: tuple[str, ...]
  upload: dict | None = None
  version: str | None = None
  expires: float = field(default_factory=lambda: time.time() + 3600)
  lock: asyncio.Lock = field(default_factory=asyncio.Lock)
  finishing: asyncio.Task | None = None

  def busy(self):
    return self.lock.locked() or (self.finishing is not None and not self.finishing.done())

  async def write(self, name, stream):
    if name not in self.files:
      raise HTTPException(400, f"unexpected file {name}")
    async with self.lock:
      if self.finishing is not None:
        raise HTTPException(409, "upload is already finishing or complete")
      tmp = self.folder / "upload.part"
      try:
        async with await anyio.open_file(tmp, "wb") as file:
          async for chunk in stream:
            await file.write(chunk)
        tmp.replace(self.folder / name)
        self.version = None
      finally:
        tmp.unlink(missing_ok=True)

  async def publish(self, uid, get_store, ledger):
    async with self.lock:
      try:
        paths = [self.folder / name for name in self.files]
        if missing := [p.name for p in paths if not p.is_file()]:
          raise ValueError(f"missing uploaded files: {', '.join(missing)}")
        store = get_store()
        if self.version is None:
          self.version = uuid.uuid4().hex
          try:
            self.version = await asyncio.to_thread(
              store.publish, self.version, lambda dst: shutil.copytree(self.folder, dst, dirs_exist_ok=True)
            )
          except BaseException:
            self.version = None
            raise
        if store.remote:
          await asyncio.to_thread(store.upload_version, self.version.partition("@")[0])
        uri = ledger.import_weights(uid, self.upload, self.version, sum(p.stat().st_size for p in paths))
        shutil.rmtree(self.folder, ignore_errors=True)
        return {"tinker_path": uri}
      except BaseException:
        self.finishing = None
        raise


async def checkpoint_meta(checkpoint) -> dict:
  if checkpoint is None:
    return {}
  if not checkpoint.meta.get("legacy_header"):
    return checkpoint.meta
  # The old checkpoint rows kept the model description only in the immutable safetensors header.
  from tinyrl.storage.store import Store

  try:
    meta = await asyncio.to_thread(lambda: Store().read_meta(checkpoint.version))
  except (OSError, IndexError, ValueError):
    return {}
  return Checkpoint.model_info(meta)


class Resources:
  def __init__(self, store):
    self.store = store
    self.transfers: dict[str, Transfer] = {}

  def get_store(self):
    if self.store is None:
      from tinyrl.storage.store import Store

      self.store = Store()
    return self.store

  def pins(self):
    return {
      t.version.partition("@")[0]
      for t in self.transfers.values()
      if t.version and (t.finishing is None or not t.finishing.done())
    }

  def collect(self, now=None):
    now = time.time() if now is None else now
    for uid, t in list(self.transfers.items()):
      if t.expires <= now and not t.busy():
        del self.transfers[uid]
        if t.upload is not None:
          shutil.rmtree(t.folder, ignore_errors=True)

  async def close(self):
    await asyncio.gather(*(t.finishing for t in self.transfers.values() if t.finishing), return_exceptions=True)
    self.collect(float("inf"))

  def links(self, request, transfer):
    self.collect()
    uid = uuid.uuid4().hex
    self.transfers[uid] = transfer
    verb = "download" if transfer.upload is None else "upload"
    base = f"{request.base_url}api/v1/external_weights/{verb}/{uid}/"
    result = {"urls": {f: base + quote(f, safe="") for f in transfer.files}, "expires": iso(transfer.expires)}
    if transfer.upload is not None:
      result["upload_id"] = uid
    return result

  def grant(self, uid, *, upload):
    t = self.transfers.get(uid)
    if t is None or t.expires <= time.time() or (t.upload is not None) != upload:
      self.collect()
      raise HTTPException(404, "expired or unknown transfer")
    return t


def install_resources(api: FastAPI, ledger, *, store=None):
  resources = Resources(store)

  router = APIRouter(prefix="/api/v1")
  api.state.resources = resources

  @router.post("/create_session")
  async def create_session(req: dict[str, Any] | None = Body(None)):
    body, sid = req or {}, f"sess-{uuid.uuid4().hex[:12]}"
    tags = dict(tag.partition("=")[::2] for tag in body.get("tags") or ())
    user = body.get("user_metadata") or {}
    ledger.heartbeat_session(
      sid,
      tags | user,
      user_metadata=user,
      project_id=body.get("project_id") or "default",
      display_name=body.get("display_name"),
    )
    return {"type": "create_session", "session_id": sid}

  @router.post("/sessions/{session_id}/finish")
  async def finish_session(session_id: str, req: dict[str, Any] | None = Body(None)):
    reason = (req or {}).get("reason")
    ledger.heartbeat_session(
      session_id, finish=True, finish_reason=reason.get("type") if isinstance(reason, dict) else reason
    )
    return {"status": "ok"}

  @router.get("/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    ids = sorted(ledger.sessions, key=lambda sid: (-ledger.sessions[sid]["created"], sid))
    start = max(0, offset)
    return {"sessions": ids[start : start + max(0, limit)]}

  @router.get("/sessions/{session_id}")
  async def session(session_id: str, access_scope: str = "owned"):
    if (s := ledger.get_session(session_id)) is None:
      raise HTTPException(404, f"no session {session_id}")
    return s | {"user_metadata": user_metadata(s)}

  @router.put("/sessions/{session_id}/project")
  async def project(session_id: str, project_id: str = Body(embed=True)):
    if not project_id:
      raise ValueError("project_id is required")
    if not ledger.assign_project(session_id, project_id):
      raise HTTPException(404, f"no session {session_id}")

  @router.get("/sessions/{session_id}/trace_export/download")
  async def download_session_trace(session_id: str):
    runs = set((await session(session_id))["runs"])
    return {
      "traceEvents": [
        {
          "name": e.kind,
          "cat": "tinyrl",
          "ph": "i",
          "ts": int(e.t * 1e6),
          "pid": session_id,
          "tid": e.body.get("run", "session"),
          "args": e.body,
        }
        for e in ledger.events
        if e.body.get("run") in runs or e.body.get("session") == session_id
      ]
    }

  @router.get("/sessions/{session_id}/trace_export")
  async def export_trace(session_id: str, request: Request):
    await session(session_id)
    return {"status": "ready", "url": str(request.url_for("download_session_trace", session_id=session_id))}

  @router.get("/training_runs")
  async def list_runs(limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None):
    return catalog.training_runs(ledger, project=project_id, limit=limit, offset=offset)

  @router.get("/training_runs/{run}")
  async def training_run(run: str, access_scope: str = "owned"):
    rows = catalog.training_runs(ledger, run_id=run)["training_runs"]
    if not rows:
      raise HTTPException(404, f"no training run {run}")
    return rows[0]

  @router.get("/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return {"checkpoints": [public(c) for c in ledger.list_checkpoints(run)]}

  @router.get("/checkpoints")
  async def all_checkpoints(limit: int = 100, offset: int = 0):
    result = page("checkpoints", ledger.list_checkpoints(), limit, offset)
    result["checkpoints"] = [public(c) for c in result["checkpoints"]]
    return result

  @router.post("/sessions/search")
  @router.post("/checkpoints/search")
  async def search(request: Request, req: dict[str, Any] = Body({})):
    return catalog.search(ledger, request.url.path.rsplit("/", 2)[-2], req)

  @router.post("/copy_weights")
  async def copy_weights(req: dict[str, Any] = Body()):
    return {"tinker_path": ledger.copy_weights(req, check_ttl(req.get("ttl_seconds")))}

  @router.post("/training_runs/{run}/checkpoints/{cid:path}/publish")
  @router.delete("/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def publish_checkpoint(run: str, cid: str, request: Request):
    if not ledger.modify_checkpoint(
      f"tinker://{run}/{cid}", lambda c: replace(c, meta=c.meta | {"public": request.method == "POST"})
    ):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @router.put("/training_runs/{run}/checkpoints/{cid:path}/ttl")
  async def checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    if not ledger.set_checkpoint_ttl(f"tinker://{run}/{cid}", check_ttl(ttl_seconds)):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @router.delete("/training_runs/{run}/checkpoints/{cid:path}")
  async def delete_checkpoint(run: str, cid: str):
    if not ledger.delete_checkpoint(f"tinker://{run}/{cid}"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @router.get("/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
  async def download_start(run: str, cid: str, request: Request):
    if not cid.startswith("external_weights/"):
      raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
    if (checkpoint := ledger.get_checkpoint(f"tinker://{run}/{cid}")) is None:
      raise HTTPException(404, f"no checkpoint {cid} in {run}")
    folder, _ = await asyncio.to_thread(resources.get_store().local_folder, checkpoint.version)
    root = Path(folder)
    files = tuple(sorted(p.name for p in root.iterdir() if p.is_file()))
    return resources.links(request, Transfer(root, files, version=checkpoint.version))

  @router.get("/external_weights/download/{token}/{filename:path}")
  async def download(token: str, filename: str):
    t = resources.grant(token, upload=False)
    if filename not in t.files:
      raise HTTPException(404, f"no file {filename}")
    folder, _ = await asyncio.to_thread(resources.get_store().local_folder, t.version)
    target = (Path(folder) / filename).resolve()
    if Path(folder).resolve() not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @router.post("/external_weights_upload_start")
  async def upload_start(request: Request, req: dict[str, Any] = Body()):
    if not req.get("base_model"):
      raise ValueError("base_model is required")
    return resources.links(request, Transfer(Path(tempfile.mkdtemp(prefix="tinyrl-ext-up-")), ADAPTER_FILES, req))

  @router.put("/external_weights/upload/{upload_id}/{filename:path}")
  async def upload_file(upload_id: str, filename: str, request: Request):
    await resources.grant(upload_id, upload=True).write(filename, request.stream())
    return Response(status_code=200)

  @router.post("/external_weights_upload_finish")
  async def upload_finish(upload_id: str = Body(embed=True)):
    t = resources.grant(upload_id, upload=True)
    if t.finishing is None:
      t.finishing = asyncio.create_task(t.publish(upload_id, resources.get_store, ledger))
    return await asyncio.shield(t.finishing)

  api.include_router(router)
  return resources
