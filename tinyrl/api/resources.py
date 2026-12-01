"""SDK catalog routes and expiring external-weight URLs."""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse

from tinyrl.control import catalog
from tinyrl.control.catalog import iso, user_metadata

URL_TTL, PIN_RENEWAL_S = 3600, 60.0
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def check_ttl(seconds: int | None):
  if seconds is not None and not 3600 <= seconds <= 10 * 365 * 24 * 3600:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


def links(request, verb, uid, files, expires):
  base = f"{request.base_url}api/v1/external_weights/{verb}/{uid}/"
  return {"urls": {f: base + quote(f, safe="") for f in files}, "expires": iso(expires)}


@dataclass
class Upload:
  folder: Path
  request: dict
  version: str | None = None
  expires: float = field(default_factory=lambda: time.time() + URL_TTL)
  uid: str = field(default_factory=lambda: uuid.uuid4().hex)
  lock: asyncio.Lock = field(default_factory=asyncio.Lock)
  finishing: asyncio.Task | None = None

  def busy(self):
    return self.lock.locked() or (self.finishing is not None and not self.finishing.done())

  async def write(self, name, stream, db):
    if name not in ADAPTER_FILES:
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
        if self.version:
          db.pin_transfer(self.uid, self.version, 0)
          self.version = None
      finally:
        tmp.unlink(missing_ok=True)

  async def publish(self, get_store, ledger):
    async with self.lock:
      try:
        paths = [self.folder / name for name in ADAPTER_FILES]
        if missing := [p.name for p in paths if not p.is_file()]:
          raise ValueError(f"missing uploaded files: {', '.join(missing)}")
        size = sum(p.stat().st_size for p in paths)
        while True:
          self.version = self.version or uuid.uuid4().hex
          upload, until, continuous = None, None, True
          while True:
            with ledger.db:
              now = time.time()
              continuous = continuous and (until is None or now < until)
              until = max(self.expires, now + PIN_RENEWAL_S)
              ledger.db.pin_transfer(self.uid, self.version, until)
            if upload is None:
              upload = asyncio.create_task(asyncio.to_thread(get_store().publish_draft, self.version, self.folder))
            if (await asyncio.wait([upload], timeout=max(0, until - time.time()) / 2))[0]:
              break
          upload.result()
          with ledger.db:
            if continuous and time.time() < until:
              uri = ledger.import_weights(self.uid, self.request, self.version, size)
              ledger.db.pin_transfer(self.uid, self.version, 0)
              break
          self.version = None  # A suspended gateway can lose its pin during upload. Publish a fresh immutable object.
        shutil.rmtree(self.folder, ignore_errors=True)
        return {"tinker_path": uri}
      except BaseException:
        self.finishing = None
        if self.version:
          ledger.db.pin_transfer(self.uid, self.version, self.expires)
        raise


class Resources:
  def __init__(self, store, db):
    self.store, self.db = store, db
    self.uploads: dict[str, Upload] = {}

  def get_store(self):
    if self.store is None:
      from tinyrl.storage.store import Store

      self.store = Store()
    return self.store

  def collect(self, now=None):
    now = time.time() if now is None else now
    for uid, upload in list(self.uploads.items()):
      if upload.expires <= now and not upload.busy():
        del self.uploads[uid]
        if upload.version:
          self.db.pin_transfer(uid, upload.version, 0)
        shutil.rmtree(upload.folder, ignore_errors=True)

  async def close(self):
    await asyncio.gather(*(u.finishing for u in self.uploads.values() if u.finishing), return_exceptions=True)
    self.collect(float("inf"))

  def upload(self, uid):
    if not (u := self.uploads.get(uid)) or u.expires <= time.time():
      self.collect()
      raise HTTPException(404, "expired or unknown transfer")
    return u


def install_resources(api: FastAPI, ledger, *, store=None):
  resources = Resources(store, ledger.db)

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
    rows = ledger.db.conn.execute(
      "SELECT id FROM sessions ORDER BY created DESC,id LIMIT ? OFFSET ?",
      (max(0, limit), max(0, offset)),
    )
    return {"sessions": [sid for (sid,) in rows]}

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
    return catalog.checkpoints(ledger, run)

  @router.get("/checkpoints")
  async def all_checkpoints(limit: int = 100, offset: int = 0):
    return catalog.checkpoints(ledger, limit=limit, offset=offset)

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
    if not ledger.publish_checkpoint(f"tinker://{run}/{cid}", request.method == "POST"):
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
    uri = f"tinker://{run}/{cid}"
    if (checkpoint := ledger.get_checkpoint(uri)) is None:
      raise HTTPException(404, f"no checkpoint {cid} in {run}")
    files = await asyncio.to_thread(resources.get_store().filenames, checkpoint.version)
    uid, expires = uuid.uuid4().hex, time.time() + URL_TTL
    with ledger.db:
      if not (current := ledger.get_checkpoint(uri)) or current.version != checkpoint.version:
        raise HTTPException(404, f"checkpoint {cid} changed during download authorization")
      ledger.db.pin_transfer(uid, checkpoint.version, expires, files)
    return links(request, "download", uid, files, expires)

  @router.get("/external_weights/download/{token}/{filename:path}")
  async def download(token: str, filename: str):
    grant = ledger.one(
      "SELECT version FROM transfers WHERE token=? AND expires>? AND ? IN (SELECT value FROM json_each(files))",
      (token, time.time(), filename),
    )
    if not grant:
      raise HTTPException(404, "expired or unknown download")
    folder, _ = await asyncio.to_thread(resources.get_store().local_folder, grant.version)
    target = (Path(folder) / filename).resolve()
    if Path(folder).resolve() not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @router.post("/external_weights_upload_start")
  async def upload_start(request: Request, req: dict[str, Any] = Body()):
    if not req.get("base_model"):
      raise ValueError("base_model is required")
    resources.collect()
    u = Upload(resources.get_store().draft_folder(), req)
    resources.uploads[u.uid] = u
    return links(request, "upload", u.uid, ADAPTER_FILES, u.expires) | {"upload_id": u.uid}

  @router.put("/external_weights/upload/{upload_id}/{filename:path}")
  async def upload_file(upload_id: str, filename: str, request: Request):
    await resources.upload(upload_id).write(filename, request.stream(), ledger.db)
    return Response(status_code=200)

  @router.post("/external_weights_upload_finish")
  async def upload_finish(upload_id: str = Body(embed=True)):
    t = resources.upload(upload_id)
    if t.finishing is None:
      t.finishing = asyncio.create_task(t.publish(resources.get_store, ledger))
    return await asyncio.shield(t.finishing)

  api.include_router(router)
  return resources
