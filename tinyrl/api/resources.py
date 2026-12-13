"""Session and checkpoint routes, including external weight uploads and downloads."""

import asyncio
import contextlib
import json
import time
import uuid
from functools import cached_property
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Body, HTTPException, Request, Response
from fastapi.responses import FileResponse
from filelock import AsyncFileLock

from tinyrl.control import queries

URL_TTL = 3600
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def required(value, detail):
  if value is None or value is False:
    raise HTTPException(404, detail)
  return value


def check_ttl(seconds: int | None):
  if seconds is not None and not 3600 <= seconds <= 10 * 365 * 24 * 3600:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


def links(request, verb, uid, files, expires):
  base = f"{request.base_url}api/v1/external_weights/{verb}/{uid}/"
  return {"urls": {f: base + quote(f, safe="") for f in files}, "expires": queries.iso(expires)}


class WeightTransfers:
  def __init__(self, store, db):
    self.db, self.finishers = db, set()
    if store is not None:
      self.store = store

  @cached_property
  def store(self):
    from tinyrl.storage.store import Store

    return Store()

  async def close(self):
    await asyncio.gather(*self.finishers, return_exceptions=True)

  def create_upload(self, request):
    token, expires = uuid.uuid4().hex, time.time() + URL_TTL
    self.db.pin_transfer(token, "", expires, {"request": request})
    (self.db.drafts / token).mkdir(mode=0o700, parents=True)
    return token, expires

  @contextlib.asynccontextmanager
  async def upload(self, token):
    folder = self.db.drafts / token
    query = "SELECT token,version,files->>'request' AS request,files->>'receipt' AS receipt FROM transfers WHERE token=? AND json_type(files)='object'"
    missing = "expired or unknown transfer"
    row = required(self.db.one(query + " AND expires>?", (token, time.time())), missing)
    if row.receipt:
      yield folder, row
    else:
      async with AsyncFileLock(folder / "lock"):
        yield folder, required(self.db.one(query, (token,)), missing)

  async def write(self, token, name, stream):
    if name not in ADAPTER_FILES:
      raise HTTPException(400, f"unexpected file {name}")
    async with self.upload(token) as (folder, row):
      if row.receipt:
        raise HTTPException(409, "upload is finished")
      part = folder / "upload.part"
      with part.open("wb") as file:
        async for chunk in stream:
          await asyncio.to_thread(file.write, chunk)
      self.db.sql("UPDATE transfers SET version='' WHERE token=?", (token,))
      part.replace(folder / name)

  async def finish(self, token):
    async with self.upload(token) as (folder, row):
      if row.receipt:
        return {"tinker_path": row.receipt}
      if missing := [name for name in ADAPTER_FILES if not (folder / name).is_file()]:
        raise ValueError(f"missing uploaded files: {', '.join(missing)}")
      version = row.version or uuid.uuid4().hex
      self.db.sql("UPDATE transfers SET version=? WHERE token=?", (version, token))
      size = sum((folder / name).stat().st_size for name in ADAPTER_FILES)
      await asyncio.to_thread(self.store.publish_draft, version, folder, ADAPTER_FILES)
      with self.db:
        uri = self.db.import_weights(token, json.loads(row.request), version, size)
        self.db.sql("UPDATE transfers SET version='',files=json_set(files,'$.receipt',?) WHERE token=?", (uri, token))
      for name in ADAPTER_FILES:
        (folder / name).unlink(missing_ok=True)
      return {"tinker_path": uri}


def install_resources(api: APIRouter, controller, *, store=None):
  db = controller.db
  transfers = WeightTransfers(store, db)

  @api.post("/create_session")
  async def create_session(req: dict | None = None):
    body, sid = req or {}, f"sess-{uuid.uuid4().hex[:12]}"
    tags = dict(tag.partition("=")[::2] for tag in body.get("tags") or ())
    user = body.get("user_metadata") or {}
    project = body.get("project_id") or "default"
    name = body.get("display_name")
    db.heartbeat_session(sid, tags | user, user_metadata=user, project_id=project, display_name=name)
    return {"type": "create_session", "session_id": sid}

  @api.post("/sessions/{session_id}/finish")
  async def finish_session(session_id: str, req: dict | None = None):
    reason = (req or {}).get("reason")
    db.finish_session(session_id, reason.get("type") if isinstance(reason, dict) else reason)
    controller.notify()
    return {"status": "ok"}

  @api.get("/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    return {"sessions": db.session_ids(limit, offset)}

  @api.get("/sessions/{session_id}")
  async def session(session_id: str, access_scope: str = "owned"):
    s = required(controller.get_session(session_id), f"no session {session_id}")
    return s | {"user_metadata": queries.user_metadata(s["user_metadata"], s["metadata"])}

  @api.put("/sessions/{session_id}/project")
  async def project(session_id: str, project_id: str = Body(embed=True)):
    if not project_id:
      raise ValueError("project_id is required")
    required(db.assign_project(session_id, project_id), f"no session {session_id}")

  @api.get("/sessions/{session_id}/trace_export/download")
  async def download_session_trace(session_id: str):
    runs = set((await session(session_id))["runs"])
    instant = dict(cat="tinyrl", ph="i", pid=session_id)
    events = [
      dict(instant, name=e.kind, ts=int(e.t * 1e6), tid=e.body.get("run", "session"), args=e.body)
      for e in controller.events
      if e.body.get("run") in runs or e.body.get("session") == session_id
    ]
    return {"traceEvents": events}

  @api.get("/sessions/{session_id}/trace_export")
  async def export_trace(session_id: str, request: Request):
    await session(session_id)
    return {"status": "ready", "url": str(request.url_for("download_session_trace", session_id=session_id))}

  @api.get("/training_runs")
  async def list_runs(limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None):
    return queries.training_runs(db, project=project_id, limit=limit, offset=offset)

  @api.get("/training_runs/{run}")
  async def training_run(run: str, access_scope: str = "owned"):
    rows = queries.training_runs(db, run_id=run)["training_runs"]
    return required(rows[0] if rows else None, f"no training run {run}")

  @api.get("/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return queries.checkpoints(db, run)

  @api.get("/checkpoints")
  async def all_checkpoints(limit: int = 100, offset: int = 0):
    return queries.checkpoints(db, limit=limit, offset=offset)

  @api.post("/checkpoints/search", name="search")
  async def search_checkpoints(req: dict = Body({})):
    return queries.search_checkpoints(db, req)

  @api.post("/sessions/search", name="search")
  async def search_sessions(req: dict = Body({})):
    return queries.search_sessions(db, req)

  @api.post("/copy_weights")
  async def copy_weights(req: dict):
    return {"tinker_path": db.copy_weights(req, check_ttl(req.get("ttl_seconds")))}

  checkpoint_path = "/training_runs/{run}/checkpoints/{cid:path}"

  def require_checkpoint(run, cid, operation, *args):
    return required(operation(f"tinker://{run}/{cid}", *args), f"no checkpoint {cid} in {run}")

  @api.post(checkpoint_path + "/publish")
  @api.delete(checkpoint_path + "/publish")
  async def publish_checkpoint(run: str, cid: str, request: Request):
    require_checkpoint(run, cid, db.publish_checkpoint, request.method == "POST")

  @api.put(checkpoint_path + "/ttl")
  async def checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    require_checkpoint(run, cid, db.set_checkpoint_ttl, check_ttl(ttl_seconds))

  @api.delete(checkpoint_path)
  async def delete_checkpoint(run: str, cid: str):
    require_checkpoint(run, cid, db.delete_checkpoint)

  @api.get(checkpoint_path + "/external_weights_urls")
  async def download_start(run: str, cid: str, request: Request):
    if not cid.startswith("external_weights/"):
      raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
    source = require_checkpoint(run, cid, db.get_checkpoint)
    files = await asyncio.to_thread(transfers.store.filenames, source.version)
    uid, expires = uuid.uuid4().hex, time.time() + URL_TTL
    with db:
      if not (current := db.get_checkpoint(source.uri)) or current.version != source.version:
        raise HTTPException(404, f"checkpoint {cid} changed during download authorization")
      db.pin_transfer(uid, source.version, expires, files)
    return links(request, "download", uid, files, expires)

  @api.get("/external_weights/download/{token}/{filename:path}")
  async def download(token: str, filename: str):
    grant = db.one(
      "SELECT version FROM transfers WHERE token=? AND expires>? AND json_type(files)='array' AND ? IN (SELECT value FROM json_each(files))",
      (token, time.time(), filename),
    )
    required(grant, "expired or unknown download")
    folder, _ = await asyncio.to_thread(transfers.store.local_folder, grant.version)
    target = (Path(folder) / filename).resolve()
    if Path(folder).resolve() not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @api.post("/external_weights_upload_start")
  async def upload_start(request: Request, req: dict):
    if not req.get("base_model"):
      raise ValueError("base_model is required")
    uid, expires = transfers.create_upload(req)
    result = links(request, "upload", uid, ADAPTER_FILES, expires)
    if req.get("supports_urls_v2"):
      result["urls_v2"] = {name: {"url": url, "headers": {}} for name, url in result["urls"].items()}
    return result | {"upload_id": uid}

  @api.put("/external_weights/upload/{upload_id}/{filename:path}")
  async def upload_file(upload_id: str, filename: str, request: Request):
    await transfers.write(upload_id, filename, request.stream())
    return Response(status_code=200)

  @api.post("/external_weights_upload_finish")
  async def upload_finish(upload_id: str = Body(embed=True)):
    task = asyncio.create_task(transfers.finish(upload_id))
    transfers.finishers.add(task)
    task.add_done_callback(transfers.finishers.discard)
    return await asyncio.shield(task)

  return transfers
