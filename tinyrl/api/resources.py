"""Session and checkpoint routes, including external weight uploads and downloads."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from filelock import AsyncFileLock

from tinyrl.control import queries

URL_TTL = 3600
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def check_ttl(seconds: int | None):
  if seconds is not None and not 3600 <= seconds <= 10 * 365 * 24 * 3600:
    raise HTTPException(400, "ttl_seconds must be between 3600 and 10 years")
  return seconds


def links(request, verb, uid, files, expires):
  base = f"{request.base_url}api/v1/external_weights/{verb}/{uid}/"
  return {"urls": {f: base + quote(f, safe="") for f in files}, "expires": queries.iso(expires)}


class WeightTransfers:
  def __init__(self, store, db):
    self.store = store
    self.db = db
    self.finishers = set()

  def get_store(self):
    if self.store is None:
      from tinyrl.storage.store import Store

      self.store = Store()
    return self.store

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
    row = self.db.one(query + " AND expires>?", (token, time.time()))
    if not row:
      raise HTTPException(404, "expired or unknown transfer")
    if row.receipt:
      yield folder, row
    else:
      async with AsyncFileLock(folder / "lock"):
        if not (row := self.db.one(query, (token,))):
          raise HTTPException(404, "expired or unknown transfer")
        yield folder, row

  async def write(self, token, name, stream):
    if name not in ADAPTER_FILES:
      raise HTTPException(400, f"unexpected file {name}")
    async with self.upload(token) as (folder, row):
      if row.receipt:
        raise HTTPException(409, "upload is finished")
      with (folder / "upload.part").open("wb") as file:
        async for chunk in stream:
          await asyncio.to_thread(file.write, chunk)
      self.db.sql("UPDATE transfers SET version='' WHERE token=?", (token,))
      (folder / "upload.part").replace(folder / name)

  async def finish(self, token):
    async with self.upload(token) as (folder, row):
      if row.receipt:
        return {"tinker_path": row.receipt}
      if missing := [name for name in ADAPTER_FILES if not (folder / name).is_file()]:
        raise ValueError(f"missing uploaded files: {', '.join(missing)}")
      version = row.version or uuid.uuid4().hex
      self.db.sql("UPDATE transfers SET version=? WHERE token=?", (version, token))
      size = sum((folder / name).stat().st_size for name in ADAPTER_FILES)
      await asyncio.to_thread(self.get_store().publish_draft, version, folder, ADAPTER_FILES)
      with self.db:
        uri = self.db.import_weights(token, json.loads(row.request), version, size)
        self.db.sql("UPDATE transfers SET version='',files=json_set(files,'$.receipt',?) WHERE token=?", (uri, token))
      for name in ADAPTER_FILES:
        (folder / name).unlink(missing_ok=True)
      return {"tinker_path": uri}


def install_resources(api: FastAPI, controller, *, store=None):
  db = controller.db
  transfers = WeightTransfers(store, db)

  @api.post("/api/v1/create_session")
  async def create_session(req: dict[str, Any] | None = Body(None)):
    body, sid = req or {}, f"sess-{uuid.uuid4().hex[:12]}"
    tags = dict(tag.partition("=")[::2] for tag in body.get("tags") or ())
    user = body.get("user_metadata") or {}
    db.heartbeat_session(
      sid,
      tags | user,
      user_metadata=user,
      project_id=body.get("project_id") or "default",
      display_name=body.get("display_name"),
    )
    return {"type": "create_session", "session_id": sid}

  @api.post("/api/v1/sessions/{session_id}/finish")
  async def finish_session(session_id: str, req: dict[str, Any] | None = Body(None)):
    reason = (req or {}).get("reason")
    db.finish_session(session_id, reason.get("type") if isinstance(reason, dict) else reason)
    controller.notify()
    return {"status": "ok"}

  @api.get("/api/v1/sessions")
  async def list_sessions(limit: int = 20, offset: int = 0, access_scope: str = "owned"):
    return {"sessions": db.session_ids(limit, offset)}

  @api.get("/api/v1/sessions/{session_id}")
  async def session(session_id: str, access_scope: str = "owned"):
    if (s := controller.get_session(session_id)) is None:
      raise HTTPException(404, f"no session {session_id}")
    return s | {"user_metadata": queries.user_metadata(s["user_metadata"], s["metadata"])}

  @api.put("/api/v1/sessions/{session_id}/project")
  async def project(session_id: str, project_id: str = Body(embed=True)):
    if not project_id:
      raise ValueError("project_id is required")
    if not db.assign_project(session_id, project_id):
      raise HTTPException(404, f"no session {session_id}")

  @api.get("/api/v1/sessions/{session_id}/trace_export/download")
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
        for e in controller.events
        if e.body.get("run") in runs or e.body.get("session") == session_id
      ]
    }

  @api.get("/api/v1/sessions/{session_id}/trace_export")
  async def export_trace(session_id: str, request: Request):
    await session(session_id)
    return {"status": "ready", "url": str(request.url_for("download_session_trace", session_id=session_id))}

  @api.get("/api/v1/training_runs")
  async def list_runs(limit: int = 20, offset: int = 0, access_scope: str = "owned", project_id: str | None = None):
    return queries.training_runs(db, project=project_id, limit=limit, offset=offset)

  @api.get("/api/v1/training_runs/{run}")
  async def training_run(run: str, access_scope: str = "owned"):
    rows = queries.training_runs(db, run_id=run)["training_runs"]
    if not rows:
      raise HTTPException(404, f"no training run {run}")
    return rows[0]

  @api.get("/api/v1/training_runs/{run}/checkpoints")
  async def list_checkpoints(run: str):
    return queries.checkpoints(db, run)

  @api.get("/api/v1/checkpoints")
  async def all_checkpoints(limit: int = 100, offset: int = 0):
    return queries.checkpoints(db, limit=limit, offset=offset)

  @api.post("/api/v1/checkpoints/search", name="search")
  async def search_checkpoints(req: dict[str, Any] = Body({})):
    return queries.search_checkpoints(db, req)

  @api.post("/api/v1/sessions/search", name="search")
  async def search_sessions(req: dict[str, Any] = Body({})):
    return queries.search_sessions(db, req)

  @api.post("/api/v1/copy_weights")
  async def copy_weights(req: dict[str, Any] = Body()):
    return {"tinker_path": db.copy_weights(req, check_ttl(req.get("ttl_seconds")))}

  @api.post("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}/publish")
  async def publish_checkpoint(run: str, cid: str, request: Request):
    if not db.publish_checkpoint(f"tinker://{run}/{cid}", request.method == "POST"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.put("/api/v1/training_runs/{run}/checkpoints/{cid:path}/ttl")
  async def checkpoint_ttl(run: str, cid: str, ttl_seconds: int | None = Body(None, embed=True)):
    if not db.set_checkpoint_ttl(f"tinker://{run}/{cid}", check_ttl(ttl_seconds)):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.delete("/api/v1/training_runs/{run}/checkpoints/{cid:path}")
  async def delete_checkpoint(run: str, cid: str):
    if not db.delete_checkpoint(f"tinker://{run}/{cid}"):
      raise HTTPException(404, f"no checkpoint {cid} in {run}")

  @api.get("/api/v1/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
  async def download_start(run: str, cid: str, request: Request):
    if not cid.startswith("external_weights/"):
      raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
    uri = f"tinker://{run}/{cid}"
    if (checkpoint := db.get_checkpoint(uri)) is None:
      raise HTTPException(404, f"no checkpoint {cid} in {run}")
    files = await asyncio.to_thread(transfers.get_store().filenames, checkpoint.version)
    uid, expires = uuid.uuid4().hex, time.time() + URL_TTL
    with db:
      if not (current := db.get_checkpoint(uri)) or current.version != checkpoint.version:
        raise HTTPException(404, f"checkpoint {cid} changed during download authorization")
      db.pin_transfer(uid, checkpoint.version, expires, files)
    return links(request, "download", uid, files, expires)

  @api.get("/api/v1/external_weights/download/{token}/{filename:path}")
  async def download(token: str, filename: str):
    grant = db.one(
      "SELECT version FROM transfers WHERE token=? AND expires>? AND json_type(files)='array' AND ? IN (SELECT value FROM json_each(files))",
      (token, time.time(), filename),
    )
    if not grant:
      raise HTTPException(404, "expired or unknown download")
    folder, _ = await asyncio.to_thread(transfers.get_store().local_folder, grant.version)
    target = (Path(folder) / filename).resolve()
    if Path(folder).resolve() not in target.parents or not target.is_file():
      raise HTTPException(404, f"no file {filename}")
    return FileResponse(target, media_type="application/octet-stream")

  @api.post("/api/v1/external_weights_upload_start")
  async def upload_start(request: Request, req: dict[str, Any] = Body()):
    if not req.get("base_model"):
      raise ValueError("base_model is required")
    uid, expires = transfers.create_upload(req)
    result = links(request, "upload", uid, ADAPTER_FILES, expires)
    if req.get("supports_urls_v2"):
      result["urls_v2"] = {name: {"url": url, "headers": {}} for name, url in result["urls"].items()}
    return result | {"upload_id": uid}

  @api.put("/api/v1/external_weights/upload/{upload_id}/{filename:path}")
  async def upload_file(upload_id: str, filename: str, request: Request):
    await transfers.write(upload_id, filename, request.stream())
    return Response(status_code=200)

  @api.post("/api/v1/external_weights_upload_finish")
  async def upload_finish(upload_id: str = Body(embed=True)):
    task = asyncio.create_task(transfers.finish(upload_id))
    transfers.finishers.add(task)
    task.add_done_callback(transfers.finishers.discard)
    return await asyncio.shield(task)

  return transfers
