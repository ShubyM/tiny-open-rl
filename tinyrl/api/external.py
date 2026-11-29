"""Optional streaming external-weights HTTP proxy (the only API module that lazily opens Store)."""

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
from fastapi.responses import FileResponse

from tinyrl.control.controller import Controller

LINK_TTL_S = 3600


def _iso(ts: float) -> str:
  return datetime.datetime.fromtimestamp(ts, datetime.UTC).isoformat()


class ExternalWeights:
  """Bounded, streaming download/upload staging for Tinker external_weights endpoints."""

  def __init__(self, ctrl: Controller, store=None):
    self.ctrl = ctrl
    self._store = store
    self._owns_store = store is None
    self.downloads: dict[str, tuple[str, float]] = {}  # token -> (folder, expires)
    self.uploads: dict[str, dict[str, Any]] = {}  # upload_id -> staging metadata
    self.router = self._build_router()

  def get_store(self):
    if self._store is None:
      from tinyrl.storage.store import Store

      self._store = Store()
    return self._store

  def sweep(self, now: float | None = None) -> None:
    t = time.time() if now is None else now
    for tok in [k for k, (_, exp) in self.downloads.items() if exp <= t]:
      self.downloads.pop(tok, None)
    for uid in [k for k, e in self.uploads.items() if e["expires"] <= t]:
      if entry := self.uploads.pop(uid, None):
        shutil.rmtree(entry["dir"], ignore_errors=True)

  async def close(self) -> None:
    self.downloads.clear()
    for uid in list(self.uploads):
      if entry := self.uploads.pop(uid, None):
        shutil.rmtree(entry["dir"], ignore_errors=True)
    if self._store is not None and self._owns_store:
      store, self._store = self._store, None
      await asyncio.to_thread(store.close)

  def _build_router(self) -> APIRouter:
    router = APIRouter()

    @router.get("/api/v1/training_runs/{run}/checkpoints/{cid:path}/external_weights_urls")
    async def get_external_weights_urls(run: str, cid: str, request: Request):
      self.sweep()
      if not cid.startswith("external_weights/"):
        raise ValueError("get_external_weights_urls only accepts external_weights checkpoints")
      ckpt = self.ctrl.get_checkpoint(f"tinker://{run}/{cid}")
      if ckpt is None:
        raise HTTPException(404, f"no checkpoint {cid} in {run}")
      folder, _ = await asyncio.to_thread(self.get_store().local_folder, ckpt.version)
      token, expires = uuid.uuid4().hex, time.time() + LINK_TTL_S
      self.downloads[token] = (folder, expires)
      base = str(request.base_url).rstrip("/")
      files = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
      return {
        "urls": {f: f"{base}/api/v1/external_weights/download/{token}/{f}" for f in files},
        "expires": _iso(expires),
      }

    @router.get("/api/v1/external_weights/download/{token}/{filename:path}")
    async def download_external_weight_file(token: str, filename: str):
      self.sweep()
      entry = self.downloads.get(token)
      if entry is None:
        raise HTTPException(404, "download link expired or invalid")
      root = Path(entry[0]).resolve()
      target = (root / filename).resolve()
      if root not in target.parents or not target.is_file():
        raise HTTPException(404, f"no file {filename}")
      return FileResponse(target, media_type="application/octet-stream")

    @router.post("/api/v1/external_weights_upload_start")
    async def external_weights_upload_start(request: Request, req: dict[str, Any] = Body()):
      self.sweep()
      base_model = req.get("base_model")
      if not base_model:
        raise ValueError("base_model is required")
      upload_id, expires = uuid.uuid4().hex, time.time() + LINK_TTL_S
      files = ["adapter_config.json", "adapter_model.safetensors"]
      self.uploads[upload_id] = {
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
        "expires": _iso(expires),
      }

    @router.put("/api/v1/external_weights/upload/{upload_id}/{filename:path}")
    async def external_weights_upload_file(upload_id: str, filename: str, request: Request):
      self.sweep()
      entry = self.uploads.get(upload_id)
      if entry is None:
        raise HTTPException(404, "upload expired or unknown")
      if filename not in entry["files"]:
        raise HTTPException(400, f"unexpected file {filename}")
      dest = Path(entry["dir"]) / filename
      part = Path(entry["dir"]) / f".{filename}.{uuid.uuid4().hex}.part"
      try:
        with open(part, "wb") as f:
          async for chunk in request.stream():
            if chunk:
              await asyncio.to_thread(f.write, chunk)
        os.replace(part, dest)
      except BaseException:
        part.unlink(missing_ok=True)
        raise
      return Response(status_code=200)

    @router.post("/api/v1/external_weights_upload_finish")
    async def external_weights_upload_finish(upload_id: str = Body(embed=True)):
      self.sweep()
      entry = self.uploads.get(upload_id)
      if entry is None:
        raise HTTPException(404, f"unknown upload_id {upload_id}")
      if entry["tinker_path"]:
        return {"tinker_path": entry["tinker_path"]}
      src_dir = Path(entry["dir"])
      missing = [f for f in entry["files"] if not (src_dir / f).is_file()]
      if missing:
        raise ValueError(f"missing uploaded files: {', '.join(missing)}")

      def _publish() -> tuple[str, int]:
        st = self.get_store()
        size = sum((src_dir / f).stat().st_size for f in entry["files"])

        def _write(folder: Path) -> None:
          for f in entry["files"]:
            shutil.copy2(src_dir / f, folder / f)

        ver = st.publish(None, _write)
        if st.remote:
          st.upload_version(ver.partition("@")[0])
        return ver, size

      version, size = await asyncio.to_thread(_publish)
      lora = entry["lora_config"] or {}
      rank = int(lora.get("rank", 16))
      flags = {k: bool(lora.get(k, True)) for k in ("train_unembed", "train_mlp", "train_attn")}
      meta = {
        "base": entry["base_model"],
        "lora": rank > 0,
        "rank": rank,
        "flags": flags,
        "optimizer": False,
        **({"project_id": entry["project_id"]} if entry.get("project_id") else {}),
      }
      uri = self.ctrl.register_uploaded_checkpoint(entry["base_model"], rank, lora, version, size, meta)
      entry["tinker_path"] = uri
      shutil.rmtree(src_dir, ignore_errors=True)
      return {"tinker_path": uri}

    return router
