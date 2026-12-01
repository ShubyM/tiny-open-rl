"""Immutable safetensors checkpoints. The Controller binds each logical name to a version after the trainer commits.

Local saves rename a completed directory into objects/<id>. Bucket saves stage the same files in the node cache,
serve them to peers, and upload a per-version manifest last so readers see only complete versions.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import hashlib
import http.server
import io
import json
import math
import os
import shutil
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import aiohttp
import fsspec
from filelock import Timeout

if TYPE_CHECKING:
  import torch

from tinyrl.helpers import cached_directory, directory_lock, getenv, publish_directory, span

CKPT = getenv("CKPT", "/tmp/tinyrl")
CKPT_CACHE = getenv("CKPT_CACHE", "/tmp/tinyrl-cache")
SHARD_BYTES = getenv("SHARD_BYTES", 256 * 1024 * 1024)  # a full checkpoint this big is written as parallel shards
MAX_SHARDS = 16
# trim_cache() keeps CKPT_CACHE under this, oldest first. 0 is half its disk
CACHE_BYTES = getenv("CKPT_CACHE_BYTES", 0)


def object_id(name: str) -> bool:
  return len(name) == 32 and all(c in "0123456789abcdef" for c in name)


def nbytes(t: torch.Tensor, dtype: torch.dtype | None = None) -> int:
  return t.numel() * (dtype or t.dtype).itemsize


@functools.cache
def tensor_layout(dtype: torch.dtype) -> tuple[str, int]:
  """Ask the installed safetensors encoder for its dtype name and packing factor, with a zero-byte tensor."""
  import torch
  from safetensors.torch import save

  spec = json.loads(save({"t": torch.empty((0, 1), dtype=dtype, device="cpu")})[8:])["t"]
  return spec["dtype"], spec["shape"][-1]


def header(path: str | Path) -> dict:
  with open(path, "rb") as f:
    return read_header(f)


def read_header(f) -> dict:
  n = int.from_bytes(f.read(8), "little")
  return json.loads(json.loads(f.read(n)).get("__metadata__", {}).get("meta", "{}"))


def parallel(fn, *xs):
  if len(xs[0]) <= 1:
    return [fn(*x) for x in zip(*xs)]
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(xs[0])) as pool:
    return list(pool.map(fn, *xs))


def read_checkpoint(paths: list[Path]) -> tuple[dict[str, torch.Tensor], dict]:
  from safetensors.torch import load_file

  return {k: v for shard in parallel(load_file, paths) for k, v in shard.items()}, header(paths[0])


def file_manifest(folder: Path) -> bytes:
  """The outbox and the completed sidecar contain the same list. Older caches have only a directory."""
  for marker in (folder.with_suffix(".upload"), folder.with_suffix(".manifest")):
    with contextlib.suppress(FileNotFoundError):
      if data := marker.read_bytes():
        return data
  return json.dumps(sorted(os.listdir(folder))).encode()


class CacheFiles(http.server.SimpleHTTPRequestHandler):
  """Serves a node's cache to other nodes: a version's files, and a version folder as the JSON list of its files."""

  def list_directory(self, path: str) -> None:
    self.send_response(200)
    self.end_headers()  # HTTP/1.0: the body ends when the connection closes
    self.wfile.write(file_manifest(Path(path)))


class Store:
  def __init__(self, root: str | None = None, cache: str | None = None):
    self.root = (CKPT if root is None else root).rstrip("/")
    self.remote = "://" in self.root
    # a file:// URL makes folders as it writes. No listings cache: other nodes write the bucket, so exists() and glob() must look
    self.fs, self.base = fsspec.core.url_to_fs(self.root, auto_mkdir=True, use_listings_cache=False)
    if not self.remote:
      self.base = os.path.realpath(self.base)
    self.cache_root = CKPT_CACHE if cache is None else cache
    namespace = hashlib.sha256(self.root.encode()).hexdigest()[:16]
    self.cache = os.path.join(self.cache_root, namespace) if self.remote else self.cache_root
    self.objects = Path(self.cache) if self.remote else Path(self.base, "objects")
    self.unreferenced: dict[str, float] = {}
    self.stopping, self.uploader, self.server = threading.Event(), None, None
    self.peer = os.environ.get("CKPT_PEER", "")  # host:port of this node's cache server, set by start()

  def env(self) -> dict[str, str]:
    """What a worker process on this node needs to open the same store."""
    return {"CKPT": self.root, "CKPT_CACHE": self.cache_root, "CKPT_PEER": self.peer}

  def start(self) -> None:
    """Make this node's folders, serve its cache to other nodes, and upload its saves behind from now on. The node daemon calls it once."""
    # a sampler restored from a snapshot sees only the folders under /tmp and /dev/shm that exist when it restores
    for folder in [self.cache] + ([] if self.remote else [self.base]):
      os.makedirs(folder, exist_ok=True)
    if self.remote:  # other nodes copy a new save from here, rather than wait for its upload
      self.server = http.server.ThreadingHTTPServer(("", 0), lambda *a: CacheFiles(*a, directory=self.cache))
      threading.Thread(target=self.server.serve_forever, daemon=True).start()
      self.peer = f"{socket.gethostbyname(socket.gethostname())}:{self.server.server_port}"
      self.uploader = threading.Thread(target=self.keep_uploading, daemon=True)
      self.uploader.start()

  def keep_uploading(self) -> None:
    while not self.stopping.wait(0.25):  # seconds between looks for new saves
      with contextlib.suppress(Exception):  # it logs a failed upload. On any failure the next pass retries
        self.upload_pending_saves()

  def close(self) -> None:
    """Return once every save this node made has uploaded."""
    self.stopping.set()
    if self.uploader:
      self.uploader.join()
      self.upload_pending_saves()
    if self.server:  # the bucket has every save now
      self.server.shutdown()
      self.server.server_close()

  # ***** put *****

  @staticmethod
  def write_safetensors(
    path: str | Path, tensors: dict[str, torch.Tensor], meta: dict, dtype: torch.dtype | None = None, rank=0
  ) -> None:
    """Stream a shard in bounded pieces. Each writer holds at most one host copy of one piece."""
    import torch

    head, at = {"__metadata__": meta}, 0
    for name, value in tensors.items():
      disk_type, packing = tensor_layout(dtype or value.dtype)
      shape = list(value.shape)
      if packing != 1:
        if not shape:
          raise ValueError(f"packed dtype {disk_type} requires a final dimension")
        shape[-1] *= packing
      head[name] = {"dtype": disk_type, "shape": shape, "data_offsets": [at, at + nbytes(value, dtype)]}
      at += nbytes(value, dtype)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    from torch.distributed.tensor import DTensor

    # Each rank owns its own descriptor. Creating a file must never truncate another rank's finished interval.
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o666), "r+b") as f:
      f.truncate(8 + len(h) + at)
      if rank == 0:
        f.write(len(h).to_bytes(8, "little") + h)
      for name, value in tensors.items():
        start = head[name]["data_offsets"][0]
        if isinstance(value, DTensor):
          (chunk,) = value.__create_chunk_list__()
          if chunk.sizes[1:] != value.shape[1:]:
            raise ValueError("checkpoint writer requires row-sharded FSDP parameters")
          start += chunk.offsets[0] * math.prod(value.shape[1:]) * (dtype or value.dtype).itemsize
          value = value._local_tensor
        elif rank:
          continue  # replicated adapters and Adam step counters are written once
        f.seek(8 + len(h) + start)
        flat = value.detach().contiguous().reshape(-1)
        for chunk in flat.split(64 * 1024**2 // flat.element_size()):
          f.write(chunk.to(dtype or flat.dtype).cpu().view(torch.uint8).numpy())

  @classmethod
  def write_checkpoint_files(cls, folder: Path, tensors: dict[str, torch.Tensor], info: dict, rank=0) -> int:
    """Write a checkpoint into folder."""
    import torch

    dtype = getattr(torch, info["export_dtype"]) if "export_dtype" in info else None
    lora, cfg, total = info.get("lora"), info.get("config"), sum(nbytes(t, dtype) for t in tensors.values())
    n = max(1, min(MAX_SHARDS, len(tensors))) if not lora and total >= SHARD_BYTES else 1
    stem = ("adapter_model" if lora else "model") if cfg else "state"
    shards, sizes = [{} for _ in range(n)], [0] * n
    for k, v in sorted(tensors.items(), key=lambda kv: nbytes(kv[1], dtype), reverse=True):
      i = sizes.index(min(sizes))
      shards[i][k], sizes[i] = v, sizes[i] + nbytes(v, dtype)
    shards = [s for s in shards if s] or [{}]
    n = len(shards)
    weights = [f"{stem}.safetensors"] if n == 1 else [f"{stem}-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    if cfg and rank == 0:
      (folder / ("adapter_config.json" if lora else "config.json")).write_text(json.dumps(cfg))
      if n > 1:
        weight_map = {k: name for name, shard in zip(weights, shards) for k in shard}
        index = {"metadata": {"total_size": total}, "weight_map": weight_map}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    meta = {"meta": json.dumps(info)}
    parallel(lambda name, shard: cls.write_safetensors(folder / name, shard, meta, dtype, rank), weights, shards)
    return total

  @contextlib.contextmanager
  def writing(self, version: str | None):
    version = version or uuid.uuid4().hex
    if not object_id(version):
      raise ValueError(f"invalid checkpoint version {version!r}")
    dest = self.objects / version
    scratch = dest.with_suffix(".writing")
    if scratch.exists():
      raise FileExistsError(f"version {version} is being written")
    with directory_lock(dest), publish_directory(dest, scratch) as folder:
      if dest.exists():
        raise FileExistsError(f"version {version} already exists")
      yield folder, f"{version}@{self.peer}" if self.remote and self.peer else version
      if self.remote:
        (self.objects / f"{version}.upload").write_bytes(json.dumps(sorted(os.listdir(folder))).encode())

  def publish_draft(self, version: str, source: Path, names) -> None:
    """Draft writes replace files atomically. An immutable snapshot can share their inodes and retry its upload."""

    if not object_id(version):
      raise ValueError(f"invalid checkpoint version {version!r}")
    self.objects.mkdir(parents=True, exist_ok=True)
    if self.remote:
      dest = f"{self.base}/objects/{version}"
      if self.fs.exists(f"{dest}/manifest.json"):
        return  # Another gateway may have committed the files before its database transaction failed.
      if source.stat().st_dev != self.objects.stat().st_dev:
        self.write_bucket(dest, source, json.dumps(sorted(names)).encode())
        return
    if self.cached_folder(version) is None:
      with self.writing(version) as (folder, _):
        for name in names:
          try:
            os.link(source / name, folder / name)
          except OSError:
            shutil.copy2(source / name, folder / name)
    self.upload_version(version)

  @span("store.put")
  def put(self, tensors: dict[str, torch.Tensor], meta: dict | None = None, *, version: str | None = None) -> str:
    with self.writing(version) as (folder, ref):
      self.write_checkpoint_files(folder, tensors, meta or {})
    return ref

  def put_blob(self, data: bytes, *, version: str | None = None, durable: bool = False) -> str:
    with self.writing(version) as (folder, ref):
      (folder / "blob.bin").write_bytes(data)
    if durable and self.remote:
      self.upload_version(ref.partition("@")[0])
    return ref

  def get_blob(self, reference: str) -> bytes:
    return self.read_cached(reference, lambda folder: (folder / "blob.bin").read_bytes())

  def read_stability(self, records):
    """Map each object once per rank. Each sequence keeps its slice alive through cache eviction."""
    import numpy as np

    @functools.cache
    def blob(version):
      return self.read_cached(version, lambda folder: np.memmap(folder / "blob.bin", mode="r", dtype=np.uint8))

    def read(record):
      if isinstance(record, bytes):
        return record
      version, offset, length = record
      return blob(version)[offset : offset + length]

    return {sequence: read(record) for sequence, record in records.items()}

  def write_bucket(self, dest, folder, manifest):
    names = json.loads(manifest)
    parallel(self.fs.put_file, [str(folder / n) for n in names], [f"{dest}/{n}" for n in names])
    self.fs.pipe_file(f"{dest}/manifest.json", manifest)

  def upload_version(self, version: str) -> None:
    if not self.remote:
      return
    with directory_lock(self.objects / version):
      job = Path(self.cache, f"{version}.upload")
      folder = Path(self.cache, version)
      if not job.exists() or not folder.is_dir():
        return
      dest = f"{self.base}/objects/{version}"
      data = file_manifest(folder)
      self.write_bucket(dest, folder, data)
      folder.with_suffix(".manifest").write_bytes(data)  # retain the peer's file list after its outbox is consumed
      job.unlink(missing_ok=True)

  def upload_pending_saves(self) -> None:
    """An independent, retryable upload per immutable version. Publish its manifest after its files."""
    if not self.remote:
      return
    for job in list(Path(self.cache).glob("*.upload")):
      version = job.stem
      try:
        self.upload_version(version)
      except Exception as exc:
        print(f"upload failed for {version}, trying again: {exc!r}", file=sys.stderr, flush=True)

  def cached_folder(self, reference: str) -> str | None:
    """Inspect local availability without fetching or extending the cache entry's life."""
    version = reference.partition("@")[0]
    path = self.objects / version
    return str(path) if object_id(version) and path.is_dir() else None

  def read_files(self, reference, local, remote):
    """Try the immutable local, peer and bucket sources. A failed peer operation retries against the bucket."""
    version, _, peer = (reference or "").partition("@")
    if not object_id(version):
      raise ValueError(f"no checkpoint for version {version!r}")
    folder = self.objects / version
    if folder.is_dir():
      try:
        if self.remote:
          os.utime(folder)
        return local(folder)
      except FileNotFoundError:
        if not self.remote:
          raise
        # Eviction may have removed a member before removing the directory. Reopen a complete remote copy.
    if not self.remote:
      raise ValueError(f"no checkpoint for version {version}")

    def read(fs, prefix, listing):
      names = json.loads(fs.cat_file(f"{prefix}/{listing}"))
      if not all(isinstance(n, str) and n not in ("", ".", "..") and Path(n).name == n for n in names):
        raise ValueError("a checkpoint manifest must name files in its directory")
      return remote(folder, fs, prefix, names)

    if peer:
      with contextlib.suppress(Exception):
        http = fsspec.filesystem(
          "http", client_kwargs={"timeout": aiohttp.ClientTimeout(sock_connect=10, sock_read=10)}
        )
        return read(http, f"http://{peer}/{version}", "")
    dest = f"{self.base}/objects/{version}"
    if not self.fs.exists(f"{dest}/manifest.json"):
      raise ValueError(f"version {version} has not landed" + (f", and {peer} failed to copy" if peer else ""))
    return read(self.fs, dest, "manifest.json")

  def read_cached(self, reference, read):
    def copy(folder, fs, prefix, names):
      def fill(tmp):
        parallel(lambda n: fs.get_file(f"{prefix}/{n}", f"{tmp}/{n}"), names)
        marker = Path(tmp, ".files")
        marker.write_text(json.dumps(names))
        marker.replace(folder.with_suffix(".manifest"))

      with cached_directory(folder, fill):
        return read(folder)

    return self.read_files(reference, read, copy)

  def local_folder(self, reference: str) -> tuple[str, str]:
    folder = self.read_cached(reference, str)
    return folder, Path(folder).name

  def filenames(self, reference):
    return sorted(
      self.read_files(
        reference, lambda folder: json.loads(file_manifest(folder)), lambda folder, fs, prefix, names: names
      )
    )

  def weight_files(self, version: str) -> list[Path]:
    folder, _ = self.local_folder(version)
    return sorted(Path(folder).glob("*.safetensors"))

  def read_meta(self, reference: str) -> dict:
    def read(folder, fs, prefix, names):
      first = sorted(n for n in names if n.endswith(".safetensors"))[0]
      # The node HTTP server streams files. Read its header in one stream even when it exceeds a range block.
      block_size = 0 if prefix.startswith(("http://", "https://")) else 8192
      with io.BufferedReader(fs.open(f"{prefix}/{first}", "rb", block_size=block_size)) as f:
        return read_header(f)

    return self.read_files(reference, lambda folder: header(sorted(folder.glob("*.safetensors"))[0]), read)

  @span("store.get")
  def get(self, version: str) -> tuple[dict[str, torch.Tensor], dict]:
    return read_checkpoint(self.weight_files(version))

  def versions(self) -> set[str]:
    found = {os.path.basename(p).removesuffix(".writing") for p in self.fs.glob(f"{self.base}/objects/*")}
    if self.remote and os.path.isdir(self.cache):
      found.update(entry.name.split(".", 1)[0] for entry in os.scandir(self.cache))
    return {name for name in found if object_id(name)}

  def sweep(self, unused: set[str], grace: float) -> None:
    """Allow in-flight reads a grace period after a version first becomes unreachable."""
    now = time.monotonic()
    self.unreferenced = {v: self.unreferenced.get(v, now) for v in unused}
    for version in [v for v, since in self.unreferenced.items() if now - since >= grace]:
      with contextlib.suppress(Timeout), directory_lock(self.objects / version).acquire(timeout=0):
        if self.remote:
          with contextlib.suppress(FileNotFoundError):
            self.fs.rm(f"{self.base}/objects/{version}", recursive=True)
          (self.objects / f"{version}.upload").unlink(missing_ok=True)
        for suffix in ("", ".writing", ".building"):
          shutil.rmtree(self.objects / (version + suffix), ignore_errors=True)
        if self.remote:
          (self.objects / f"{version}.manifest").unlink(missing_ok=True)
    self.trim_cache()

  def trim_cache(self) -> None:
    """Remove oldest uploaded checkpoints in CKPT_CACHE until under CKPT_CACHE_BYTES."""
    if not os.path.isdir(self.cache):
      return
    limit = CACHE_BYTES or shutil.disk_usage(self.cache).total // 2
    entries = []
    for folder in Path(self.cache).iterdir():
      if object_id(folder.name) and folder.is_dir() and not folder.with_suffix(".upload").exists():
        # Another process may evict this version during the size survey.
        with contextlib.suppress(FileNotFoundError):
          size = sum(member.stat().st_size for member in folder.iterdir())
          entries.append((folder.stat().st_mtime, size, folder))
    total = sum(size for _, size, _ in entries)
    for _, size, folder in sorted(entries):
      if total <= limit:
        break
      with contextlib.suppress(Timeout), directory_lock(folder).acquire(timeout=0):
        if not folder.with_suffix(".upload").exists():
          shutil.rmtree(folder, ignore_errors=True)
          folder.with_suffix(".manifest").unlink(missing_ok=True)
          total -= size
