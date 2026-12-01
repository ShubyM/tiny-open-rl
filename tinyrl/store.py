"""Immutable safetensors/blob Store (local cache, peer HTTP, async bucket uploads, sweep) and base-model fetcher."""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import hashlib
import http.server
import json
import mmap
import os
import shutil
import socket
import sys
import threading
import time
import urllib.request
import uuid
import weakref
from pathlib import Path

import fsspec

from tinyrl.types import atomic_dir, getenv, span

CKPT, CKPT_CACHE = getenv("CKPT", "/tmp/tinyrl"), getenv("CKPT_CACHE", "/tmp/tinyrl-cache")
SHARD_BYTES, MAX_SHARDS, STREAM_CHUNK = getenv("SHARD_BYTES", 256 * 2**20), 16, 256 * 2**20
CACHE_BYTES = getenv("CKPT_CACHE_BYTES", 0)
MODEL_CACHE, MODEL_MIRROR = getenv("MODEL_CACHE", "/tmp/tinyrl-models"), getenv("MODEL_MIRROR", "")


def object_id(name: str) -> bool:
  return len(name) == 32 and all(c in "0123456789abcdef" for c in name)


def nbytes(t) -> int:
  return t.numel() * t.element_size()


def parallel(fn, *xs):
  if len(xs[0]) <= 1:
    return [fn(*x) for x in zip(*xs)]
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(xs[0])) as pool:
    return list(pool.map(fn, *xs))


def pinned_bytes(size: int):
  import torch

  cudart = None
  if size > 0 and sys.platform == "linux" and torch.cuda.is_available():
    with contextlib.suppress(AssertionError, RuntimeError):
      cudart = torch.cuda.cudart()
  if cudart is None:
    return torch.empty(size, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
  alloc = (size + 4095) & ~4095
  m = mmap.mmap(-1, alloc, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
  buf = torch.frombuffer(m, dtype=torch.uint8, count=size)
  ptr = buf.data_ptr()
  step = (alloc // min(32, max(1, os.cpu_count() or 1), max(1, alloc >> 22)) + 4095) & ~4095
  parallel(lambda a: ctypes.memset(ptr + a, 0, min(step, alloc - a)), list(range(0, alloc, step)))
  if cudart.cudaHostRegister(ptr, alloc, 0) != 0:
    m.close()
    return torch.empty(size, dtype=torch.uint8, pin_memory=True)
  weakref.finalize(buf.untyped_storage(), lambda mm, p: (cudart.cudaHostUnregister(p), mm.close()), m, ptr)
  return buf


def read_header(f) -> dict:
  raw = json.loads(f.read(int.from_bytes(f.read(8), "little")))
  return json.loads(raw.get("__metadata__", {}).get("meta", "{}"))


def header(path: str | Path) -> dict:
  with open(path, "rb") as f:
    return read_header(f)


def fetch(url: str, path: str) -> None:
  with urllib.request.urlopen(url, timeout=10) as r, open(path, "wb") as f:
    shutil.copyfileobj(r, f, 16 * 2**20)
    if r.length:
      raise OSError(f"{url} ended {r.length} bytes short")


class CacheFiles(http.server.SimpleHTTPRequestHandler):
  def list_directory(self, path: str) -> None:
    self.send_response(200)
    self.end_headers()
    self.wfile.write(json.dumps(sorted(os.listdir(path))).encode())


class Store:
  def __init__(self, root: str | None = None, cache: str | None = None):
    self.root = (CKPT if root is None else root).rstrip("/")
    self.remote = "://" in self.root
    self.fs, base = fsspec.core.url_to_fs(self.root, auto_mkdir=True, use_listings_cache=False)
    self.base = base if self.remote else os.path.realpath(base)
    self.cache_root = CKPT_CACHE if cache is None else cache
    ns = hashlib.sha256(self.root.encode()).hexdigest()[:16]
    self.cache = os.path.join(self.cache_root, ns) if self.remote else self.cache_root
    self.unreferenced, self.buffers = {}, {}
    self.lock, self.uploading, self.stopping = threading.RLock(), threading.Lock(), threading.Event()
    self.uploader = self.server = None
    self.peer = os.environ.get("CKPT_PEER", "")

  def env(self) -> dict[str, str]:
    return {"CKPT": self.root, "CKPT_CACHE": self.cache_root, "CKPT_PEER": self.peer}

  def start(self) -> None:
    for folder in (self.cache, *(() if self.remote else (self.base,))):
      os.makedirs(folder, exist_ok=True)
    if self.remote:
      self.server = http.server.ThreadingHTTPServer(("", 0), lambda *a: CacheFiles(*a, directory=self.cache))
      threading.Thread(target=self.server.serve_forever, daemon=True).start()
      self.peer = f"{socket.gethostbyname(socket.gethostname())}:{self.server.server_port}"

      def keep_uploading():
        while not self.stopping.wait(0.25):
          with contextlib.suppress(Exception):
            self.upload_pending_saves()

      self.uploader = threading.Thread(target=keep_uploading, daemon=True)
      self.uploader.start()

  def close(self) -> None:
    self.stopping.set()
    if self.uploader:
      self.uploader.join()
      self.upload_pending_saves()
    if self.server:
      self.server.shutdown()
      self.server.server_close()

  def write_safetensors(self, i: int, path: str, tensors: dict, meta: dict) -> None:
    import torch

    def dtype_str(d) -> str:
      k = "BF" if d == torch.bfloat16 else "F" if d.is_floating_point else "U" if d == torch.uint8 else "I"
      return "BOOL" if d == torch.bool else f"{k}{d.itemsize * 8}"

    head, at = {"__metadata__": meta}, 0
    for k, v in tensors.items():
      head[k] = {"dtype": dtype_str(v.dtype), "shape": list(v.shape), "data_offsets": [at, at + nbytes(v)]}
      at += nbytes(v)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    gpu = next((v.device for v in tensors.values() if v.is_cuda), None)
    if gpu is not None and i not in self.buffers:
      self.buffers[i] = [pinned_bytes(STREAM_CHUNK) for _ in range(2)]
    bufs, pending, j = self.buffers.get(i), [], 0
    with open(path, "wb") as f, torch.cuda.device(-1 if gpu is None else gpu):
      f.write(len(h).to_bytes(8, "little") + h)
      stream = torch.cuda.Stream() if gpu is not None else None

      def flush(keep: int) -> None:
        while len(pending) > keep:
          ev, n, buf = pending.pop(0)
          ev.synchronize()
          f.write(buf[:n].numpy())

      for v in tensors.values():
        src = v.detach().contiguous().reshape(-1).view(torch.uint8)
        if not v.is_cuda:
          flush(0)
          f.write(src.numpy())
          continue
        stream.wait_stream(torch.cuda.current_stream())
        src.record_stream(stream)
        for start in range(0, len(src), STREAM_CHUNK):
          end = min(start + STREAM_CHUNK, len(src))
          flush(1)
          buf, j = bufs[j % 2], j + 1
          with torch.cuda.stream(stream):
            buf[: end - start].copy_(src[start:end], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(stream)
            pending.append((ev, end - start, buf))
      flush(0)

  def write_checkpoint_files(self, folder: str, tensors: dict, info: dict) -> None:
    lora, cfg, total = info.get("lora"), info.get("config"), sum(map(nbytes, tensors.values()))
    n = max(1, min(MAX_SHARDS, len(tensors))) if not lora and total >= SHARD_BYTES else 1
    stem = ("adapter_model" if lora else "model") if cfg else "state"
    shards, sizes = [{} for _ in range(n)], [0] * n
    for k, v in sorted(tensors.items(), key=lambda kv: nbytes(kv[1]), reverse=True):
      idx = sizes.index(min(sizes))
      shards[idx][k], sizes[idx] = v, sizes[idx] + nbytes(v)
    shards = [s for s in shards if s] or [{}]
    n = len(shards)
    weights = [f"{stem}.safetensors"] if n == 1 else [f"{stem}-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    files = {("adapter_config.json" if lora else "config.json"): cfg} if cfg else {}
    if cfg and n > 1:
      wmap = {k: w for w, s in zip(weights, shards) for k in s}
      files["model.safetensors.index.json"] = {"metadata": {"total_size": total}, "weight_map": wmap}
    for name, obj in files.items():
      Path(folder, name).write_text(json.dumps(obj))
    meta = {"meta": json.dumps(info)}
    parallel(lambda i, name, s: self.write_safetensors(i, f"{folder}/{name}", s, meta), range(n), weights, shards)

  def publish(self, version: str | None, write) -> str:
    version = version or uuid.uuid4().hex
    if not object_id(version):
      raise ValueError(f"invalid checkpoint version {version!r}")
    parent = Path(self.cache if self.remote else f"{self.base}/objects")
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f"{version}.writing"
    folder.mkdir()
    try:
      write(folder)
      if self.remote:
        (parent / f"{version}.upload").touch()
      folder.rename(parent / version)
    finally:
      shutil.rmtree(folder, ignore_errors=True)
    return f"{version}@{self.peer}" if self.remote and self.peer else version

  @span("store.put")
  def put(self, tensors: dict, meta: dict | None = None, *, version: str | None = None) -> str:
    with self.lock:
      return self.publish(version, lambda d: self.write_checkpoint_files(str(d), tensors, meta or {}))

  def put_blob(self, data: bytes, *, version: str | None = None, durable: bool = False) -> str:
    ref = self.publish(version, lambda d: (d / "blob.bin").write_bytes(data))
    if durable and self.remote:
      self.upload_version(ref.partition("@")[0])
    return ref

  def get_blob(self, reference: str) -> bytes:
    return Path(self.local_folder(reference)[0], "blob.bin").read_bytes()

  def upload_version(self, version: str) -> None:
    if not self.remote:
      return
    with self.uploading:
      job, folder = Path(self.cache, f"{version}.upload"), Path(self.cache, version)
      if not job.exists() or not folder.is_dir():
        return
      dest, names = f"{self.base}/objects/{version}", sorted(os.listdir(folder))
      parallel(self.fs.put_file, [str(folder / n) for n in names], [f"{dest}/{n}" for n in names])
      self.fs.pipe_file(f"{dest}/manifest.json", json.dumps(names).encode())
      job.unlink(missing_ok=True)

  def upload_pending_saves(self) -> None:
    for job in list(Path(self.cache).glob("*.upload")) if self.remote else ():
      try:
        self.upload_version(job.stem)
      except Exception as exc:
        print(f"upload failed for {job.stem}, trying again: {exc!r}", file=sys.stderr, flush=True)

  def local_folder(self, reference: str) -> tuple[str, str]:
    version, _, peer = (reference or "").partition("@")
    if not object_id(version):
      raise ValueError(f"no checkpoint for version {version!r}")
    dest = f"{self.base}/objects/{version}"
    if not self.remote:
      if not os.path.isdir(dest):
        raise ValueError(f"no checkpoint for version {version}")
      return dest, version
    folder = f"{self.cache}/{version}"
    if os.path.isdir(folder):
      os.utime(folder)
      return folder, version
    if peer and (copied := self.copy_from(peer, version)):
      return copied, version
    if not self.fs.exists(f"{dest}/manifest.json"):
      raise ValueError(f"version {version} has not landed" + (f", and {peer} failed to copy" if peer else ""))
    names = json.loads(self.fs.cat_file(f"{dest}/manifest.json"))
    return atomic_dir(
      folder, lambda tmp: parallel(lambda n: self.fs.get_file(f"{dest}/{n}", f"{tmp}/{n}"), names)
    ), version

  def copy_from(self, peer: str, version: str) -> str | None:
    url = f"http://{peer}/{version}"
    try:
      with urllib.request.urlopen(f"{url}/", timeout=10) as res:
        names = json.load(res)
      return atomic_dir(
        f"{self.cache}/{version}", lambda tmp: parallel(lambda n: fetch(f"{url}/{n}", f"{tmp}/{n}"), names)
      )
    except Exception:
      return None

  def weight_files(self, version: str) -> list[Path]:
    return sorted(Path(self.local_folder(version)[0]).glob("*.safetensors"))

  def read_meta(self, reference: str) -> dict:
    version = reference.partition("@")[0]
    prefix = f"{self.base}/objects/{version}"
    if self.remote and object_id(version) and self.fs.exists(f"{prefix}/manifest.json"):
      names = json.loads(self.fs.cat_file(f"{prefix}/manifest.json"))
      first = sorted(n for n in names if n.endswith(".safetensors"))[0]
      with self.fs.open(f"{prefix}/{first}", "rb", block_size=8192) as f:
        return read_header(f)
    return header(self.weight_files(reference)[0])

  @span("store.get")
  def get(self, version: str) -> tuple[dict, dict]:
    from safetensors.torch import load_file

    paths = self.weight_files(version)
    return {k: v for shard in parallel(load_file, paths) for k, v in shard.items()}, header(paths[0])

  def versions(self) -> set[str]:
    found = {os.path.basename(p).removesuffix(".writing") for p in self.fs.glob(f"{self.base}/objects/*")}
    if self.remote and os.path.isdir(self.cache):
      found.update(e.name.split(".", 1)[0] for e in os.scandir(self.cache))
    return {name for name in found if object_id(name)}

  def sweep(self, unused: set[str], grace: float) -> None:
    now = time.monotonic()
    self.unreferenced = {v: self.unreferenced.get(v, now) for v in unused}
    with self.uploading:
      for ver in [v for v, since in self.unreferenced.items() if now - since >= grace]:
        path = f"{self.base}/objects/{ver}"
        with contextlib.suppress(FileNotFoundError):
          self.fs.rm(path, recursive=True)
        if self.remote:
          Path(self.cache, f"{ver}.upload").unlink(missing_ok=True)
          for suf in ("", ".writing"):
            shutil.rmtree(Path(self.cache, ver + suf), ignore_errors=True)
        else:
          shutil.rmtree(path + ".writing", ignore_errors=True)
    self.trim_cache()

  def trim_cache(self) -> None:
    if not os.path.isdir(self.cache):
      return
    limit = CACHE_BYTES or shutil.disk_usage(self.cache).total // 2
    found = [
      e for e in os.scandir(self.cache) if e.is_dir() and object_id(e.name) and not os.path.exists(f"{e.path}.upload")
    ]
    size = {e.path: sum(f.stat().st_size for f in os.scandir(e.path)) for e in found}
    total = sum(size.values())
    for e in sorted(found, key=lambda e: e.stat().st_mtime):
      if total <= limit:
        break
      shutil.rmtree(e.path, ignore_errors=True)
      total -= size[e.path]


# --- Base-model resolution & mirroring ---


def exists(url: str) -> bool:
  fs, path = fsspec.core.url_to_fs(url)
  return fs.exists(path)


def local(ref: str) -> str:
  """Return a hub id or local folder for `ref`, fetching fsspec URLs into `MODEL_CACHE`."""
  ref = ref.removeprefix("hf://")
  if ref.startswith("file://"):
    return ref.removeprefix("file://")
  if "://" not in ref:
    mirrored = f"{MODEL_MIRROR.rstrip('/')}/{ref}"
    if not MODEL_MIRROR or os.path.isabs(ref) or not exists(f"{mirrored}/config.json"):
      return ref
    ref = mirrored

  def fill(tmp: str) -> None:
    fs, path = fsspec.core.url_to_fs(ref)
    fs.get(f"{path.rstrip('/')}/", f"{tmp}/", recursive=True)
    if not os.path.exists(f"{tmp}/config.json"):
      raise ValueError(f"no model at {ref}: it has no config.json")

  return atomic_dir(f"{MODEL_CACHE}/{hashlib.sha256(ref.encode()).hexdigest()[:16]}", fill)


def mirror(model_id: str) -> str:
  from huggingface_hub import snapshot_download

  if not MODEL_MIRROR:
    raise ValueError("set MODEL_MIRROR to the folder or bucket to copy models into")
  fs, path = fsspec.core.url_to_fs(f"{MODEL_MIRROR.rstrip('/')}/{model_id}")
  src = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
  fs.put(f"{src}/", f"{path}/", recursive=True)
  return f"{MODEL_MIRROR.rstrip('/')}/{model_id}"


if __name__ == "__main__":
  if sys.argv[1:2] != ["mirror"] or len(sys.argv) != 3:
    raise SystemExit("usage: python -m tinyrl.store mirror <hub model id>")
  print(mirror(sys.argv[2]))
