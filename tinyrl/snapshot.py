"""CRIU + cuda-checkpoint snapshots for asleep vLLM servers in isolated pid/net/mount namespaces."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import ctypes
import fcntl
import functools
import glob
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import uuid

from tinyrl.process import launch, reap, target_pid

RUN = "/run/tinyrl-vllm"
SITECUSTOMIZE = "import asyncio, uvloop\nuvloop.run, uvloop.new_event_loop, uvloop.install = asyncio.run, asyncio.new_event_loop, lambda: None\n"
ENV = {"VLLM_HOST_IP": "127.0.0.1", "GLOO_SOCKET_IFNAME": "lo"}
CRIU = ["--shell-job", "--file-locks", "--link-remap", "--tcp-established", "-W", "/tmp", "-v1"]
UNSHARE = ["unshare", "--kill-child", "--pid", "--net", "--mount", "--mount-proc", "--propagation", "private"]


def site() -> str:
  os.makedirs(f"{RUN}/site", exist_ok=True)
  with open(f"{RUN}/site/sitecustomize.py", "w") as f:
    f.write(SITECUSTOMIZE)
  return f"{RUN}/site"


def run(*args: str, log: str = "") -> None:
  if subprocess.run(args, stdout=subprocess.DEVNULL).returncode:
    tail = []
    if log and os.path.exists(log):
      with open(log, errors="replace") as f:
        tail = f.readlines()[-6:]
    raise RuntimeError(f"{args[0]} {args[1]} failed: {''.join(tail).strip()}")


@functools.cache
def gpus() -> tuple[str, ...]:
  cmd = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
  return tuple(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.split())


def gpu(visible: str) -> str:
  return visible if visible.startswith("GPU-") else gpus()[int(visible)]


def key(args: list[str], visible: str) -> str:
  cmd = ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader", "-i", visible]
  smi = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
  raw = json.dumps([args, importlib.metadata.version("vllm"), smi]).encode()
  return hashlib.sha256(raw).hexdigest()[:16]


def cuda_pids(pid: int) -> list[int]:
  tree, i = [pid], 0
  while i < len(tree):
    with open(f"/proc/{tree[i]}/task/{tree[i]}/children") as f:
      tree += [int(c) for c in f.read().split()]
    i += 1
  return [
    p
    for p in tree
    if any(os.readlink(fd).startswith("/dev/nvidia") for fd in glob.glob(f"/proc/{p}/fd/*") if os.path.islink(fd))
  ]


class GpuPair(ctypes.Structure):
  _fields_ = [("old", ctypes.c_ubyte * 16), ("new", ctypes.c_ubyte * 16)]


class LockArgs(ctypes.Structure):
  _fields_ = [("timeout_ms", ctypes.c_uint), ("pad", ctypes.c_ubyte * 60)]


class RestoreArgs(ctypes.Structure):
  _fields_ = [("pairs", ctypes.POINTER(GpuPair)), ("count", ctypes.c_uint), ("pad", ctypes.c_ubyte * 52)]


def check_cuda(lib: ctypes.CDLL, name: str, code: int) -> None:
  if code:
    detail = ctypes.c_char_p()
    lib.cuGetErrorString(code, ctypes.byref(detail))
    raise RuntimeError(f"{name} failed ({code}): {(detail.value or b'').decode()}")


def open_cuda() -> ctypes.CDLL:
  lib = ctypes.CDLL("libcuda.so.1")
  lib.cuInit.argtypes, lib.cuInit.restype = [ctypes.c_uint], ctypes.c_int
  lib.cuGetErrorString.argtypes, lib.cuGetErrorString.restype = (
    [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
    ctypes.c_int,
  )
  for name in ("Lock", "Checkpoint", "Restore", "Unlock"):
    fn = getattr(lib, f"cuCheckpointProcess{name}")
    fn.argtypes, fn.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_int
  check_cuda(lib, "cuInit", lib.cuInit(0))
  return lib


def uuid_bytes(gpu_uuid: str) -> tuple[int, ...]:
  return tuple(uuid.UUID(gpu_uuid.removeprefix("GPU-")).bytes)


def lock_and_checkpoint(pids: list[int]) -> None:
  lib, lock_args = open_cuda(), LockArgs(timeout_ms=10_000)
  for step, arg in (("Lock", ctypes.byref(lock_args)), ("Checkpoint", None)):
    for p in pids:
      check_cuda(lib, f"cuCheckpointProcess{step}", getattr(lib, f"cuCheckpointProcess{step}")(p, arg))


def save(pid: int, folder: str, name: str, visible: str) -> None:
  if pids := cuda_pids(pid):
    cmd = [sys.executable, "-m", __name__, "--lock-checkpoint", *map(str, pids)]
    if (res := subprocess.run(cmd, capture_output=True, text=True)).returncode:
      raise RuntimeError(f"cuda checkpoint failed: {(res.stderr or res.stdout).strip()}")
  tmp = f"{folder}.{pid}"
  try:
    os.makedirs(f"{tmp}/keep")
    log = f"/tmp/criu-dump-{pid}.log"
    with open(f"{os.path.dirname(folder)}/.lock", "w") as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      before = set(glob.glob("/dev/shm/link_remap.*"))
      run("criu", "dump", "-t", str(pid), "-D", tmp, *CRIU, "--log-file", log, log=log)
      for f in set(glob.glob("/dev/shm/link_remap.*")) - before:
        shutil.move(f, f"{tmp}/keep/")
      shutil.copy2(f"{name}.log", f"{tmp}/keep/")
      for f in glob.glob(f"{tmp}/pages-*.img"):
        run("fallocate", "--dig-holes", f)
      with open(f"{tmp}/meta.json", "w") as f:
        json.dump({"pids": pids, "gpu": gpu(visible), "sock": f"{os.path.basename(name)}.sock"}, f)
      if not os.path.isdir(folder):
        os.rename(tmp, folder)
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


async def restore(folder: str, visible: str, env: dict[str, str]) -> tuple[subprocess.Popen, str]:
  all_gpus = await asyncio.to_thread(gpus)
  target = visible if visible.startswith("GPU-") else all_gpus[int(visible)]
  cmd = [*UNSHARE, sys.executable, "-m", __name__, folder, target, *all_gpus]
  ns = launch(cmd, env=env, stdout=subprocess.PIPE, text=True)
  try:
    if (await asyncio.to_thread(ns.stdout.readline)).strip() != "restored":
      raise RuntimeError(f"could not restore the snapshot in {folder}")
    root = await asyncio.to_thread(target_pid, ns)
    with open(f"/proc/{root}/task/{root}/children") as f:
      init = int(f.read().split()[0])
    with open(f"{folder}/meta.json") as f:
      sock = json.load(f)["sock"]
    return ns, f"/proc/{init}/root{RUN}/{sock}"
  except BaseException:
    reap(ns)
    await asyncio.to_thread(ns.wait)
    raise
  finally:
    ns.stdout.close()


def restore_here(folder: str, target: str, all_gpus: tuple[str, ...]) -> None:
  run("ip", "link", "set", "lo", "up")
  for d in ("/tmp", "/dev/shm"):
    os.makedirs(f"/mnt/tinyrl{d}", exist_ok=True)
    run("mount", "--bind", d, f"/mnt/tinyrl{d}")
    run("mount", "-t", "tmpfs", "tmpfs", d)
    for e in os.scandir(f"/mnt/tinyrl{d}"):
      try:
        if e.is_dir(follow_symlinks=False):
          os.makedirs(f"{d}/{e.name}")
          run("mount", "--bind", e.path, f"{d}/{e.name}")
      except (FileNotFoundError, RuntimeError):
        if os.path.exists(e.path):
          raise
        with contextlib.suppress(OSError):
          os.rmdir(f"{d}/{e.name}")
  os.makedirs(RUN, exist_ok=True)
  run("mount", "-t", "tmpfs", "tmpfs", RUN)
  for f in glob.glob(f"{folder}/keep/*"):
    shutil.copy2(f, "/dev/shm" if os.path.basename(f).startswith("link_remap.") else RUN)
  with open(f"{folder}/meta.json") as f:
    meta = json.load(f)
  with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    cuda_fut, log = pool.submit(open_cuda), "/tmp/criu-restore.log"
    run("criu", "restore", "-D", folder, *CRIU, "--tcp-close", "-d", "--log-file", log, log=log)
    lib = cuda_fut.result()
  swap = {meta["gpu"]: target, target: meta["gpu"]}
  pairs = (GpuPair * len(all_gpus))(*(GpuPair(uuid_bytes(u), uuid_bytes(swap.get(u, u))) for u in all_gpus))
  args = RestoreArgs(pairs=ctypes.cast(pairs, ctypes.POINTER(GpuPair)), count=len(all_gpus))
  for p in meta["pids"]:
    check_cuda(lib, "cuCheckpointProcessRestore", lib.cuCheckpointProcessRestore(p, ctypes.byref(args)))
    check_cuda(lib, "cuCheckpointProcessUnlock", lib.cuCheckpointProcessUnlock(p, None))
  print("restored", flush=True)
  while True:
    try:
      os.wait()
    except ChildProcessError:
      time.sleep(1)


if __name__ == "__main__":
  if sys.argv[1:2] == ["--lock-checkpoint"]:
    lock_and_checkpoint([int(p) for p in sys.argv[2:]])
  else:
    restore_here(sys.argv[1], sys.argv[2], tuple(sys.argv[3:]))
