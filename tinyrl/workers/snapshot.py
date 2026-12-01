"""Snapshots of an asleep vLLM server, so a sampler starts in seconds instead of booting vLLM. The first start of a configuration boots vLLM, puts it to sleep at level 2 (weights and KV cache dropped), and saves its processes with CRIU’s CUDA plugin. Later starts restore that image onto their own GPU, in their own pid, network and mount namespaces, and reload the weights."""

from __future__ import annotations

import asyncio
import contextlib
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
import tempfile
from pathlib import Path

RUN = "/run/tinyrl-vllm"  # each server's socket and log, private to every restored copy
# CRIU can't save an io_uring, and uvloop's bundled libuv opens one for every loop: run vLLM's server on asyncio instead
SITECUSTOMIZE = "import asyncio, uvloop\nuvloop.run, uvloop.new_event_loop, uvloop.install = asyncio.run, asyncio.new_event_loop, lambda: None\n"
ENV = {"VLLM_HOST_IP": "127.0.0.1", "GLOO_SOCKET_IFNAME": "lo"}  # a restored copy has only loopback
# --shell-job: permit a server's process group to be restored into its namespaces
CRIU = ["--shell-job", "--file-locks", "--link-remap", "--tcp-established", "-W", "/tmp", "-v1"]
# a restored copy's own pids, network and mounts, all ended by a kill of unshare
UNSHARE = ["unshare", "--kill-child", "--pid", "--net", "--mount", "--mount-proc", "--propagation", "private"]


def site() -> str:
  """A folder to put first on a vLLM server's PYTHONPATH."""
  os.makedirs(f"{RUN}/site", exist_ok=True)
  with open(f"{RUN}/site/sitecustomize.py", "w") as f:
    f.write(SITECUSTOMIZE)
  return f"{RUN}/site"


def run(*args: str, log: str = "", env=None) -> None:
  """Run a command; a failure carries the end of its log, which is where CRIU writes its errors."""
  if subprocess.run(args, env=env, stdout=subprocess.DEVNULL).returncode:
    tail = open(log, errors="replace").readlines()[-6:] if os.path.exists(log) else []
    raise RuntimeError(f"{args[0]} {args[1]} failed: {''.join(tail).strip()}")


@functools.cache
def runtime():
  """The CRIU binary and the CUDA plugin must come from the same installation."""
  plugin_dir = os.environ.get("CRIU_CUDA_PLUGIN_DIR", "/usr/local/lib/criu")
  version = subprocess.check_output(["criu", "--version"], text=True).splitlines()[0].split()[-1]
  if not os.path.isfile(os.path.join(plugin_dir, "cuda_plugin.so")):
    raise RuntimeError(f"missing CUDA plugin for CRIU {version} in {plugin_dir}")
  return version, plugin_dir


def criu(action, folder, *options, env=None):
  _, plugin_dir = runtime()
  log = f"/tmp/criu-{action}-{os.getpid()}.log"
  run("criu", action, "-D", folder, "-L", plugin_dir, *CRIU, "--log-file", log, *options, env=env, log=log)


def gpu_info(visible, fields):
  args = ["nvidia-smi", "-i", visible, f"--query-gpu={fields}", "--format=csv,noheader"]
  return subprocess.check_output(args, text=True).strip()


def key(args: list[str], visible: str) -> str:
  version, _ = runtime()
  if not os.path.isdir("/proc/driver/nvidia/gpus"):
    raise RuntimeError("CRIU's CUDA plugin requires a native Linux NVIDIA driver")
  model = gpu_info(visible, "driver_version,name")
  identity = ["cuda-plugin-v1", version, args, importlib.metadata.version("vllm"), model]
  return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def legacy_criu(action, folder, *flags, env, mapping="", expected=()):
  """CRIU 4.2 can return success after CUDA restore failed. Check the helper's per-process results."""
  helper = shutil.which("cuda-checkpoint", path=env.get("PATH"))
  if not helper:
    raise RuntimeError("the CUDA plugin requires cuda-checkpoint")
  with tempfile.TemporaryDirectory() as directory:
    wrapper = os.path.join(directory, "cuda-checkpoint")
    calls = os.path.join(directory, "actions")
    with open(wrapper, "w") as f:
      f.write("""#!/bin/sh
if [ "$1" != "--action" ]; then exec "$CUDA_RESTORE_HELPER" "$@"; fi
if [ "$2" = "restore" ] && [ -n "$CUDA_RESTORE_MAP" ]; then set -- "$@" --device-map "$CUDA_RESTORE_MAP"; fi
"$CUDA_RESTORE_HELPER" "$@"
rc=$?
echo "$2 $4 $rc" >> "$CUDA_ACTION_LOG"
exit "$rc"
""")
    os.chmod(wrapper, 0o700)
    process_env = dict(
      env,
      PATH=directory + os.pathsep + env.get("PATH", os.defpath),
      CUDA_RESTORE_HELPER=helper,
      CUDA_RESTORE_MAP=mapping,
      CUDA_ACTION_LOG=calls,
    )
    criu(action, folder, *flags, env=process_env)
    first, last = ("lock", "checkpoint") if action == "dump" else ("restore", "unlock")
    completed = {first: set(), last: set()}
    with open(calls) as f:
      for line in f:
        operation, pid, status = line.split()
        if status != "0":
          raise RuntimeError(f"CUDA {operation} failed for process {pid}")
        if operation in completed:
          completed[operation].add(pid)
    pids = completed[last]
    if not pids or pids != completed[first] or (expected and pids != set(expected)):
      raise RuntimeError(f"incomplete CUDA {action} for {folder}")
    return sorted(pids)


def restore_criu(folder, legacy):
  args = ["restore", folder, "--tcp-close", "-d", "--pidfile", f"{RUN}/root.pid"]
  if legacy is None:
    # The dump and restore each see exactly the GPU assigned to the vLLM process.
    return criu(*args, "--plugin-option=cuda_plugin.device-map=auto")
  source, pids = legacy
  target = gpu_info(os.environ["CUDA_VISIBLE_DEVICES"], "uuid")
  legacy_criu(*args, env=os.environ, mapping=f"{source}={target}" if source != target else "", expected=pids)


def save(pid: int, folder: str, name: str, env: dict[str, str]) -> None:
  """Publish an image of the asleep server and its socket and log. Concurrent captures share the first complete image."""
  version, _ = runtime()
  native = tuple(map(int, version.split(".")[:2])) >= (4, 3)
  parent = os.path.dirname(folder)
  os.makedirs(parent, exist_ok=True)
  with open(f"{parent}/.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if os.path.isdir(folder):
      return
    # The lock owns this scratch directory. A killed capture leaves only this unpublished image to discard.
    tmp = f"{folder}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
      os.makedirs(f"{tmp}/keep")
      before = set(glob.glob("/dev/shm/link_remap.*"))
      try:
        legacy = None
        if native:
          criu("dump", tmp, "-t", str(pid), env=env)
          if not os.path.isfile(f"{tmp}/cuda-gpu-inventory.img"):
            raise RuntimeError("CRIU did not capture a remappable CUDA image")
        else:
          pids = legacy_criu("dump", tmp, "-t", str(pid), env=env)
          legacy = gpu_info(env["CUDA_VISIBLE_DEVICES"], "uuid"), pids
      finally:
        # The private copy needs the unlinked semaphores. Collect links even if a dump fails partway.
        for f in set(glob.glob("/dev/shm/link_remap.*")) - before:
          shutil.move(f, f"{tmp}/keep/")
      shutil.copy2(f"{name}.log", f"{tmp}/keep/")
      for f in glob.glob(f"{tmp}/pages-*.img"):
        run("fallocate", "--dig-holes", f)  # about a third of the image is zero pages
      with open(f"{tmp}/meta.json", "w") as f:
        json.dump({"legacy": legacy, "sock": f"{os.path.basename(name)}.sock"}, f)
      os.rename(tmp, folder)
    finally:
      shutil.rmtree(tmp, ignore_errors=True)


def namespace(mode, *args):
  return [*UNSHARE, sys.executable, "-m", __package__ + ".snapshot", mode, *args]


async def capture(folder, command):
  """The pristine source lives in a disposable PID namespace, with its own sockets and shared memory."""
  from tinyrl.workers.vllm import VLLM

  private_mounts()
  name = f"{RUN}/seed"
  env = os.environ | ENV | {"PYTHONPATH": os.pathsep.join(filter(None, (site(), os.environ.get("PYTHONPATH"))))}
  with open(f"{name}.log", "ab") as log:
    # CRIU must see the session leader in this PID namespace. The namespace still owns detached children.
    source = subprocess.Popen(
      [*command, "--uds", f"{name}.sock"],
      env=env,
      stdin=subprocess.DEVNULL,
      stdout=log,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )
  engine = VLLM(f"unix://{name}.sock", "", False, source)
  try:
    await engine.wait_healthy()
    await engine.post("/sleep", params={"level": 2})
  finally:
    await engine.http.close()  # remove every live connection from the image
  save(source.pid, folder, name, env)


def bootstrap(cache, command):
  visible = os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
  folder = os.path.join(cache, key(command, visible))
  if not os.path.isdir(folder):
    os.makedirs(cache, exist_ok=True)  # a new cache under /tmp must exist before the private mount is made
    subprocess.run(namespace("capture", folder, *command), check=True)
  restore_here(folder, "ready.sock")


def private_mounts():
  run("ip", "link", "set", "lo", "up")
  # private /tmp and /dev/shm, so copies don't collide on the files the snapshot recreates there, with the node's folders bound back in: the snapshot, checkpoints and models live there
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


def restore_here(folder, alias):
  private_mounts()
  for f in glob.glob(f"{folder}/keep/*"):
    shutil.copy2(f, "/dev/shm" if os.path.basename(f).startswith("link_remap.") else RUN)
  with open(f"{folder}/meta.json") as f:
    meta = json.load(f)
  # Keep CRIU and its helpers out of the TIDs it must recreate, including images captured in a small PID namespace.
  tids = [int(p.stem.removeprefix("core-")) for p in Path(folder).glob("core-*.img")]
  last_pid = Path("/proc/sys/kernel/ns_last_pid")
  if tids and os.access(last_pid, os.W_OK):
    limits = sorted([1, *tids, int(Path("/proc/sys/kernel/pid_max").read_text())])
    start, _ = max(zip(limits, limits[1:]), key=lambda gap: gap[1] - gap[0])
    last_pid.write_text(str(start))
  restore_criu(folder, meta["legacy"])
  # Publish the endpoint only after every CUDA restore succeeded. The normal vLLM health check waits for it.
  os.symlink(meta["sock"], f"{RUN}/{alias}")
  with open(f"{RUN}/root.pid") as f:
    root = int(f.read())
  while True:
    pid, status = os.wait()
    if pid == root:
      raise SystemExit(os.waitstatus_to_exitcode(status))


if __name__ == "__main__":
  if sys.argv[1] == "capture":
    asyncio.run(capture(sys.argv[2], sys.argv[3:]))
  else:
    bootstrap(sys.argv[2], sys.argv[3:])
