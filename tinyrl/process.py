"""Private Unix IPC and owned process-group supervision (`PR_SET_PDEATHSIG`)."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import pickle
import signal
import socket
import subprocess
import sys
import tempfile
import time


def die_with_parent(sig: int = signal.SIGKILL) -> None:
  parent = os.getppid()
  expected = int(os.environ.get("TINYRL_PARENT_PID", parent))
  if expected == os.getpid():
    expected = parent
  if ctypes.CDLL(None).prctl(1, sig) != 0:
    raise OSError("could not arrange process cleanup on parent death")
  if parent != expected or os.getppid() != parent or (parent == 1 and os.environ.get("TINYRL_PARENT_PID") != "1"):
    os.kill(os.getpid(), sig)


def launch(cmd: list[str], env: dict[str, str], *, checkpointable: bool = False, **kwargs) -> subprocess.Popen:
  args = [sys.executable, "-m", __name__, *(["--checkpointable"] if checkpointable else []), *cmd]
  return subprocess.Popen(args, env={**env, "TINYRL_PARENT_PID": str(os.getpid())}, start_new_session=True, **kwargs)


def reap(proc: subprocess.Popen) -> None:
  with contextlib.suppress(ProcessLookupError):
    os.killpg(proc.pid, signal.SIGKILL)


def target_pid(proc: subprocess.Popen) -> int:
  while proc.poll() is None:
    with contextlib.suppress(FileNotFoundError), open(f"/proc/{proc.pid}/task/{proc.pid}/children") as f:
      if children := f.read().split():
        return int(children[0])
    time.sleep(0.01)
  raise RuntimeError(f"process exited with {proc.returncode}")


def supervise(cmd: list[str], checkpointable: bool = False) -> None:
  signal.signal(signal.SIGUSR1, lambda *_: os.killpg(0, signal.SIGKILL))
  die_with_parent(signal.SIGUSR1)
  os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
  if (child := os.fork()) == 0:
    if not checkpointable:
      die_with_parent()
    os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
    os.execvp(cmd[0], cmd)
  for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, lambda s, _: (signal.signal(s, signal.SIG_IGN), os.killpg(0, s)))
  sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))


def packet(value) -> bytes:
  data = pickle.dumps(value, protocol=5)
  return len(data).to_bytes(4, "big") + data


def serve(path: str, handler) -> None:
  with socket.socket(socket.AF_UNIX) as listener:
    listener.bind(path)
    listener.listen(1)
    conn, _ = listener.accept()
    with conn, conn.makefile("rwb") as stream:
      while head := stream.read(4):
        method, args = pickle.loads(stream.read(int.from_bytes(head, "big")))
        try:
          res = (True, handler(method, *args))
        except Exception as e:
          res = (False, f"{type(e).__name__}: {e}")
        stream.write(packet(res))
        stream.flush()


class Process:
  def __init__(self, cmd: list[str], env: dict[str, str]):
    self.folder = tempfile.TemporaryDirectory(prefix="tinyrl-")
    self.path = f"{self.folder.name}/model.sock"
    self.reader = self.writer = None
    self.broken = self.closed = False
    self.lock = asyncio.Lock()
    try:
      self.proc = launch([*cmd, self.path], env)
    except BaseException:
      self.folder.cleanup()
      raise

  async def call(self, method: str, *args):
    async with self.lock:
      if self.closed or self.broken:
        raise RuntimeError("model connection is closed")
      while self.writer is None:
        if self.proc.poll() is not None:
          raise RuntimeError(f"model process exited with {self.proc.returncode}")
        with contextlib.suppress(FileNotFoundError, ConnectionRefusedError):
          self.reader, self.writer = await asyncio.open_unix_connection(self.path)
          break
        await asyncio.sleep(0.01)
      try:
        self.writer.write(packet((method, args)))
        await self.writer.drain()
        size = int.from_bytes(await self.reader.readexactly(4), "big")
        ok, res = pickle.loads(await self.reader.readexactly(size))
      except BaseException:
        self.broken = True
        raise
      if not ok:
        raise RuntimeError(res)
      return res

  async def resume(self, gpus: tuple[int, ...]) -> None:
    await self.call("resume", gpus[0] if len(gpus) == 1 else None)

  async def park(self) -> None:
    await self.call("park")

  async def close(self) -> None:
    if self.closed:
      return
    if self.writer:
      self.writer.close()
    reap(self.proc)
    while self.proc.poll() is None:
      await asyncio.sleep(0.01)
    self.folder.cleanup()
    self.closed = True


if __name__ == "__main__":
  ckpt = sys.argv[1:2] == ["--checkpointable"]
  supervise(sys.argv[2:] if ckpt else sys.argv[1:], ckpt)
