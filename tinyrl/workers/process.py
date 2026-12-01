"""Local model commands and owned process groups. The private socket carries trusted request/reply objects, never model tensors."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection


def die_with_parent(sig: int = signal.SIGKILL) -> None:
  parent = os.getppid()
  expected = int(os.environ.get("TINYRL_PARENT_PID", parent))
  # The exec child sets this to itself for its own children, including torchrun's detached ranks.
  if expected == os.getpid():
    expected = parent
  if ctypes.CDLL(None).prctl(1, sig) != 0:  # PR_SET_PDEATHSIG
    raise OSError("could not arrange process cleanup on parent death")
  if parent != expected or os.getppid() != parent or (parent == 1 and os.environ.get("TINYRL_PARENT_PID") != "1"):
    os.kill(os.getpid(), sig)


def launch(cmd: list[str], env: dict[str, str], *, checkpointable: bool = False, **kwargs) -> subprocess.Popen:
  """Own the command's group until it exits. A checkpointable target omits the parent-death signal CRIU would save."""
  return subprocess.Popen(
    [sys.executable, "-m", __name__, *(["--checkpointable"] if checkpointable else []), *cmd],
    env={**env, "TINYRL_PARENT_PID": str(os.getpid())},
    start_new_session=True,
    **kwargs,
  )


def reap(proc: subprocess.Popen) -> None:
  with contextlib.suppress(ProcessLookupError):
    os.killpg(proc.pid, signal.SIGKILL)


def target_pid(proc: subprocess.Popen) -> int:
  """The actual command PID, for CRIU. Its supervisor is not part of the saved tree."""
  while proc.poll() is None:
    with contextlib.suppress(FileNotFoundError):
      with open(f"/proc/{proc.pid}/task/{proc.pid}/children") as f:
        if children := f.read().split():
          return int(children[0])
    time.sleep(0.01)
  raise RuntimeError(f"process exited with {proc.returncode}")


def supervise(cmd: list[str], checkpointable: bool = False) -> None:
  signal.signal(signal.SIGUSR1, lambda *_: os.killpg(0, signal.SIGKILL))
  die_with_parent(signal.SIGUSR1)
  os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
  # This fresh, single-threaded supervisor is the only place we fork before setting parent-death state and exec.
  child = os.fork()
  if child == 0:
    if not checkpointable:
      die_with_parent()
    os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
    os.execvp(cmd[0], cmd)

  def forward(sig, _):
    signal.signal(sig, signal.SIG_IGN)  # the group includes this supervisor
    os.killpg(0, sig)

  signal.signal(signal.SIGTERM, forward)
  signal.signal(signal.SIGINT, forward)
  _, status = os.waitpid(child, 0)
  sys.exit(os.waitstatus_to_exitcode(status))


class RemoteError(RuntimeError):
  """Raised by a remote handler. Successful RPCs carry the handler's return value directly."""


def serve(descriptor: str, handler) -> None:
  with Connection(int(descriptor)) as conn, contextlib.suppress(EOFError):
    while True:
      method, args = conn.recv()
      try:
        result = handler(method, *args)
      except Exception as exc:
        result = RemoteError(f"{type(exc).__name__}: {exc}")
      conn.send(result)


class Process:
  def __init__(self, cmd: list[str], env: dict[str, str]):
    self.conn, child = Pipe()
    self.closed = False
    self.lock = asyncio.Lock()
    with child:
      try:
        # stdin survives exec and torchrun's rank launch, unlike an arbitrary inherited descriptor.
        self.proc = launch([*cmd, "0"], env, stdin=child)
      except BaseException:
        self.conn.close()
        raise

  async def exchange(self, method, args):
    await asyncio.to_thread(self.conn.send, (method, args))
    # The model may run for minutes. Wait on its descriptor without occupying a node I/O thread.
    loop, ready, fd = asyncio.get_running_loop(), asyncio.Event(), self.conn.fileno()
    loop.add_reader(fd, ready.set)
    try:
      await ready.wait()
    finally:
      loop.remove_reader(fd)
    return await asyncio.to_thread(self.conn.recv)

  async def call(self, method: str, *args):
    async with self.lock:
      if self.conn.closed:
        raise RuntimeError("model connection is closed")
      try:
        result = await self.exchange(method, args)
      except BaseException:
        self.conn.close()  # this call may already have reached the model
        raise
      if isinstance(result, RemoteError):
        raise result
      return result

  async def resume(self, gpus: tuple[int, ...]) -> None:
    await self.call("resume", gpus[0] if len(gpus) == 1 else None)

  async def park(self) -> None:
    await self.call("park")

  async def close(self) -> None:
    if self.closed:
      return
    reap(self.proc)
    # Reaping the peer wakes a pending call. Keep its descriptor open until the event loop removes the reader.
    async with self.lock:
      self.conn.close()
    while self.proc.poll() is None:
      await asyncio.sleep(0.01)
    self.closed = True


if __name__ == "__main__":
  checkpointable = sys.argv[1:2] == ["--checkpointable"]
  supervise(sys.argv[2:] if checkpointable else sys.argv[1:], checkpointable)
