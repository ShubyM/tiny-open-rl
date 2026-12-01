"""Local model commands and owned process groups. The private socket carries trusted request/reply objects, never model tensors."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
from multiprocessing import Pipe
from multiprocessing.connection import Connection


def die_with_parent(sig: int = signal.SIGKILL) -> None:
  parent = os.getppid()
  # PID 1 is a legitimate launcher only if it identified itself before spawning us.
  allowed = ("1",) if parent == 1 else (None, str(parent), str(os.getpid()))
  if ctypes.CDLL(None).prctl(1, sig) != 0:  # PR_SET_PDEATHSIG
    raise OSError("could not arrange process cleanup on parent death")
  # The exec child sets the expected PID to itself for its own children, including torchrun's detached ranks.
  if os.environ.get("TINYRL_PARENT_PID") not in allowed or os.getppid() != parent:
    os.kill(os.getpid(), signal.SIGKILL)


def launch(cmd: list[str], env: dict[str, str], *, pid_namespace=False, **kwargs) -> subprocess.Popen:
  """Kill the owned group on node death; its command also dies if the group supervisor exits."""
  # A PID namespace already kills every descendant when its init exits, even across detached process groups.
  return subprocess.Popen(
    [sys.executable, "-I", "-S", __file__, "exec" if pid_namespace else "supervise", *cmd],
    env={**env, "TINYRL_PARENT_PID": str(os.getpid())},
    start_new_session=True,
    **kwargs,
  )


def reap(proc: subprocess.Popen) -> None:
  with contextlib.suppress(ProcessLookupError):
    os.killpg(proc.pid, signal.SIGKILL)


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
        reap(self.proc)  # a failed transport can no longer detach or control its live CUDA process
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
  if sys.argv[1] == "supervise":
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(0, signal.SIGKILL))
    die_with_parent(signal.SIGTERM)
    os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
    # Fork only in this fresh single-threaded interpreter. The child arms its own guard before exec.
    if child := os.fork():
      code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
      sys.exit(code if code >= 0 else 128 - code)
  die_with_parent()
  os.environ["TINYRL_PARENT_PID"] = str(os.getpid())
  os.execvp(sys.argv[2], sys.argv[2:])
