"""Node daemon: reports observed capacity, stages checkpoints off-GPU, and executes fleet grants."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, replace

import msgspec

from tinyrl import types
from tinyrl.helpers import DEBUG, LEASE_MS, SWEEP_S, getenv, span
from tinyrl.storage.store import Store
from tinyrl.types import Charge, Cmd, Completion, NodePlan, NodeStatus, Release, Reply, Role, WorkerSpec
from tinyrl.workers.accounting import GpuTimer
from tinyrl.workers.process import Process
from tinyrl.workers.sampler import Sampler

GPUS, DRAIN_S, TICK, SWEEP_GRACE_S = getenv("GPUS", 1), getenv("DRAIN_S", 20.0), getenv("TICK", 0.25), 600


def gpu_memory_mib() -> int:
  if override := getenv("GPU_MEMORY_MIB", 0):
    return int(override)
  with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
    cmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"]
    return int(subprocess.check_output(cmd, timeout=2, stderr=subprocess.DEVNULL))
  return 0


async def cancel(*tasks) -> None:
  waiting = [task for task in tasks if task and task is not asyncio.current_task()]
  for task in waiting:
    if not task.cancelling():
      task.cancel()
  await asyncio.gather(*waiting, return_exceptions=True)


@dataclass
class SharedCall:
  task: asyncio.Task
  charge: Charge | None
  users: int = 0


class Worker:
  """The process and state this node can observe directly."""

  def __init__(self, wid: str, spec: WorkerSpec, model=None, resident=(), bound=()):
    self.id, self.spec, self.model = wid, spec, model
    # A block stays reserved from admission through resume, execution and physical release.
    self.block, self.bound = tuple(resident), tuple(bound)
    self.resumed_at = time.monotonic() if resident else None
    self.idle_since = self.switch_s = self.gpu_ms = 0.0
    self.loaded: dict[str, types.Residency] = {}
    self.offering: str | None = None
    self.tasks: dict[tuple[str, int], asyncio.Task] = {}  # retained through acknowledgement
    self.maintenance: asyncio.Task | None = None
    self.gpu_timer, self.shared_calls, self.broken = GpuTimer(spec.gpus), {}, False

  @property
  def resident(self):
    return self.block if self.resumed_at is not None else ()

  def exited(self) -> bool:
    return bool((p := getattr(self.model, "proc", None)) and p.poll() is not None)

  @property
  def unavailable(self):
    return self.broken or self.exited() or self.maintenance is not None

  def observe(self, now: float, reported=()) -> types.LocalWorker:
    holding = {rid: attempt for rid, attempt in self.tasks if rid not in reported}
    return types.LocalWorker(
      current=self.block,
      bound=self.bound,
      holding=holding if self.spec.role == Role.SAMPLER else tuple(holding),
      busy=self.unavailable or self.offering is not None,
      resident_s=now - self.resumed_at if self.resumed_at is not None else None,
      switch_s=self.switch_s,
      idle_s=now - self.idle_since if self.idle_since else None,
      gpu_ms=self.gpu_ms,
      loaded=self.loaded.copy(),
      pid=p.pid if (p := getattr(self.model, "proc", None)) and p.poll() is None else None,
      spec=self.spec,
      offering=None if self.maintenance else self.offering,
    )

  async def place(self, gpus, open_model=None):
    """Reserve before starting, and release the reservation only once parking succeeds."""
    if self.broken or self.exited():
      raise RuntimeError("worker unavailable")
    if not gpus:
      t0 = time.monotonic()
      await self.model.park()
      self.block, self.resumed_at, self.switch_s = (), None, time.monotonic() - t0
    elif self.resident != gpus:
      if self.block and self.block != gpus:
        raise ValueError("unavailable GPU block")
      self.block = gpus

      async def resume():
        if self.model is None:
          self.model = open_model(self.id, self.spec, gpus)
        t0 = time.monotonic()
        await self.model.resume(() if self.spec.role == Role.TRAINER and not self.spec.movable else gpus)
        self.resumed_at = time.monotonic()
        if self.switch_s:
          self.switch_s += self.resumed_at - t0

      await self.share(gpus, resume)

  async def close(self) -> None:
    await cancel(self.maintenance, *self.tasks.values())
    while self.model is not None:
      try:
        await self.model.close()
        self.block, self.resumed_at = (), None
        return
      except Exception as exc:
        print(f"{self.id} could not close, retrying: {exc!r}", file=sys.stderr, flush=True)
        await asyncio.sleep(min(0.05, TICK))

  async def share(self, key, start, charge: Charge | None = None) -> None:
    # A replacement waits for the canceled device operation to finish releasing its resources.
    while (call := self.shared_calls.get(key)) and not call.users:
      await asyncio.shield(asyncio.gather(call.task, return_exceptions=True))
      if self.shared_calls.get(key) is call:
        del self.shared_calls[key]
    if call is None:
      cost = Charge() if charge else None
      work = start()
      task = asyncio.create_task(self.gpu_timer.run(work, cost) if cost else work)
      self.shared_calls[key] = call = SharedCall(task, cost)
    call.users += 1
    try:
      await asyncio.shield(call.task)
    except asyncio.CancelledError:
      call.users -= 1
      if not call.users:
        call.task.cancel()
        await asyncio.gather(call.task, return_exceptions=True)
      raise
    except Exception as exc:
      if not isinstance(exc, ValueError):
        self.broken = True
      raise
    finally:
      if call.task.done() and self.shared_calls.get(key) is call:
        del self.shared_calls[key]
      if charge and call.task.done() and call.users:
        charge.started_ms = call.charge.started_ms
        charge.busy_ms += call.charge.busy_ms
        charge.gpu_ms += call.charge.gpu_ms / call.users

  async def sample(self, cmd: Cmd, store: Store, folder: str | None, charge: Charge) -> Reply:
    name = cmd.version.partition("@")[0] if cmd.version else None
    if name or not self.spec.lora:
      try:
        path = folder or self.spec.base
        if cmd.version and (not folder or not os.path.isdir(folder)):
          path, _ = await asyncio.to_thread(store.local_folder, cmd.version)
        await self.share((path, name), lambda: self.model.load((path, name)), charge)
      except Exception as exc:
        return Reply.error(exc)
    return await self.model.execute(cmd, name, gpu_timer=self.gpu_timer, charge=charge)

  async def execute(self, cmd: Cmd, gpus: tuple[int, ...], node, folder=None):
    charge = Charge()
    try:
      with span(f"node.{self.spec.role}"):
        await self.place(gpus, node.open_model)
        if self.spec.role == Role.SAMPLER:
          done = Completion(await self.sample(cmd, node.store, folder, charge))
        else:
          if self.offering == cmd.run:
            self.offering = None  # An outstanding trainer claim takes precedence over the handoff.
          done = await self.gpu_timer.run(self.model.call("execute", cmd), charge)
          if state := done.residency:
            self.loaded[cmd.run] = state
          else:
            self.loaded.pop(cmd.run, None)
          self.idle_since = time.monotonic()
          if DEBUG:
            print(f"{self.id} {cmd.request_id} {cmd.op:24s} {charge.busy_ms:9d} ms")
        self.gpu_ms += charge.gpu_ms
        return replace(done, charge=charge, attempt=cmd.attempt)
    except Exception as exc:
      self.broken = True
      return Completion(Reply.error(exc), None, cmd.attempt, dead=True)


class NodeDaemon:
  def __init__(self, control, gpus: int = GPUS, node: str = "", gpu_mib: int | None = None, store: Store | None = None):
    self.control, self.store = control, store if store is not None else Store()
    self.store.start()
    self.gpus, self.id, self.boot_id = gpus, node or f"{socket.gethostname()}-{os.getpid()}", uuid.uuid4().hex[:12]
    self.gpu_mib = gpu_memory_mib() if gpu_mib is None else gpu_mib
    self.workers, self.staging, self.wanted = {}, {}, set()
    self.draining = False
    self.last_ok, self.lag, self.swept, self.sweeping, self.next_wake = time.monotonic(), 0.0, 0.0, None, None

  def begin_drain(self):
    self.draining = True

  def active(self):
    """A finished task remains in its slot only when its value still needs an acknowledgement."""
    active = []
    self.staging = {v: t for v, t in self.staging.items() if not t.done()}
    for w in self.workers.values():
      if w.maintenance and w.maintenance.done():
        if not w.maintenance.cancelled():
          w.maintenance.result()
        w.maintenance = None
      if w.maintenance:
        active.append(w.maintenance)
      for key, task in tuple(w.tasks.items()):
        if task.done() and (task.cancelled() or task.result() is None):
          del w.tasks[key]
        else:
          active.append(task)
    return active + list(self.staging.values())

  def busy(self):
    return bool(self.active())

  def open_trainer(self, worker_id: str, width: int, env: dict[str, str]) -> Process:
    dist = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={width}"] if width > 1 else []
    return Process([sys.executable, *dist, "-m", "tinyrl.workers.trainer"], env)

  def open_sampler(self, worker_id: str, spec: WorkerSpec, env: dict[str, str]) -> Sampler:
    return Sampler(spec.base, spec.lora, env, store=self.store)

  def open_model(self, wid: str, spec: WorkerSpec, gpus: tuple[int, ...]):
    visible = range(self.gpus) if spec.movable else gpus
    env = {**os.environ, **self.store.env(), "CUDA_VISIBLE_DEVICES": ",".join(map(str, visible))}
    if spec.role == Role.SAMPLER:
      if self.gpu_mib >= 64 * 1024:
        env.setdefault("TINYRL_KV_BYTES", str(24 * 2**30))
      return self.open_sampler(wid, spec, env)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return self.open_trainer(wid, spec.gpus, env)

  async def transition(self, worker, action):
    """Copy one run per turn. The original remains until the broker has accepted that exact image."""
    rid = None
    try:
      if isinstance(action, types.DetachRun) and action.discard is not None:
        rid = action.run
        if worker.offering == rid and worker.loaded.get(rid) == action.discard:
          await worker.model.call("drop_run", rid)
          del worker.loaded[rid]
          worker.offering = None
      elif action == Release.PARK:
        await worker.place(())
      elif isinstance(action, types.DetachRun) or (action == Release.STOP and worker.loaded):
        rid = action.run if isinstance(action, types.DetachRun) else next(iter(worker.loaded))
        if worker.offering is None and (state := worker.loaded.get(rid)):
          if state.revision and not state.snapshot:
            version = await worker.model.call("save_run", rid, uuid.uuid4().hex)
            worker.loaded[rid] = replace(state, snapshot=version)
          worker.offering = rid
      else:
        await worker.close()
        del self.workers[worker.id]
    except Exception as exc:
      if rid in worker.loaded and not worker.exited() and not getattr(worker.model, "broken", False):
        worker.loaded[rid] = worker.loaded.pop(rid)  # A failed save cannot block the other loaded runs.
        print(f"{worker.id} could not detach {rid}, retrying: {exc!r}", file=sys.stderr, flush=True)
        await asyncio.sleep(TICK)
      else:
        worker.broken = True

  def stage(self, version):
    async def fetch():
      try:
        await asyncio.to_thread(self.store.local_folder, version)
      except Exception as exc:
        if DEBUG:
          print(f"{self.id} retrying checkpoint {version}: {exc!r}", file=sys.stderr)
        await asyncio.sleep(TICK)

    self.staging[version] = asyncio.create_task(fetch())

  def apply(self, plan):
    self.active()
    self.next_wake = None if plan.wake_after is None else time.monotonic() + plan.wake_after
    self.wanted = set(plan.stage) | {
      i.version for g in plan.grants if g.spec.role == Role.SAMPLER for i in g.work if i.version
    }
    ready = {v: path for v in self.wanted if (path := self.store.cached_folder(v))}
    if not self.draining:
      for v in self.wanted - ready.keys() - self.staging.keys():
        self.stage(v)
    for wid, rid, attempt in plan.cancel:
      if (w := self.workers.get(wid)) and w.spec.role == Role.SAMPLER:
        if (task := w.tasks.get((rid, attempt))) and not task.cancelling():
          task.cancel()
    for w in self.workers.values():
      action = "close" if w.broken or w.exited() else plan.release.get(w.id)
      if w.offering and (action == Release.STOP or isinstance(action, types.DetachRun) and action.discard is None):
        continue  # The prepared image is already waiting for the controller.
      if action == Release.PARK and (not w.block or w.spec.exclusive):
        continue
      if action and not w.tasks and not w.maintenance:
        w.maintenance = asyncio.create_task(self.transition(w, action))
    occupied = {g: w.id for w in self.workers.values() for g in w.block}
    for grant in plan.grants:
      wid, spec, block = grant.worker, grant.spec, grant.gpus
      if block not in types.blocks(self.gpus, spec.gpus):
        continue
      if any(occupied.get(g, wid) != wid for g in block):
        continue
      work = [i for i in grant.work if spec.role != Role.SAMPLER or not i.version or i.version in ready]
      if not work:
        continue
      if not (w := self.workers.get(wid)):
        w = self.workers[wid] = Worker(wid, spec, bound=() if spec.movable else block)
      if w.spec != spec or (w.block or w.bound or block) != block or w.unavailable:
        continue
      w.block = block
      occupied.update(dict.fromkeys(block, wid))
      held = {rid for rid, _ in w.tasks}
      for i in work:
        rid = i.request_id
        if rid not in held and (spec.role == Role.SAMPLER or not w.tasks):
          w.tasks[rid, i.attempt] = asyncio.create_task(w.execute(i, block, self, ready.get(i.version)))
          held.add(rid)

  def observe(self, start):
    due = not self.draining and time.time() - self.swept > SWEEP_S and (not self.sweeping or self.sweeping.done())
    workers, completed, total = {}, [], 0
    for wid, w in self.workers.items():
      reported = set()
      for (rid, _), task in w.tasks.items():
        if task.done() and not task.cancelled() and (result := task.result()) is not None:
          if not completed or total + len(result.reply.body) <= 8 * 2**20:
            completed.append((wid, rid, result))
            reported.add(rid)
            total += len(result.reply.body)
      workers[wid] = w.observe(start, reported)
    staged = tuple(v for v in self.wanted if self.store.cached_folder(v))
    return NodeStatus(self.gpus, self.draining, self.lag, workers, staged, due, tuple(completed))

  async def step_once(self, wait_ms=0):
    if time.monotonic() - self.last_ok >= LEASE_MS / 1000:
      await self.reset()
      if self.draining:
        return False
    start = time.monotonic()
    deadline = self.last_ok + LEASE_MS / 1000
    idle = 0 if self.busy() or self.draining else min(wait_ms, LEASE_MS // 2)
    if self.next_wake is not None:
      idle = min(idle, max(0, int((self.next_wake - start) * 1000)))
    status = self.observe(start)
    try:
      async with asyncio.timeout_at(deadline):
        plan = await self.control.take(self.id, self.boot_id, status, wait_ms=idle)
      if time.monotonic() >= deadline:
        raise types.FencedError("late control response")
    except Exception as exc:
      if isinstance(exc, types.DisplacedError):
        self.begin_drain()
      if isinstance(exc, types.FencedError) or time.monotonic() >= deadline:
        await self.reset()
      return False
    self.last_ok, self.lag = start, max(0, time.monotonic() - start - idle / 1000)
    for wid, rid, result in status.completed:
      self.workers[wid].tasks.pop((rid, result.attempt), None)
    if status.want_sweep:
      self.swept = time.time()

      def sweep():
        if plan.sweep is None:
          self.store.trim_cache()
        else:
          self.store.sweep(self.store.versions() - set(plan.sweep), SWEEP_GRACE_S)

      self.sweeping = asyncio.create_task(asyncio.to_thread(sweep))
    self.apply(plan)
    return True

  async def serve(self):
    end = None
    try:
      while True:
        if self.draining:
          end = end or time.monotonic() + DRAIN_S
          if not self.workers and not self.staging or time.monotonic() >= end:
            break
        if not await self.step_once(wait_ms=int(TICK * 1000)):
          await asyncio.sleep(min(0.1, TICK))
        elif active := self.active():
          wait = TICK if self.next_wake is None else min(TICK, max(0, self.next_wake - time.monotonic()))
          await asyncio.wait(active, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
        elif self.draining:
          await asyncio.sleep(TICK)
    finally:
      await self.close()

  async def clear(self, *extra):
    await asyncio.gather(cancel(*self.staging.values(), *extra), *(w.close() for w in tuple(self.workers.values())))
    self.staging.clear()
    self.workers.clear()

  async def reset(self):
    self.wanted.clear()
    await self.clear()
    if not self.draining:
      process, generation = types.boot_epoch(self.boot_id)
      self.boot_id = f"{process}/{generation + 1}"
      self.last_ok = time.monotonic()

  async def close(self):
    self.draining = True
    await self.clear(self.sweeping)
    await asyncio.to_thread(self.store.close)


class ControlClient:
  """Msgpack client for the controller's fenced node RPCs."""

  def __init__(self, url: str | None = None):
    self.url = (getenv("CONTROL_URL", "http://127.0.0.1:8000") if url is None else url).rstrip("/")
    self.session = None

  async def aclose(self) -> None:
    if self.session and not self.session.closed:
      await self.session.close()

  async def take(self, node, boot, status, wait_ms=0):
    import aiohttp

    if self.session is None or self.session.closed:
      self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
    body = msgspec.msgpack.encode((node, boot, status, wait_ms))
    async with self.session.post(f"{self.url}/internal/take", data=body) as response:
      if response.status == 410:
        raise types.DisplacedError(await response.text())
      if response.status == 409:
        raise types.FencedError(await response.text())
      response.raise_for_status()
      return msgspec.msgpack.decode(await response.read(), type=NodePlan)


def main(node=""):
  async def run():
    control = ControlClient()
    try:
      daemon = NodeDaemon(control, node=node)
      asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, daemon.begin_drain)
      with contextlib.suppress(asyncio.CancelledError):
        await daemon.serve()
    finally:
      await control.aclose()

  asyncio.run(run())


if __name__ == "__main__":
  main()
