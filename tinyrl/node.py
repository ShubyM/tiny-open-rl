"""Node daemon: reports observed capacity, stages checkpoints off-GPU, and executes fleet grants."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from asyncio import create_task, gather, to_thread
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from time import monotonic

import msgspec

from tinyrl import types
from tinyrl.helpers import DEBUG, LEASE_MS, SWEEP_S, getenv, span
from tinyrl.storage.store import Store
from tinyrl.types import Charge, Cmd, Completion, DetachRun, NodePlan, NodeStatus, Release, Reply, WorkerSpec
from tinyrl.workers.accounting import GpuTimer
from tinyrl.workers.process import Process
from tinyrl.workers.sampler import Sampler

GPUS, DRAIN_S, TICK, SWEEP_GRACE_S = getenv("GPUS", 1), getenv("DRAIN_S", 20.0), getenv("TICK", 0.25), 600


def gpu_memory_mib() -> int:
  if override := getenv("GPU_MEMORY_MIB", 0):
    return int(override)
  with suppress(OSError, subprocess.SubprocessError, ValueError):
    cmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"]
    return int(subprocess.check_output(cmd, timeout=2, stderr=subprocess.DEVNULL))
  return 0


async def cancel(*tasks) -> None:
  waiting = [task for task in tasks if task and task is not asyncio.current_task()]
  for task in waiting:
    if not task.cancelling():
      task.cancel()
  await gather(*waiting, return_exceptions=True)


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
    self.resumed_at = monotonic() if resident else None
    self.idle_since = self.switch_s = self.gpu_ms = 0.0
    self.loaded: dict[str, types.Residency] = {}
    self.offering: str | None = None
    self.tasks: dict[tuple[str, int], asyncio.Task] = {}  # retained through acknowledgement
    self.maintenance: asyncio.Task | None = None
    self.gpu_timer, self.shared_calls, self.broken = GpuTimer(spec.gpus), {}, False

  @property
  def resident(self):
    return self.block if self.resumed_at is not None else ()

  @property
  def failed(self):
    return self.broken or ((proc := getattr(self.model, "proc", None)) is not None and proc.poll() is not None)

  def observe(self, now: float, reported=(), *, holding=None) -> types.LocalWorker:
    if holding is None:
      holding = {rid: attempt for rid, attempt in self.tasks if rid not in reported}
    return types.LocalWorker(
      current=self.block,
      bound=self.bound,
      holding=holding if self.spec.sampler else tuple(holding),
      busy=bool(self.failed or self.maintenance or self.offering),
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
    if self.failed:
      raise RuntimeError("worker unavailable")
    if not gpus:
      t0 = monotonic()
      await self.model.park()
      self.block, self.resumed_at, self.switch_s = (), None, monotonic() - t0
    elif self.resident != gpus:
      if self.block and self.block != gpus:
        raise ValueError("unavailable GPU block")
      self.block = gpus

      async def resume():
        if self.model is None:
          self.model = open_model(self.id, self.spec, gpus)
        t0 = monotonic()
        await self.model.resume(gpus if self.spec.sampler or self.spec.movable else ())
        self.resumed_at = monotonic()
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
      await asyncio.wait([call.task])
    if call is None:
      cost = Charge() if charge else None
      work = start()
      task = create_task(self.gpu_timer.run(work, cost) if cost else work)
      self.shared_calls[key] = call = SharedCall(task, cost)
      task.add_done_callback(lambda _: self.shared_calls.pop(key))
    call.users += 1
    try:
      await asyncio.shield(call.task)
    except asyncio.CancelledError:
      call.users -= 1
      if not call.users:
        await cancel(call.task)
      raise
    except Exception as exc:
      if not isinstance(exc, ValueError):
        self.broken = True
      raise
    finally:
      if charge and call.task.done() and call.users:
        charge.started_ms = call.charge.started_ms
        charge.busy_ms += call.charge.busy_ms
        charge.gpu_ms += call.charge.gpu_ms / call.users

  async def sample(self, cmd: Cmd, store: Store, folder: str | None, charge: Charge) -> Reply:
    name = cmd.version.partition("@")[0] if cmd.version else None
    if name or not self.spec.lora:
      try:
        if cmd.version and (not folder or not os.path.isdir(folder)):
          folder, _ = await to_thread(store.local_folder, cmd.version)
        checkpoint = folder or self.spec.base, name
        await self.share(checkpoint, lambda: self.model.load(checkpoint), charge)
      except Exception as exc:
        return Reply.error(exc)
    return await self.model.execute(cmd, name, gpu_timer=self.gpu_timer, charge=charge)

  async def execute(self, cmd: Cmd, gpus: tuple[int, ...], node, folder=None):
    run, charge = cmd.run, Charge()
    try:
      with span(f"node.{self.spec.role}"):
        await self.place(gpus, node.open_model)
        if self.spec.sampler:
          done = Completion(await self.sample(cmd, node.store, folder, charge))
        else:
          if self.offering == run:
            self.offering = None  # An outstanding trainer claim takes precedence over the handoff.
          done = await self.gpu_timer.run(self.model.call("execute", cmd), charge)
          if state := done.residency:
            self.loaded[run] = state
          else:
            self.loaded.pop(run, None)
          self.idle_since = monotonic()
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
    self.last_ok, self.lag, self.swept, self.sweeping, self.next_wake = monotonic(), 0.0, 0.0, None, None

  def begin_drain(self):
    self.draining = True

  def active(self):
    """Keep completed calls active until acknowledged."""
    active = list(self.staging.values())
    for w in self.workers.values():
      # Maintenance starts only on idle workers.
      active.extend((w.maintenance,) if w.maintenance else w.tasks.values())
    return active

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
    if spec.sampler:
      if self.gpu_mib >= 64 * 1024:
        env.setdefault("TINYRL_KV_BYTES", str(24 * 2**30))
      return self.open_sampler(wid, spec, env)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return self.open_trainer(wid, spec.gpus, env)

  async def transition(self, w, action):
    """Healthy trainers detach each run before STOP."""
    rid = action.run if isinstance(action, DetachRun) else None
    try:
      if action == Release.STOP:
        await w.close()
        del self.workers[w.id]
      elif action == Release.PARK:
        await w.place(())
      elif state := w.loaded.get(rid):
        if action.discard is None:
          if state.revision and not state.snapshot:
            version = await w.model.call("save_run", rid, uuid.uuid4().hex)
            w.loaded[rid] = replace(state, snapshot=version)
          w.offering = rid
        elif w.offering == rid and state == action.discard:
          await w.model.call("drop_run", rid)
          del w.loaded[rid]
          w.offering = None
    except Exception as exc:
      if rid in w.loaded and not w.failed and not getattr(w.model, "broken", False):
        w.loaded[rid] = w.loaded.pop(rid)  # Give siblings their turn before retrying a failed save.
        print(f"{w.id} could not detach {rid}, retrying: {exc!r}", file=sys.stderr, flush=True)
        await asyncio.sleep(TICK)
      else:
        w.broken = True
    finally:
      w.maintenance = None

  async def stage(self, version):
    try:
      await to_thread(self.store.local_folder, version)
    except Exception as exc:
      if DEBUG:
        print(f"{self.id} retrying checkpoint {version}: {exc!r}", file=sys.stderr, flush=True)
      await asyncio.sleep(TICK)
    finally:
      self.staging.pop(version, None)

  def apply(self, plan):
    self.next_wake = None if plan.wake_after is None else monotonic() + plan.wake_after
    samples = (i for g in plan.grants if g.spec.sampler for i in g.work)
    self.wanted = set(plan.stage) | {i.version for i in samples if i.version}
    ready = {v: path for v in self.wanted if (path := self.store.cached_folder(v))}
    if not self.draining:
      for v in self.wanted - ready.keys() - self.staging.keys():
        self.staging[v] = create_task(self.stage(v))
    self.release(plan)
    self.admit(plan.grants, ready)

  def release(self, plan):
    for wid, rid, attempt in plan.cancel:
      w = self.workers.get(wid)
      if w and w.spec.sampler and (task := w.tasks.get((rid, attempt))) and not task.cancelling():
        task.cancel()
    for w in self.workers.values():
      action = plan.release.get(w.id)
      if w.failed:
        action = Release.STOP
      elif action == Release.STOP and w.loaded:
        action = DetachRun(next(iter(w.loaded)))
      if w.offering and isinstance(action, DetachRun) and action.discard is None:
        continue  # Waiting for the controller to accept the previous offer.
      if action == Release.PARK and (not w.block or w.spec.exclusive):
        continue
      if action and not w.tasks and not w.maintenance:
        w.maintenance = create_task(self.transition(w, action))

  def admit(self, grants, ready):
    occupied = {g: w.id for w in self.workers.values() for g in w.block}
    for grant in grants:
      wid, spec, block = grant.worker, grant.spec, grant.gpus
      if block not in types.blocks(self.gpus, spec.gpus) or any(occupied.get(g, wid) != wid for g in block):
        continue
      work = [i for i in grant.work if not spec.sampler or not i.version or i.version in ready]
      if not work:
        continue
      if not (w := self.workers.get(wid)):
        w = self.workers[wid] = Worker(wid, spec, bound=() if spec.movable else block)
      if w.spec != spec or (w.block or w.bound or block) != block or w.failed or w.maintenance:
        continue
      w.block = block
      occupied.update(dict.fromkeys(block, wid))
      held = {rid for rid, _ in w.tasks}
      for i in work:
        rid = i.request_id
        if rid not in held and (spec.sampler or not w.tasks):
          w.tasks[rid, i.attempt] = create_task(w.execute(i, block, self, ready.get(i.version)))
          held.add(rid)

  def observe(self, start):
    due = not self.draining and time.time() - self.swept > SWEEP_S and (not self.sweeping or self.sweeping.done())
    # Allow one oversized result. Keep deferred attempts in the next inventory.
    workers, completed, remaining = {}, [], 8 * 2**20
    for wid, w in self.workers.items():
      holding = {}
      for (rid, attempt), task in tuple(w.tasks.items()):
        if not task.done():
          holding[rid] = attempt
        elif task.cancelled() or (result := task.result()) is None:
          del w.tasks[rid, attempt]
        elif completed and len(result.reply.body) > remaining:
          holding[rid] = attempt
        else:
          completed.append((wid, rid, result))
          remaining -= len(result.reply.body)
      workers[wid] = w.observe(start, holding=holding)
    staged = tuple(v for v in self.wanted if self.store.cached_folder(v))
    return NodeStatus(self.gpus, self.draining, self.lag, workers, staged, due, tuple(completed))

  def wake_delay(self, seconds):
    return seconds if self.next_wake is None else min(seconds, max(0, self.next_wake - monotonic()))

  async def step_once(self, wait_ms=0):
    lease = LEASE_MS / 1000
    if monotonic() >= self.last_ok + lease:
      await self.reset()
      if self.draining:
        return False
    start, deadline = monotonic(), self.last_ok + lease
    idle = 0 if self.busy() or self.draining else min(wait_ms, int(1000 * self.wake_delay(lease / 2)))
    status = self.observe(start)
    try:
      async with asyncio.timeout_at(deadline):
        plan = await self.control.take(self.id, self.boot_id, status, wait_ms=idle)
      if monotonic() >= deadline:
        raise types.FencedError("late control response")
    except Exception as exc:
      if isinstance(exc, types.DisplacedError):
        self.begin_drain()
      if isinstance(exc, types.FencedError) or monotonic() >= deadline:
        await self.reset()
      return False
    self.last_ok, self.lag = start, max(0, monotonic() - start - idle / 1000)
    for wid, rid, result in status.completed:
      self.workers[wid].tasks.pop((rid, result.attempt), None)
    if status.want_sweep:
      self.swept = time.time()

      def sweep():
        if plan.sweep is None:
          self.store.trim_cache()
        else:
          self.store.sweep(self.store.versions() - set(plan.sweep), SWEEP_GRACE_S)

      self.sweeping = create_task(to_thread(sweep))
    self.apply(plan)
    return True

  async def serve(self):
    end = None
    try:
      while True:
        if self.draining:
          end = end or monotonic() + DRAIN_S
          if not self.workers and not self.staging or monotonic() >= end:
            break
        if not await self.step_once(wait_ms=int(TICK * 1000)):
          await asyncio.sleep(min(0.1, TICK))
        elif active := self.active():
          await asyncio.wait(active, timeout=self.wake_delay(TICK), return_when=asyncio.FIRST_COMPLETED)
        elif self.draining:
          await asyncio.sleep(TICK)
    finally:
      await self.close()

  async def clear(self, *extra):
    await gather(cancel(*self.staging.values(), *extra), *(w.close() for w in tuple(self.workers.values())))
    self.staging.clear()
    self.workers.clear()

  async def reset(self):
    self.wanted.clear()
    await self.clear()
    if not self.draining:
      process, generation = types.boot_epoch(self.boot_id)
      self.boot_id = f"{process}/{generation + 1}"
      self.last_ok = monotonic()

  async def close(self):
    self.draining = True
    await self.clear(self.sweeping)
    await to_thread(self.store.close)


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
      if response.status in (409, 410):
        error = types.DisplacedError if response.status == 410 else types.FencedError
        raise error(await response.text())
      response.raise_for_status()
      return msgspec.msgpack.decode(await response.read(), type=NodePlan)


def main(node=""):
  async def run():
    async with aclosing(ControlClient()) as control:
      daemon = NodeDaemon(control, node=node)
      asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, daemon.begin_drain)
      with suppress(asyncio.CancelledError):
        await daemon.serve()

  asyncio.run(run())


if __name__ == "__main__":
  main()
