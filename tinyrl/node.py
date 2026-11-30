"""Stateless GPU node daemon: reconciles level-triggered `NodePlan` locally and executes `train`/`sample` calls."""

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

import msgspec

from tinyrl.helpers import DEBUG, LEASE_MS, SWEEP_S, getenv, span
from tinyrl.storage.store import Store
from tinyrl.types import (
  Charge,
  Completion,
  FencedError,
  Grant,
  NodePlan,
  NodeSnapshot,
  Parked,
  Reply,
  Role,
  SavedSnap,
  WorkerSpec,
  WorkerView,
)
from tinyrl.workers.accounting import Wave
from tinyrl.workers.process import Process
from tinyrl.workers.sampler import Sampler

GPUS, DRAIN_S, TICK = getenv("GPUS", 1), getenv("DRAIN_S", 20.0), getenv("TICK", 0.25)
SWEEP_GRACE_S, DONE_FRAME_BYTES, CLOSE_RETRIES = 600, getenv("DONE_FRAME_BYTES", 8 * 2**20), 5
encode_msg, decode_msg = msgspec.msgpack.encode, msgspec.msgpack.decode


def gpu_memory_mib() -> int:
  if override := getenv("GPU_MEMORY_MIB", 0):
    return int(override)
  with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
    cmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"]
    return int(subprocess.check_output(cmd, timeout=2, stderr=subprocess.DEVNULL))
  return 0


class WorkerHandle:
  def __init__(
    self, worker_id: str, spec: WorkerSpec, model, resident: tuple[int, ...] = (), bound: tuple[int, ...] = ()
  ):
    self.id, self.spec, self.model = worker_id, spec, model
    self.bound, self.resident = tuple(bound), tuple(resident)
    self.loaded: dict[str, bool] = {}
    self.dirty: set[str] = set()
    self.wave, self.lock, self.broken = Wave(spec.gpus), asyncio.Lock(), False

  def exited(self) -> bool:
    return (proc := getattr(self.model, "proc", None)) is not None and proc.poll() is not None

  def pid(self) -> int | None:
    proc = getattr(self.model, "proc", None)
    return None if (proc is None or proc.poll() is not None) else proc.pid

  def view(self) -> WorkerView:
    return WorkerView(
      self.id, self.spec, self.resident, self.bound, dict(self.loaded), tuple(sorted(self.dirty)), self.pid()
    )

  async def ensure_gpu(self, gpus: tuple[int, ...], workers) -> float:
    async with self.lock:
      if self.broken:
        raise RuntimeError("worker broken")
      if self.resident == gpus:
        return 0.0
      if self.resident or any(w is not self and not set(w.resident).isdisjoint(gpus) for w in workers):
        raise RuntimeError(f"GPUs must be parked before entering {gpus}")
      started = time.monotonic()
      pinned_trainer = self.spec.role == Role.TRAINER and not self.spec.movable
      # Reserve before the first await; retain occupancy if resume fails or is cancelled.
      self.resident = gpus
      try:
        await self.model.resume(() if pinned_trainer else gpus)
      except BaseException:
        self.broken = True
        raise
      if not self.bound and not self.spec.movable:
        self.bound = gpus
      return time.monotonic() - started

  async def park(self) -> float:
    async with self.lock:
      if self.exited():
        raise RuntimeError("worker exited before park")
      started = time.monotonic()
      await self.model.park()
      self.resident = ()
      return time.monotonic() - started

  async def close(self) -> None:
    for attempt in range(CLOSE_RETRIES):
      try:
        await self.model.close()
        self.resident = ()
        return
      except Exception as exc:
        print(f"{self.id} could not close ({attempt + 1}/{CLOSE_RETRIES}): {exc!r}", file=sys.stderr, flush=True)
        if attempt + 1 == CLOSE_RETRIES:
          raise
        await asyncio.sleep(min(0.05, TICK))


class NodeDaemon:
  def __init__(self, control, gpus: int = GPUS, node: str = "", gpu_mib: int | None = None, store: Store | None = None):
    self.control = control
    self.store = Store() if store is None else store
    self.store.start()
    self.gpus = gpus
    self.id = node or f"{socket.gethostname()}-{os.getpid()}"
    self.boot_id = uuid.uuid4().hex[:12]
    self.gpu_mib = gpu_memory_mib() if gpu_mib is None else gpu_mib

    self.workers: dict[str, WorkerHandle] = {}
    self.active: dict[str, tuple[Grant, asyncio.Task]] = {}
    self.maint_tasks: dict[str, asyncio.Task] = {}  # wid -> local park/save/drop/stop task
    self.outbox: dict[str, Completion | SavedSnap | Parked] = {}
    self.park_seq = 0
    self.save_retry_at: dict[tuple[str, str], float] = {}
    self.staged: dict[str, str] = {}
    self.staging: dict[str, asyncio.Task] = {}
    self.plan = NodePlan()
    self.draining = False
    self.changed = asyncio.Event()
    self.sweep_task: asyncio.Task | None = None
    self.last_ok, self.lag, self.swept = time.monotonic(), 0.0, 0.0

  def notify(self) -> None:
    self.changed.set()

  def begin_drain(self) -> None:
    self.draining = True
    self.reconcile()
    self.changed.set()

  def _worker_busy(self, wid: str) -> bool:
    return wid in self.maint_tasks or any(call.worker == wid for call, _ in self.active.values())

  def busy(self) -> bool:
    return bool(self.active or self.maint_tasks or self.outbox or self.staging or self.sweep_task)

  def _lease_expired(self) -> bool:
    return not self.draining and time.monotonic() - self.last_ok >= LEASE_MS / 1000

  def _drained(self, deadline: float | None) -> bool:
    return deadline is not None and (
      (not self.workers and not self.active and not self.maint_tasks and not self.outbox)
      or time.monotonic() >= deadline
    )

  def open_trainer(self, worker_id: str, width: int, env: dict[str, str]) -> Process:
    launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={width}"] if width > 1 else []
    return Process([sys.executable, *launcher, "-m", "tinyrl.workers.trainer"], env)

  def open_sampler(self, worker_id: str, spec: WorkerSpec, env: dict[str, str]) -> Sampler:
    return Sampler(spec.base, spec.lora, env, store=self.store)

  def spawn(self, worker_id: str, spec: WorkerSpec, gpus: tuple[int, ...]) -> WorkerHandle:
    visible = range(self.gpus) if spec.movable else gpus
    env = {**os.environ, **self.store.env(), "CUDA_VISIBLE_DEVICES": ",".join(map(str, visible))}
    if spec.role == Role.SAMPLER and self.gpu_mib >= 64 * 1024:
      env.setdefault("TINYRL_KV_BYTES", str(24 * 2**30))
    elif spec.role == Role.TRAINER:
      env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    model = (
      self.open_sampler(worker_id, spec, env)
      if spec.role == Role.SAMPLER
      else self.open_trainer(worker_id, spec.gpus, env)
    )
    return WorkerHandle(worker_id, spec, model, bound=() if spec.movable else gpus)

  async def drop_worker(self, worker_id: str, worker: WorkerHandle) -> None:
    worker.broken = True
    await worker.close()
    if self.workers.get(worker_id) is worker:
      del self.workers[worker_id]

  async def stage_version(self, version: str) -> str:
    if (cached := self.staged.get(version)) and os.path.isdir(cached):
      return cached
    folder, _ = await asyncio.to_thread(self.store.local_folder, version)
    self.staged[version] = folder
    return folder

  def _get_or_spawn(self, wid: str, spec: WorkerSpec, gpus: tuple[int, ...]) -> WorkerHandle:
    if (w := self.workers.get(wid)) is None:
      w = self.workers[wid] = self.spawn(wid, spec, gpus)
    return w

  async def execute(self, call: Grant) -> Completion:
    worker = None
    train = call.attempt is None
    try:
      worker = self._get_or_spawn(call.worker, call.spec, call.gpus)
      with span("node.train" if train else "node.sample"):
        resume_s, charge = await worker.ensure_gpu(call.gpus, self.workers.values()), Charge()
        effect = None
        if train:
          assert call.run is not None
          async with worker.lock:
            reply, effect = await worker.wave.run(
              worker.model.call("execute", call.cmd, call.run, call.snapshot, call.version), charge
            )
            worker.loaded.pop(call.cmd.run, None)
            if effect.loaded:
              worker.loaded[call.cmd.run] = effect.open_grad
              if effect.mutated:
                worker.dirty.add(call.cmd.run)
            else:
              worker.dirty.discard(call.cmd.run)
            if DEBUG:
              print(f"{worker.id} {call.req_id} {call.cmd.op:24s} {charge.busy_ms:9d} ms")
        else:
          checkpoint = None
          if call.version:
            try:
              checkpoint = (await self.stage_version(call.version), call.version.partition("@")[0])
            except Exception:
              self.staged.pop(call.version, None)
              return Completion(call.req_id, call.worker, False, pid=worker.pid(), attempt=call.attempt)
          reply = await worker.model.execute(call.cmd, checkpoint, wave=worker.wave, charge=charge)
          if not reply.ok and worker.exited():
            await self.drop_worker(call.worker, worker)
            return Completion(call.req_id, call.worker, False, reply, charge, dead=True, attempt=call.attempt)
        return Completion(
          call.req_id, call.worker, True, reply, charge, effect, resume_s, pid=worker.pid(), attempt=call.attempt
        )
    except asyncio.CancelledError:
      if worker is not None and (train or worker.broken):
        await asyncio.shield(self.drop_worker(call.worker, worker))
      raise
    except Exception as exc:
      if worker is not None:
        await self.drop_worker(call.worker, worker)
      return Completion(call.req_id, call.worker, False, Reply.error(exc), dead=True, attempt=call.attempt)

  def _bg(self, registry: dict, key, coro, *, wrap=None, on_finish=None) -> None:
    async def runner() -> None:
      try:
        await coro
      finally:
        registry.pop(key, None)
        self.changed.set()
      if on_finish is not None:
        on_finish()

    t = asyncio.create_task(runner())
    registry[key] = wrap(t) if wrap else t

  async def _maintain(self, worker: WorkerHandle, op: str, run_id: str = "") -> None:
    """One serialized lifecycle operation; only failed saves can safely keep the worker alive."""
    wid = worker.id
    try:
      if op == "close":
        await self.drop_worker(wid, worker)
      elif op == "park":
        duration = await worker.park()
        self.park_seq += 1
        self.outbox[f"park:{wid}"] = Parked(wid, self.park_seq, duration)
      else:
        async with worker.lock:
          if worker.exited():
            await self.drop_worker(wid, worker)
            return
          args = (run_id, uuid.uuid4().hex) if op == "save_run" else (run_id,)
          ver = await worker.model.call(op, *args)
          if op == "save_run" and ver is not None:
            self.outbox[f"save:{wid}:{run_id}"] = SavedSnap(wid, run_id, ver)
            self.save_retry_at.pop((wid, run_id), None)
            return
          worker.loaded.pop(run_id, None)
          worker.dirty.discard(run_id)
    except asyncio.CancelledError:
      await asyncio.shield(self.drop_worker(wid, worker))
      raise
    except Exception:
      if op == "close":
        raise
      if op == "save_run" and not worker.exited() and not getattr(worker.model, "broken", False):
        self.save_retry_at[wid, run_id] = time.monotonic() + 0.05
      else:
        await self.drop_worker(wid, worker)

  def reconcile(self) -> None:
    """Level-triggered local reconciliation: save dirty runs, drop unwanted runs, park idle GPUs, stop evicted workers."""
    now = time.monotonic()
    # Commit mutations before saving their state; reply frame limits can delay their acknowledgement.
    uncommitted = {d.worker for d in self.outbox.values() if isinstance(d, Completion) and d.attempt is None}
    for wid, w in list(self.workers.items()):
      if self._worker_busy(wid) or wid in uncommitted:
        continue
      goal = None if self.draining else self.plan.workers.get(wid)
      unwanted = sorted(w.loaded.keys() - set(goal.keep_runs) if goal else w.dirty & w.loaded.keys())
      if not unwanted:
        if goal is None:
          self._bg(self.maint_tasks, wid, self._maintain(w, "close"), on_finish=self.reconcile)
        elif w.resident and not goal.gpus:
          self._bg(self.maint_tasks, wid, self._maintain(w, "park"), on_finish=self.reconcile)
        continue
      if clean := [r for r in unwanted if r not in w.dirty]:
        self._bg(self.maint_tasks, wid, self._maintain(w, "drop_run", clean[0]), on_finish=self.reconcile)
      elif ready_save := [
        r for r in unwanted if f"save:{wid}:{r}" not in self.outbox and now >= self.save_retry_at.get((wid, r), 0.0)
      ]:
        self._bg(self.maint_tasks, wid, self._maintain(w, "save_run", ready_save[0]), on_finish=self.reconcile)

  async def _prefetch(self, version: str) -> None:
    delay = 0.05
    while version in self.plan.stage:
      try:
        await self.stage_version(version)
        return
      except Exception:
        await asyncio.sleep(delay)
        delay = min(10.0, 2 * delay)

  async def _sweep(self, keep: set[str]) -> None:
    try:
      present = await asyncio.to_thread(self.store.versions)
      await asyncio.to_thread(self.store.sweep, present - keep, SWEEP_GRACE_S)
    finally:
      self.sweep_task = None
      self.changed.set()

  async def build_snapshot(self) -> NodeSnapshot:
    for wid, w in list(self.workers.items()):
      if (w.exited() or w.broken) and not self._worker_busy(wid):
        await self.drop_worker(wid, w)
    for version, folder in list(self.staged.items()):
      if not os.path.isdir(folder):
        del self.staged[version]
    want_sweep = not self.draining and self.sweep_task is None and time.time() - self.swept > SWEEP_S
    if want_sweep:
      self.swept = time.time()

    done, frame_bytes = [], 0
    for sampling in (False, True):
      for item in self.outbox.values():
        if not isinstance(item, Completion) or (item.attempt is not None) != sampling:
          continue
        sz = (len(item.reply.body) if item.reply else 0) + 512
        if done and frame_bytes + sz > DONE_FRAME_BYTES:
          self.changed.set()
          break
        done.append(item)
        frame_bytes += sz

    return NodeSnapshot(
      self.id,
      self.boot_id,
      self.gpus,
      self.gpu_mib,
      self.draining,
      self.lag,
      want_sweep,
      tuple(w.view() for w in self.workers.values()),
      tuple(self.staged),
      tuple(self.active),
      tuple(done),
      tuple(d for d in self.outbox.values() if isinstance(d, SavedSnap)),
      tuple(d for d in self.outbox.values() if isinstance(d, Parked)),
    )

  def apply(self, plan: NodePlan) -> None:
    self.last_ok = time.monotonic()
    if plan.reset:
      raise FencedError("controller reset node incarnation")
    ack = set(plan.ack)
    for key, item in list(self.outbox.items()):
      if item.ack_id not in ack:
        continue
      del self.outbox[key]
      if isinstance(item, SavedSnap) and (w := self.workers.get(item.worker)):
        w.dirty.discard(item.run_id)

    want_samples = set(plan.want_samples)
    for rid, (call, task) in self.active.items():
      if call.attempt is not None and rid not in want_samples:
        task.cancel()
    for version in plan.stage:
      if version not in self.staged and version not in self.staging:
        self._bg(self.staging, version, self._prefetch(version))
    if plan.sweep is not None and self.sweep_task is None:
      self.sweep_task = asyncio.create_task(self._sweep(set(plan.sweep)))

    saving = {(s.worker, s.run_id) for s in self.outbox.values() if isinstance(s, SavedSnap)}
    for call in plan.calls:
      if call.attempt is not None and call.req_id not in want_samples:
        continue
      if call.attempt is None and (call.worker, call.cmd.run) in saving:
        continue  # a plan can arrive before the snapshot acknowledgement that makes this run clean
      if (
        call.req_id in self.active
        or call.req_id in self.outbox
        or call.worker in self.maint_tasks
        or f"park:{call.worker}" in self.outbox
      ):
        continue

      async def run(c: Grant = call) -> None:
        self.outbox[c.req_id] = await self.execute(c)

      self._bg(self.active, call.req_id, run(), wrap=lambda bg, c=call: (c, bg), on_finish=self.reconcile)

    self.plan = plan
    self.reconcile()

  async def step_once(self) -> bool:
    if self._lease_expired():
      await self.reset()
    snap, sent_at = await self.build_snapshot(), time.monotonic()
    try:
      plan = self.control.sync(snap)
      if asyncio.iscoroutine(plan):
        plan = await plan
      self.lag = max(0.0, time.monotonic() - sent_at)
      self.apply(plan)
      return True
    except FencedError:
      await (self.clear() if self.draining else self.reset())
      return False
    except Exception:
      if self._lease_expired():
        await self.reset()
      return False

  async def serve_socket(self, ws, heartbeat_s: float, deadline: float | None) -> float | None:
    from aiohttp import WSMsgType

    close_types = (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR)
    sent_at = time.monotonic()
    self.changed.clear()
    await ws.send_bytes(encode_msg(await self.build_snapshot()))

    async def reader() -> None:
      nonlocal sent_at
      async for frame in ws:
        if frame.type in close_types:
          return
        if frame.type == WSMsgType.BINARY:
          if sent_at:
            self.lag, sent_at = max(0.0, time.monotonic() - sent_at), 0.0
          self.apply(decode_msg(frame.data, type=NodePlan))
          if self.draining:
            self.changed.set()

    async def writer() -> None:
      nonlocal sent_at, deadline
      while not ws.closed:
        if self.draining and deadline is None:
          deadline = time.monotonic() + DRAIN_S
        if not self._drained(deadline):
          wait_s = heartbeat_s if deadline is None else min(heartbeat_s, deadline - time.monotonic())
          with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.changed.wait(), max(0.0, wait_s))
        if self.draining and deadline is None:
          deadline = time.monotonic() + DRAIN_S
        if self._drained(deadline):
          await ws.close()
          return
        self.changed.clear()
        snap = await self.build_snapshot()
        sent_at = time.monotonic()
        await ws.send_bytes(encode_msg(snap))

    async def lease_watch() -> None:
      while not self._lease_expired():
        rem = LEASE_MS / 1000 - (time.monotonic() - self.last_ok)
        await asyncio.sleep(heartbeat_s if self.draining else min(heartbeat_s, max(0.02, rem)))
      raise FencedError("controller lease expired")

    tasks = {asyncio.create_task(fn()) for fn in (reader, writer, lease_watch)}
    try:
      done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
      for t in tasks:
        t.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

    if errors := [exc for t in done if not t.cancelled() and (exc := t.exception()) is not None]:
      raise next((e for e in errors if isinstance(e, FencedError)), errors[0])
    return deadline

  async def serve(self) -> None:
    deadline: float | None = None
    heartbeat_s = min(TICK, max(0.05, LEASE_MS / 4000))
    try:
      while True:
        if self.draining and deadline is None:
          deadline = time.monotonic() + DRAIN_S
        if self._drained(deadline):
          break
        if not hasattr(self.control, "connect"):
          self.changed.clear()
          ok = await self.step_once()
          if not self._drained(deadline) and not self.changed.is_set():
            delay = min(0.05, TICK) if (not ok or self.busy() or self.draining) else TICK
            with contextlib.suppress(TimeoutError):
              await asyncio.wait_for(self.changed.wait(), max(0.0, delay))
          continue
        if self._lease_expired():
          await self.reset()
        try:
          async with self.control.connect() as ws:
            deadline = await self.serve_socket(ws, heartbeat_s, deadline)
        except FencedError:
          if self.draining:
            await self.clear()
            break
          await self.reset()
        except Exception:
          await asyncio.sleep(min(0.05, TICK))
    finally:
      await self.close()

  async def clear(self) -> None:
    tasks = (
      [bg for _, bg in self.active.values()]
      + list(self.maint_tasks.values())
      + list(self.staging.values())
      + ([self.sweep_task] if self.sweep_task else [])
    )
    for d in (
      self.active,
      self.maint_tasks,
      self.outbox,
      self.save_retry_at,
      self.staging,
    ):
      d.clear()
    self.plan = NodePlan()
    self.sweep_task = None
    for t in tasks:
      t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for wid, worker in list(self.workers.items()):
      await self.drop_worker(wid, worker)

  async def reset(self) -> None:
    self.staged.clear()
    await self.clear()
    self.boot_id, self.last_ok = uuid.uuid4().hex[:12], time.monotonic()
    self.changed.set()

  async def close(self) -> None:
    self.draining = True
    await self.clear()
    await asyncio.to_thread(self.store.close)


class ControlClient:
  def __init__(self, url: str | None = None):
    base = (getenv("CONTROL_URL", "http://127.0.0.1:8000") if url is None else url).rstrip("/")
    self.ws_url = f"{'ws' + base[4:] if base.startswith('http') else base}/internal/ws"

  @contextlib.asynccontextmanager
  async def connect(self):
    import aiohttp

    async with (
      aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session,
      session.ws_connect(self.ws_url, max_msg_size=0, heartbeat=None) as ws,
    ):
      yield ws

  async def aclose(self) -> None:
    pass


def main() -> None:
  daemon = NodeDaemon(ControlClient())

  async def run() -> None:
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, daemon.begin_drain)
    with contextlib.suppress(asyncio.CancelledError):
      await daemon.serve()

  asyncio.run(run())


if __name__ == "__main__":
  main()
