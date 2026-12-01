"""GPU node daemon: level-triggered `NodePlan` reconciler, `train`/`sample` executor, and `/internal/ws` client."""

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

from tinyrl import types as T
from tinyrl.process import Process
from tinyrl.sampler import Sampler
from tinyrl.store import Store
from tinyrl.types import Charge, FencedError, NodePlan, NodeSnapshot, Reply, Role, SampleDone, TrainDone, getenv, span

LEASE_MS, SWEEP_S = T.LEASE_MS, T.SWEEP_S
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
  def __init__(self, worker_id: str, spec: T.WorkerSpec, model, resident=(), bound=()):
    self.id, self.spec, self.model = worker_id, spec, model
    self.resident, self.bound, self.loaded, self.dirty = tuple(resident), tuple(bound), {}, set()
    self.wave, self.lock, self.broken = T.Wave(spec.gpus), asyncio.Lock(), False

  def exited(self) -> bool:
    return (p := getattr(self.model, "proc", None)) is not None and p.poll() is not None

  def pid(self) -> int | None:
    return None if ((p := getattr(self.model, "proc", None)) is None or p.poll() is not None) else p.pid

  def view(self) -> T.WorkerView:
    loaded, dirty = dict(self.loaded), tuple(sorted(self.dirty))
    return T.WorkerView(self.id, self.spec, self.resident, self.bound, loaded, dirty, self.pid())

  async def ensure_gpu(self, gpus: tuple[int, ...]) -> float:
    if self.resident == gpus:
      return 0.0
    async with self.lock:
      if self.broken:
        raise RuntimeError("worker broken")
      if self.resident == gpus:
        return 0.0
      t0 = time.monotonic()
      await self.model.resume(() if (self.spec.role == Role.TRAINER and not self.spec.movable) else gpus)
      self.resident = gpus
      if not self.bound and not self.spec.movable:
        self.bound = gpus
      return time.monotonic() - t0

  async def park(self) -> float:
    async with self.lock:
      if self.exited():
        raise RuntimeError("worker exited before park")
      t0 = time.monotonic()
      await self.model.park()
      self.resident = ()
      return time.monotonic() - t0

  async def close(self) -> None:
    try:
      for i in range(CLOSE_RETRIES):
        try:
          return await self.model.close()
        except Exception as exc:
          print(f"{self.id} could not close ({i + 1}/{CLOSE_RETRIES}): {exc!r}", file=sys.stderr, flush=True)
          if i + 1 < CLOSE_RETRIES:
            await asyncio.sleep(min(0.05, TICK))
    finally:
      self.resident = ()


class NodeDaemon:
  def __init__(self, control, gpus: int = GPUS, node: str = "", gpu_mib: int | None = None, store: Store | None = None):
    self.control, self.store = control, Store() if store is None else store
    self.store.start()
    self.gpus, self.id, self.boot_id = gpus, node or f"{socket.gethostname()}-{os.getpid()}", uuid.uuid4().hex[:12]
    self.gpu_mib = gpu_memory_mib() if gpu_mib is None else gpu_mib
    self.workers, self.active, self.maint_tasks = {}, {}, {}
    self.train_done, self.sample_done, self.pending_saves, self.save_retry_at = {}, {}, {}, {}
    self.parked, self.staged, self.staging, self.stage_failures = {}, {}, {}, {}
    self.plan, self.draining, self.changed, self.sweep_task = NodePlan(), False, asyncio.Event(), None
    self.last_ok, self.lag, self.swept = time.monotonic(), 0.0, 0.0

  def notify(self) -> None:
    self.changed.set()

  def begin_drain(self) -> None:
    self.draining = True
    self.reconcile()
    self.changed.set()

  def _worker_busy(self, wid: str) -> bool:
    return wid in self.maint_tasks or any(w == wid for w, _, _ in self.active.values())

  def _pending(self) -> bool:
    return any((self.active, self.maint_tasks, self.train_done, self.sample_done, self.pending_saves))

  def busy(self) -> bool:
    return self._pending() or bool(self.parked or self.staging or self.sweep_task)

  def _lease_expired(self) -> bool:
    return not self.draining and time.monotonic() - self.last_ok >= LEASE_MS / 1000

  def _drained(self, dl: float | None) -> bool:
    return dl is not None and ((not self.workers and not self._pending()) or time.monotonic() >= dl)

  def open_trainer(self, worker_id: str, width: int, env: dict[str, str]) -> Process:
    launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={width}"] if width > 1 else []
    return Process([sys.executable, *launcher, "-m", "tinyrl.trainer"], env)

  def open_sampler(self, worker_id: str, spec: T.WorkerSpec, env: dict[str, str]) -> Sampler:
    return Sampler(spec.base, spec.lora, env, store=self.store)

  def spawn(self, worker_id: str, spec: T.WorkerSpec, gpus: tuple[int, ...]) -> WorkerHandle:
    vis = range(self.gpus) if spec.movable else gpus
    env = {**os.environ, **self.store.env(), "CUDA_VISIBLE_DEVICES": ",".join(map(str, vis))}
    if spec.role == Role.SAMPLER and self.gpu_mib >= 64 * 1024:
      env.setdefault("TINYRL_KV_BYTES", str(24 * 2**30))
    elif spec.role == Role.TRAINER:
      env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    is_samp = spec.role == Role.SAMPLER
    model = self.open_sampler(worker_id, spec, env) if is_samp else self.open_trainer(worker_id, spec.gpus, env)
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

  async def _prepare(self, wid: str, spec: T.WorkerSpec, gpus: tuple[int, ...]):
    if (w := self.workers.get(wid)) is None:
      w = self.workers[wid] = self.spawn(wid, spec, gpus)
    if any(o is not w and not set(o.resident).isdisjoint(gpus) for o in self.workers.values()):
      raise RuntimeError(f"GPU collision on {gpus}")
    return w, await w.ensure_gpu(gpus), Charge()

  async def execute_train(self, call: T.TrainCall) -> TrainDone:
    w = None
    try:
      with span("node.train"):
        w, resume_s, charge = await self._prepare(call.worker, call.spec, call.gpus)
        async with w.lock:
          ipc = w.model.call("execute", call.cmd, call.run, call.snapshot, call.version)
          reply, eff = await w.wave.run(ipc, charge)
          w.loaded.pop(call.cmd.run, None)
          if eff.loaded:
            w.loaded[call.cmd.run] = eff.open_grad
            if eff.mutated:
              w.dirty.add(call.cmd.run)
          else:
            w.dirty.discard(call.cmd.run)
          if T.DEBUG:
            print(f"{w.id} {call.req_id} {call.cmd.op:24s} {charge.busy_ms:9d} ms")
          return TrainDone(call.req_id, call.worker, True, reply, charge, eff, resume_s, False, w.pid())
    except asyncio.CancelledError:
      if w is not None:
        await asyncio.shield(self.drop_worker(call.worker, w))
      raise
    except Exception as exc:
      if w is not None:
        await self.drop_worker(call.worker, w)
      return TrainDone(call.req_id, call.worker, False, Reply.error(exc), dead=True)

  async def execute_sample(self, call: T.SampleCall) -> SampleDone:
    w = None
    try:
      with span("node.sample"):
        w, resume_s, charge = await self._prepare(call.worker, call.spec, call.gpus)
        ckpt = None
        if call.version:
          try:
            ckpt = (await self.stage_version(call.version), call.version.partition("@")[0])
          except Exception:
            self.staged.pop(call.version, None)
            return SampleDone(call.req_id, call.worker, call.attempt, False, None, dead=False, pid=w.pid())
        reply = await w.model.execute(call.cmd, ckpt, wave=w.wave, charge=charge)
        if not reply.ok and w.exited():
          await self.drop_worker(call.worker, w)
          return SampleDone(call.req_id, call.worker, call.attempt, False, reply, charge, dead=True)
        return SampleDone(call.req_id, call.worker, call.attempt, True, reply, charge, resume_s, False, w.pid())
    except asyncio.CancelledError:
      raise
    except Exception as exc:
      if w is not None:
        await self.drop_worker(call.worker, w)
      return SampleDone(call.req_id, call.worker, call.attempt, False, Reply.error(exc), dead=True)

  def _bg(self, registry: dict, key, coro, *, wrap=None, on_finish=None) -> None:
    async def runner() -> None:
      try:
        await coro
      finally:
        registry.pop(key, None)
        if on_finish:
          on_finish()
        self.changed.set()

    t = asyncio.create_task(runner())
    registry[key] = wrap(t) if wrap else t

  async def _maint(self, wid: str, w: WorkerHandle, coro, *, retry_run: str | None = None) -> None:
    try:
      await coro
    except asyncio.CancelledError:
      await asyncio.shield(self.drop_worker(wid, w))
      raise
    except Exception:
      if retry_run is not None and not w.exited() and not getattr(w.model, "broken", False):
        self.save_retry_at[wid, retry_run] = time.monotonic() + 0.05
      else:
        await self.drop_worker(wid, w)

  async def _save_run(self, wid: str, w: WorkerHandle, run_id: str) -> None:
    async def run() -> None:
      async with w.lock:
        if w.exited():
          await self.drop_worker(wid, w)
        elif (ver := await w.model.call("save_run", run_id, uuid.uuid4().hex)) is None:
          w.loaded.pop(run_id, None)
          w.dirty.discard(run_id)
        else:
          self.pending_saves[wid, run_id] = T.SavedSnap(wid, run_id, ver)
          self.save_retry_at.pop((wid, run_id), None)

    await self._maint(wid, w, run(), retry_run=run_id)

  async def _drop_or_park(self, wid: str, w: WorkerHandle, run_id: str | None = None) -> None:
    async def run() -> None:
      if run_id is None:
        self.parked[wid] = await w.park()
        return
      async with w.lock:
        if not w.exited() and run_id in w.loaded:
          await w.model.call("drop_run", run_id)
        w.loaded.pop(run_id, None)
        w.dirty.discard(run_id)

    await self._maint(wid, w, run())

  def reconcile(self) -> None:
    now = time.monotonic()
    for wid, w in list(self.workers.items()):
      if self._worker_busy(wid):
        continue
      goal = None if self.draining else self.plan.workers.get(wid)
      unwanted = sorted(w.loaded.keys() - (set(goal.keep_runs) if goal is not None else set()))
      ready_save = [
        r
        for r in unwanted
        if r in w.dirty and (wid, r) not in self.pending_saves and now >= self.save_retry_at.get((wid, r), 0.0)
      ]
      coro = None
      if goal is None:
        if ready_save:
          coro = self._save_run(wid, w, ready_save[0])
        elif not (w.dirty & w.loaded.keys()):
          coro = self.drop_worker(wid, w)
      elif clean := [r for r in unwanted if r not in w.dirty]:
        coro = self._drop_or_park(wid, w, clean[0])
      elif ready_save:
        coro = self._save_run(wid, w, ready_save[0])
      elif not unwanted and w.resident and not goal.gpus:
        coro = self._drop_or_park(wid, w)
      if coro is not None:
        self._bg(self.maint_tasks, wid, coro, on_finish=self.reconcile)

  async def _prefetch(self, version: str) -> None:
    try:
      await self.stage_version(version)
      self.stage_failures.pop(version, None)
    except Exception:
      fails = self.stage_failures[version] = self.stage_failures.get(version, 0) + 1
      await asyncio.sleep(min(10.0, 0.05 * (2 ** min(fails - 1, 8))))

  async def _sweep(self, keep: set[str]) -> None:
    try:
      present = await asyncio.to_thread(self.store.versions)
      await asyncio.to_thread(self.store.sweep, present - keep, SWEEP_GRACE_S)
    finally:
      self.sweep_task = None
      self.changed.set()

  def _pack_done(self, items, state: list) -> tuple:
    out = []
    for item in items:
      sz = (len(item.reply.body) if item.reply else 0) + 512
      if state[1] and state[0] + sz > DONE_FRAME_BYTES:
        self.changed.set()
        break
      out.append(item)
      state[0], state[1] = state[0] + sz, True
    return tuple(out)

  async def build_snapshot(self) -> NodeSnapshot:
    for wid, w in list(self.workers.items()):
      if (w.exited() or w.broken) and not self._worker_busy(wid):
        await self.drop_worker(wid, w)
    for ver, folder in list(self.staged.items()):
      if not os.path.isdir(folder):
        del self.staged[ver]
    want_sweep = not self.draining and self.sweep_task is None and time.time() - self.swept > SWEEP_S
    if want_sweep:
      self.swept = time.time()
    st = [0, False]
    td, sd = self._pack_done(self.train_done.values(), st), self._pack_done(self.sample_done.values(), st)
    head = (self.id, self.boot_id, self.gpus, self.gpu_mib, self.draining, self.lag, want_sweep)
    views, saves, parked = (
      tuple(w.view() for w in self.workers.values()),
      tuple(self.pending_saves.values()),
      tuple(self.parked.items()),
    )
    return NodeSnapshot(*head, views, tuple(self.staged), tuple(self.active), td, sd, saves, parked)

  def apply(self, plan: NodePlan) -> None:
    self.last_ok = time.monotonic()
    if plan.reset:
      raise FencedError("controller reset node incarnation")
    for key in plan.ack:
      if key.startswith("save:"):
        _, wid, rid = key.split(":", 2)
        self.pending_saves.pop((wid, rid), None)
        if w := self.workers.get(wid):
          w.dirty.discard(rid)
      elif key.startswith("park:"):
        self.parked.pop(key.removeprefix("park:"), None)
      else:
        self.train_done.pop(key, None)
        self.sample_done.pop(key, None)
    want_s = set(plan.want_samples)
    for rid, (_, is_s, task) in list(self.active.items()):
      if is_s and rid not in want_s:
        task.cancel()
    for ver in plan.stage:
      if ver not in self.staged and ver not in self.staging:
        self._bg(self.staging, ver, self._prefetch(ver))
    if plan.sweep is not None and self.sweep_task is None:
      self.sweep_task = asyncio.create_task(self._sweep(set(plan.sweep)))
    groups = (
      (plan.train, False, self.execute_train, self.train_done),
      (plan.sample, True, self.execute_sample, self.sample_done),
    )
    for calls, is_s, fn, done_map in groups:
      for c in calls:
        skip = (is_s and c.req_id not in want_s) or c.req_id in self.active or c.req_id in done_map
        if not skip and c.worker not in self.maint_tasks:

          async def run_one(call=c, run_fn=fn, dst=done_map):
            dst[call.req_id] = await run_fn(call)

          self._bg(
            self.active,
            c.req_id,
            run_one(),
            wrap=lambda bg, w=c.worker, s=is_s: (w, s, bg),
            on_finish=self.reconcile,
          )
    self.plan = plan
    self.reconcile()

  async def step_once(self) -> bool:
    if self._lease_expired():
      await self.reset()
    snap, sent_at = await self.build_snapshot(), time.monotonic()
    try:
      plan = self.control.sync(snap)
      plan = await plan if asyncio.iscoroutine(plan) else plan
      self.lag = max(0.0, time.monotonic() - sent_at)
      self.apply(plan)
      return True
    except FencedError:
      await (self.clear() if self.draining else self.reset())
    except Exception:
      if self._lease_expired():
        await self.reset()
    return False

  async def serve_socket(self, ws, heartbeat_s: float, deadline: float | None) -> float | None:
    from aiohttp import WSMsgType

    closed_t = (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR)
    sent_at = time.monotonic()
    self.changed.clear()
    await ws.send_bytes(encode_msg(await self.build_snapshot()))

    async def reader() -> None:
      nonlocal sent_at
      async for frame in ws:
        if frame.type in closed_t:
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
        deadline = time.monotonic() + DRAIN_S if (self.draining and deadline is None) else deadline
        if not self._drained(deadline):
          wait_s = heartbeat_s if deadline is None else min(heartbeat_s, deadline - time.monotonic())
          with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.changed.wait(), max(0.0, wait_s))
        deadline = time.monotonic() + DRAIN_S if (self.draining and deadline is None) else deadline
        if self._drained(deadline):
          return await ws.close()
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
    if errs := [exc for t in done if not t.cancelled() and (exc := t.exception()) is not None]:
      raise next((e for e in errs if isinstance(e, FencedError)), errs[0])
    return deadline

  async def serve(self) -> None:
    dl, hb = None, min(TICK, max(0.05, LEASE_MS / 4000))
    try:
      while True:
        dl = time.monotonic() + DRAIN_S if (self.draining and dl is None) else dl
        if self._drained(dl):
          break
        if not hasattr(self.control, "connect"):
          self.changed.clear()
          ok = await self.step_once()
          if not self._drained(dl) and not self.changed.is_set():
            delay = min(0.05, TICK) if (not ok or self.busy() or self.draining) else TICK
            with contextlib.suppress(TimeoutError):
              await asyncio.wait_for(self.changed.wait(), max(0.0, delay))
          continue
        if self._lease_expired():
          await self.reset()
        try:
          async with self.control.connect() as ws:
            dl = await self.serve_socket(ws, hb, dl)
        except FencedError:
          if self.draining:
            return await self.clear()
          await self.reset()
        except Exception:
          await asyncio.sleep(min(0.05, TICK))
    finally:
      await self.close()

  async def clear(self) -> None:
    tasks = [bg for _, _, bg in self.active.values()] + [*self.maint_tasks.values(), *self.staging.values()]
    if self.sweep_task:
      tasks.append(self.sweep_task)
    regs = (self.active, self.maint_tasks, self.train_done, self.sample_done, self.pending_saves)
    for d in (*regs, self.save_retry_at, self.parked, self.staging, self.stage_failures):
      d.clear()
    self.plan, self.sweep_task = NodePlan(), None
    for t in tasks:
      t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for wid, w in list(self.workers.items()):
      await self.drop_worker(wid, w)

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

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
      async with s.ws_connect(self.ws_url, max_msg_size=0, heartbeat=None) as ws:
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
