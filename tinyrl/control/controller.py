"""Controller kernel: thin coordinator over SQLite (durable runs) + SamplePool (RAM) + level-triggered `NodePlan`."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import time
import uuid
import weakref
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace

import msgspec

from tinyrl.control import pager, policy
from tinyrl.control.db import DB
from tinyrl.control.samples import SAMPLE_QUEUE_BYTES, SAMPLE_REPLY_BYTES, SamplePool
from tinyrl.helpers import LEASE_MS, SWEEP_S, getenv
from tinyrl.types import (
  COUNTERS,
  Charge,
  Checkpoint,
  Cmd,
  Effect,
  Ev,
  Event,
  NodePlan,
  NodeSnapshot,
  Op,
  Owner,
  Reply,
  Role,
  Run,
  RunStatus,
  TrainCall,
  TrainCmd,
  TrainDone,
  TrainingRun,
  WorkerGoal,
  WorkerSpec,
  WorkerView,
  entry_sort_key,
  parse_uri,
  validate_custom_loss,
)

GC_S, LIVE_SECONDS, READ_REPLY_TTL = 10, 30, 60
SESSION_GRACE, TICK_MS = getenv("SESSION_GRACE", 60), getenv("TICK_MS", 100)
REPLY_TTL, SESSION_TTL = getenv("REPLY_TTL", 3600), getenv("SESSION_TTL", 7 * 24 * 3600)
STABILITY_TTL, STABILITY_BYTES = getenv("STABILITY_TTL", 24 * 3600), getenv("STABILITY_BYTES", 512 * 2**20)


@dataclass
class NodeConn:
  id: str
  boot_id: str
  gpus: int
  gpu_mib: int = 0
  draining: bool = False
  until: float = 0.0
  lag: float = 0.0
  workers: dict[str, WorkerView] = field(default_factory=dict)
  staged: set[str] = field(default_factory=set)
  active: set[str] = field(default_factory=set)
  plan: NodePlan = field(default_factory=NodePlan)
  last_pushed: bytes = b""
  push_ev: asyncio.Event = field(default_factory=asyncio.Event)

  @property
  def evicting(self) -> set[str]:
    return self.workers.keys() - self.plan.workers.keys()


class Controller:
  """Zero RAM shadow of SQLite: durable truth lives in `db`, stateless sampling in `samples`, live links in `nodes`."""

  def __init__(self, path: str | None = None, *, scheduler: Callable | None = None):
    self.db = DB(getenv("TINYRL_DB", "/tmp/tinyrl.db") if path is None else path)
    self.samples = SamplePool()
    self.nodes: dict[str, NodeConn] = {}
    self.fair_ms: dict[str, float] = {}
    self.made = self.event_seq = 0
    self.scheduler = pager.schedule if scheduler is None else scheduler
    self.events: deque[Event] = deque(maxlen=100_000)
    self.waiters: weakref.WeakValueDictionary[str, asyncio.Event] = weakref.WeakValueDictionary()
    self.gc_due = self.sweep_due = self.lag_due = 0.0
    self.next_wake: float | None = None

    grace = time.monotonic() + LEASE_MS / 1000
    for _, nid, bid in self.db.live_owners():
      self.nodes.setdefault(nid, NodeConn(nid, bid, gpus=0, until=grace))
    for tc in self.db.claimed_commands():
      if tc.owner:
        self.nodes.setdefault(tc.owner[1], NodeConn(tc.owner[1], tc.owner[2], gpus=0, until=grace))

  @property
  def tick_s(self) -> float:
    return TICK_MS / 1000

  async def aclose(self) -> None:
    if self.db is not None:
      self.db.close()
      self.db = None

  def notify(self, req_id: str) -> None:
    if waiter := self.waiters.pop(req_id, None):
      waiter.set()

  def record_event(self, kind: Ev, body: dict) -> Event:
    self.event_seq += 1
    now = time.time()
    ev = Event(f"{int(now * 1000)}-{self.event_seq}", now, str(Ev(kind)), body)
    self.events.append(ev)
    return ev

  def read_events(self, after: str = "0-0", count: int = 10_000) -> list[Event]:
    cursor = entry_sort_key(after)
    return [ev for ev in self.events if entry_sort_key(ev.id) > cursor][:count]

  def healthy_nodes(self) -> dict[str, NodeConn]:
    return {nid: n for nid, n in sorted(self.nodes.items()) if n.gpus and not n.draining}

  def is_sampler(self, run_id: str, req_id: str = "") -> bool:
    if run_id in self.samples.endpoints:
      return True
    if self.db.get_run(run_id) is not None:
      return False
    return req_id.startswith("samp-")

  def account(self, run_id: str, tr_map: dict[str, TrainingRun] | None = None) -> str:
    if (ep := self.samples.endpoints.get(run_id)) is not None and ep.live:
      if ep.run.account:
        return ep.run.account
      if pid := ep.run.train_run:
        p = tr_map.get(pid) if tr_map is not None else self.db.get_run(pid)
        if p is not None and p.live:
          return self.account(pid, tr_map)
      return ep.run.session or run_id
    tr = tr_map.get(run_id) if tr_map is not None else self.db.get_run(run_id)
    if tr is None or not tr.live:
      return run_id
    return tr.run.account or tr.run.session or run_id

  def demand_runs(
    self, tr_map: dict[str, TrainingRun] | None = None, q_counts: dict[str, int] | None = None
  ) -> list[tuple[str, WorkerSpec, int]]:
    tr_map = {tr.run.id: tr for tr in self.db.list_runs(live_only=True)} if tr_map is None else tr_map
    q_counts = self.db.queue_counts() if q_counts is None else q_counts
    out = [(self.account(r, tr_map), tr.run.spec, q_counts.get(r, 0)) for r, tr in tr_map.items()]
    for r, ep in self.samples.endpoints.items():
      if ep.live and (not ep.run.spec.train_run or ep.run.spec.train_run in tr_map):
        out.append((self.account(r, tr_map), ep.run.spec, len(ep.queue)))
    return out

  def advance_lag(self, capacity: dict[str, int] | None = None) -> None:
    cap = {nid: n.gpus for nid, n in self.nodes.items() if n.gpus and not n.draining} if capacity is None else capacity
    service, lag, seen, weights = self.db.load_accounts()
    demand = policy.account_demand(self.demand_runs(), cap)
    lg, sn = policy.update_lag(lag, seen, service, float(sum(cap.values())), demand, weights)
    if lg != lag or sn != seen:
      with self.db:
        self.db.save_accounts(service, lg, sn, weights)

  # --- sessions, runs & checkpoints ---

  def heartbeat_session(self, sid: str, metadata: dict | None = None, *, finish: bool = False, **kw) -> None:
    with self.db:
      self.db.save_session(sid, time.time(), metadata, finish=finish, **kw)

  def get_session(self, sid: str) -> dict | None:
    if (sess := self.db.load_session(sid)) is None:
      return None
    tr_ids = [tr.run.id for tr in self.db.list_runs(session_id=sid)]
    samp_ids = sorted(r for r, ep in self.samples.endpoints.items() if ep.run.session == sid)
    return sess | {
      "live": time.time() - sess["seen"] < LIVE_SECONDS,
      "runs": sorted([*tr_ids, *samp_ids]),
      "training_run_ids": tr_ids,
      "sampler_ids": samp_ids,
    }

  def list_sessions(self, limit: int = 20, offset: int = 0) -> list[str]:
    return self.db.list_sessions(limit, offset)

  def all_sessions(self) -> dict[str, dict]:
    return self.db.all_sessions()

  def search_sessions(self, **kw) -> tuple[list[dict], tuple[float, str] | None]:
    return self.db.search_sessions(time.time(), **kw)

  def assign_session_project(self, sid: str, project_id: str) -> bool:
    if not project_id:
      raise ValueError("project_id is required")
    with self.db:
      return self.db.assign_session_project(sid, project_id, time.time())

  def create_custom_loss(self, session_id: str, seq_id: int, spec: dict) -> tuple[str, str]:
    validate_custom_loss(spec)
    loss_id = f"{session_id}-loss-{seq_id}"
    req_id = f"{loss_id}/0-0"
    reply = Reply(True, "application/json", json.dumps({"type": "create_custom_loss", "loss_id": loss_id}).encode())
    with self.db:
      self.db.save_custom_loss(loss_id, session_id, {**spec, "session_id": session_id, "loss_id": loss_id})
      self.db.save_reply(req_id, reply, time.time() + REPLY_TTL)
    return req_id, loss_id

  def get_custom_loss(self, loss_id: str) -> dict | None:
    return self.db.get_custom_loss(loss_id)

  def end_session(self, sid: str) -> None:
    live_tr = [tr.run.id for tr in self.db.list_runs(live_only=True, session_id=sid)]
    queued = [bool(self.submit_command(r, Op.DELETE_MODEL, b"{}")) for r in live_tr]
    for r in sorted(r for r, ep in self.samples.endpoints.items() if ep.live and ep.run.session == sid):
      self.delete_run(r)
    with self.db:
      if any(queued):
        self.db.touch_session(sid, time.time())
      else:
        self.db.deactivate_session(sid)

  def create_run(self, run: Run) -> None:
    now = time.time()
    if run.role == Role.SAMPLER:
      self.samples.create(run, now)
    else:
      with self.db:
        self.db.insert_run(TrainingRun(run, now))
    fields = ("role", "base", "rank", "exclusive", "train_run", "gpus")
    self.record_event(Ev.RUN_CREATED, {"run": run.id, **{k: getattr(run, k) for k in fields}})
    self.schedule()

  def register_external_weights(
    self, run_id: str, base_model: str, rank: int, lora: dict, uri: str, version: str, size: int, meta: dict
  ) -> Checkpoint:
    now = time.time()
    tr = TrainingRun(Run(run_id, base_model, rank, "", None, lora), now, status=RunStatus.SAVED)
    ckpt = Checkpoint(uri, version, size, now, None, False, meta)
    with self.db:
      self.db.insert_run(tr)
      self.db.save_checkpoint(ckpt)
    return ckpt

  def join_sampling_session(self, run_id: str) -> int:
    return self.samples.join(run_id)

  def get_run(self, run_id: str) -> dict | None:
    if (ep := self.samples.info(run_id)) is not None:
      return ep
    if (tr := self.db.get_run(run_id)) is None:
      return None
    extra = ({"owner": list(tr.owner)} if tr.owner else {}) | ({"snapshot": tr.snapshot} if tr.snapshot else {})
    return {**asdict(tr.run), "created": tr.created, "status": str(tr.status), **tr.counters, **extra}

  def list_training_runs(self) -> list[TrainingRun]:
    return sorted(self.db.list_runs(), key=lambda tr: (-tr.created, tr.run.id))

  def delete_run(self, run_id: str) -> None:
    now = time.time()
    if run_id in self.samples.endpoints:
      dropped, _ = self.samples.delete(run_id, now)
      for cid in dropped:
        self.notify(cid)
    elif (tr := self.db.get_run(run_id)) is not None:
      cmds = self.db.run_commands(run_id)
      err = Reply.error(RuntimeError(f"run {run_id} was deleted"))
      with self.db:
        for tc in cmds:
          self.db.save_reply(tc.cmd.request_id, err, now + REPLY_TTL)
        self.db.update_run_state(
          run_id, status=RunStatus.DELETED, owner=None, snapshot=None, deleted_at=now, counters=tr.counters
        )
        self.db.remove_command(None, run_id, deleting=True)
      self.fair_ms.pop(run_id, None)
      for tc in cmds:
        self.notify(tc.cmd.request_id)
    self.record_event(Ev.RUN_DELETED, {"run": run_id})
    self.schedule()

  def put_checkpoint(self, ckpt: Checkpoint) -> None:
    with self.db:
      self.db.save_checkpoint(ckpt)

  def list_checkpoints(self, run: str | None = None) -> list[Checkpoint]:
    return self.db.list_checkpoints(time.time(), run)

  def search_checkpoints(self, **kw) -> tuple[list[Checkpoint], tuple[float, str] | None]:
    return self.db.search_checkpoints(time.time(), **kw)

  def get_checkpoint(self, uri: str) -> Checkpoint | None:
    return self.db.get_checkpoint(uri, time.time())

  def checkpoint_version(self, uri: str) -> str:
    if ckpt := self.get_checkpoint(uri):
      return ckpt.version
    raise ValueError(f"no checkpoint at {uri}")

  def set_checkpoint_ttl(self, uri: str, ttl: int | None) -> bool:
    now = time.time()
    with self.db:
      return self.db.set_checkpoint_ttl(uri, now + ttl if ttl else None, now)

  def set_checkpoint_public(self, uri: str, public: bool) -> bool:
    with self.db:
      return self.db.set_checkpoint_public(uri, public, time.time())

  def copy_weights(
    self,
    source_path: str,
    *,
    session_id: str | None = None,
    model_seq_id: int | None = None,
    destination_project_id: str | None = None,
    ttl_seconds: int | None = None,
  ) -> str:
    if (src := self.get_checkpoint(source_path)) is None:
      raise LookupError(f"no checkpoint at {source_path}")
    src_run_id, src_cid = parse_uri(source_path)
    kind = src_cid.split("/", 1)[0]
    dest_run_id = f"{session_id}-{model_seq_id}" if session_id and model_seq_id is not None else str(uuid.uuid4())
    src_tr = self.db.get_run(src_run_id)
    base = src.meta.get("base") or (src_tr.run.base if src_tr else "")
    rank = int(src.meta.get("rank") or (src_tr.run.rank if src_tr else 0))
    dest_uri = f"tinker://{dest_run_id}/{kind}/copy-{uuid.uuid4().hex[:8]}"
    now = time.time()
    meta = {**src.meta, **({"project_id": destination_project_id} if destination_project_id else {})}
    copied = Checkpoint(dest_uri, src.version, src.size, now, now + ttl_seconds if ttl_seconds else None, False, meta)
    with self.db:
      if self.db.get_run(dest_run_id) is None:
        self.db.insert_run(TrainingRun(Run(dest_run_id, base, rank, session_id or ""), now, status=RunStatus.SAVED))
      self.db.save_checkpoint(copied)
    return dest_uri

  def delete_checkpoint(self, uri: str) -> bool:
    with self.db:
      return self.db.delete_checkpoint(uri, time.time())

  def live_versions(self) -> list[str]:
    now = time.time()
    vers = (
      {c.version for c in self.db.list_checkpoints(now) if c.version}
      | self.db.active_stability_refs(now)
      | self.db.live_command_versions()
      | self.samples.live_versions()
    )
    return sorted({v.partition("@")[0] for v in vers})

  # --- commands, replies & billing ---

  def seen_request(self, run_id: str, seq_id: int | None) -> str | None:
    if seq_id is None:
      return None
    now = time.time()
    if run_id in self.samples.endpoints:
      return self.samples.seen_request(run_id, seq_id, now)
    return self.db.seen_request(run_id, seq_id, now)

  def submit_command(
    self, run_id: str, op: Op, body: bytes, seq_id=None, cost=1, uri=None, stability_refs=None, *, schedule: bool = True
  ) -> str | None:
    now = time.time()
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      ckpt = self.get_checkpoint(ep.run.model_path) if ep.run.model_path else None
      missing = f"no checkpoint at {ep.run.model_path}" if (ep.run.model_path and ckpt is None) else None
      req_id = self.samples.submit(
        run_id,
        body,
        seq_id=seq_id,
        cost=cost,
        version=ckpt.version if ckpt else None,
        account_of=self.account,
        now=now,
        session_ttl=SESSION_TTL,
      )
      if req_id and missing:
        self.finish_sample(req_id, None, Reply.error(ValueError(missing)), None, 0)
      if req_id and schedule:
        self.schedule()
      return req_id

    if existing := self.seen_request(run_id, seq_id):
      return existing
    if (tr := self.db.get_run(run_id)) is None or not tr.live:
      return None
    if run_id not in self.fair_ms:
      acct, spec = self.account(run_id), tr.run.spec
      peers = [
        v
        for k, v in self.fair_ms.items()
        if (o := self.db.get_run(k)) and o.live and o.run.spec == spec and self.account(k) == acct
      ]
      self.fair_ms[run_id] = min(peers, default=0.0)
    with self.db:
      req_id = self.db.insert_command(run_id, Op(op), body, cost, uri, seq_id, now + SESSION_TTL, stability_refs, now)
    if schedule:
      self.schedule()
    return req_id

  def read_reply(self, req_id: str) -> Reply | None:
    now, read_ttl, rid = time.time(), min(REPLY_TTL, READ_REPLY_TTL), req_id.partition("/")[0]
    if self.is_sampler(rid, req_id):
      return self.samples.read_reply(req_id, now, read_ttl)
    with self.db:
      return self.db.read_reply(req_id, now, read_ttl)

  async def wait_for_reply(self, req_id: str, timeout: float) -> Reply | None:
    deadline = time.monotonic() + max(0.0, timeout)
    while (reply := self.read_reply(req_id)) is None:
      if (rem := deadline - time.monotonic()) <= 0:
        return None
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(self.waiters.setdefault(req_id, asyncio.Event()).wait(), rem)
    return reply

  def queued_and_in_flight(self, run_id: str) -> dict:
    if run_id in self.samples.endpoints:
      return self.samples.queued_and_in_flight(run_id)
    if (tr := self.db.get_run(run_id)) is None or not tr.live:
      return {"live": False}
    now, cmds = time.time(), self.db.run_commands(run_id)
    fly = [
      {
        "request_id": tc.cmd.request_id,
        "trainer": tc.owner[0],
        "deliveries": 1,
        "seconds": max(0.0, now - (tc.claimed_at or now)),
      }
      for tc in cmds
      if tc.owner
    ]
    return {"live": True, "queued": len(cmds) - len(fly), "in_flight": fly}

  def queue_state(self, req_id: str) -> str:
    rid = req_id.partition("/")[0]
    if (ep := self.samples.endpoints.get(rid)) is not None:
      if not ep.live or req_id not in ep.queue:
        return "active"
      need = ep.run.spec.gpus
    else:
      tr = self.db.get_run(rid)
      if tr is None or not tr.live or self.db.get_command(req_id) is None:
        return "active"
      need = tr.run.spec.gpus
    return "active" if any(n.gpus >= need for n in self.healthy_nodes().values()) else "paused_capacity"

  def cancel_request(self, req_id: str) -> bool:
    rid = req_id.partition("/")[0]
    err = Reply.error(RuntimeError(f"request {req_id} was cancelled"))
    if (ep := self.samples.endpoints.get(rid)) is not None:
      if (it := ep.queue.get(req_id)) is None:
        return False
      self.finish_sample(req_id, it.owner, err, None, it.attempt)
      self.schedule()
      return True
    if (tc := self.db.get_command(req_id)) is None:
      return False
    self.finish_train(req_id, tc.owner, err)
    self.schedule()
    return True

  async def retrieve_futures(
    self,
    sampling_session_id: str,
    cloned_sampler_id: int = 0,
    prev_cursor: int = 0,
    timeout: float = 30.0,
    retrieved_request_ids: Iterable[str] = (),
  ) -> tuple[list[dict], int]:
    return await self.samples.retrieve_futures(
      sampling_session_id, cloned_sampler_id, prev_cursor, timeout, retrieved_request_ids
    )

  def apply_charge(self, cmd: Cmd, reply: Reply, charge: Charge | None, counters: dict) -> float:
    counters["failed"] += int(not reply.ok)
    counters["steps"] += int(reply.ok and cmd.op == Op.OPTIM_STEP)
    if charge is not None:
      counters["cmds"] += 1
      counters["busy_ms"] += charge.busy_ms
      counters["wait_ms"] += max(0, charge.started_ms - entry_sort_key(cmd.entry_id)[0])
      if reply.ok:
        counters["tokens"] += cmd.cost
      if charge.gpu_ms:
        if acct := self.account(cmd.run):
          self.db.add_service(acct, charge.gpu_ms)
        return charge.gpu_ms
    return 0.0

  def finish_train(
    self,
    req_id: str,
    owner: Owner | None,
    reply: Reply,
    charge: Charge | None = None,
    *,
    mutated: bool = False,
    checkpoint: Checkpoint | None = None,
    dead: bool = False,
    loaded: bool = True,
  ) -> bool:
    rid = req_id.partition("/")[0]
    tr, tc = self.db.get_run(rid), self.db.get_command(req_id)
    if tr is None or tc is None or tc.owner != owner:
      return False
    now, deleting = time.time(), tc.cmd.op == Op.DELETE_MODEL and reply.ok
    all_cmds = self.db.run_commands(rid) if deleting else [tc]
    counters = dict(tr.counters)
    status, next_owner, snapshot, del_at = tr.status, tr.owner, tr.snapshot, tr.deleted_at
    if deleting:
      status, next_owner, snapshot, del_at = RunStatus.DELETED, None, None, now
    else:
      if mutated:
        snapshot, status = None, RunStatus.LIVE
      if dead and owner:
        next_owner, status = None, RunStatus.LOST if status == RunStatus.LIVE else status
      elif dead or status in (RunStatus.FRESH, RunStatus.LOST) or (not loaded and status == RunStatus.SAVED):
        next_owner = None

    with self.db:
      gpu_ms = self.apply_charge(tc.cmd, reply, charge, counters)
      self.db.remove_command(req_id, rid, deleting=deleting)
      self.db.save_reply(req_id, reply, now + REPLY_TTL)
      if deleting:
        err = Reply.error(RuntimeError(f"run {rid} was deleted"))
        for other in all_cmds:
          if other.cmd.request_id != req_id:
            self.db.save_reply(other.cmd.request_id, err, now + REPLY_TTL)
      if checkpoint and reply.ok:
        self.db.save_checkpoint(checkpoint)
      self.db.update_run_state(
        rid, status=status, owner=next_owner, snapshot=snapshot, deleted_at=del_at, counters=counters
      )
      if dead and owner and not deleting:
        self.db.clear_owners_on(owner[1], owner[2], owner[0], lose=True)

    if deleting or self.db.head_command(rid) is None:
      self.fair_ms.pop(rid, None)
    elif rid in self.fair_ms:
      self.fair_ms[rid] += gpu_ms
    for item in all_cmds:
      self.notify(item.cmd.request_id)
    if deleting:
      self.record_event(Ev.RUN_DELETED, {"run": rid})
    return True

  def finish_sample(self, req_id: str, owner: Owner | None, reply: Reply, charge: Charge | None, attempt: int) -> bool:
    now = time.time()
    if (hit := self.samples.pending(req_id, owner, attempt)) is None:
      return False
    ep, item = hit
    counters = dict(ep.counters)
    writes = (reply.ok and reply.stability) or (charge and charge.gpu_ms)
    with self.db if writes else contextlib.nullcontext():
      gpu_ms = self.apply_charge(item.cmd, reply, charge, counters)
      if reply.ok and reply.stability:
        self.db.record_stability(reply.stability, now + STABILITY_TTL, STABILITY_BYTES)
    # Publish only after the durable effects commit. A failed write leaves the claim retryable.
    self.samples.complete(req_id, owner, reply, attempt, now + REPLY_TTL)
    ep.counters = counters
    if gpu_ms and ep.fair_ms is not None:
      ep.fair_ms += gpu_ms
    self.notify(req_id)
    return True

  # --- scheduler execution mechanisms ---

  def alloc_worker_id(self, node_id: str) -> str:
    used = {wid for n in self.nodes.values() for wid in (n.workers.keys() | n.plan.workers.keys())}
    self.made = next(i for i in itertools.count(self.made + 1) if f"w{i}" not in used)
    wid = f"w{self.made}"
    self.record_event(Ev.PLACED, {"proc": wid, "node": node_id})
    return wid

  def claim_train(self, node: NodeConn, wid: str, block: tuple[int, ...], tr: TrainingRun, tc: TrainCmd) -> bool:
    op = tc.cmd.op
    ver = (
      self.checkpoint_version(tc.uri or "")
      if op == Op.LOAD_WEIGHTS
      else (
        uuid.uuid4().hex if op in (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_FOR_SAMPLER, Op.SAVE_WEIGHTS_EXTERNAL) else None
      )
    )
    w = node.workers.get(wid)
    in_mem = w is not None and tr.run.id in w.loaded
    snap = tr.snapshot if (tr.status == RunStatus.SAVED and not in_mem and op != Op.LOAD_WEIGHTS) else None
    with self.db:
      return self.db.claim_command(
        tc.cmd.request_id, tr.run.id, (wid, node.id, node.boot_id), time.time(), block, snap, ver
      )

  def claim_samples(self, node: NodeConn, wid: str, block: tuple[int, ...], batch: list[Cmd], now: float) -> None:
    owner = (wid, node.id, node.boot_id)
    for cmd in batch:
      self.samples.claim(cmd, owner, block, now)

  def detach_run(self, node: NodeConn, wid: str, run_id: str, tr: TrainingRun) -> None:
    w = node.workers.get(wid)
    if tr.status == RunStatus.LIVE and w is not None and run_id in w.loaded:
      if (goal := node.plan.workers.get(wid)) is not None:
        node.plan.workers[wid] = replace(goal, keep_runs=tuple(r for r in goal.keep_runs if r != run_id))
      return
    with self.db:
      self.db.clear_run_owner(run_id, lose=False)

  def evict_worker(self, node: NodeConn, wid: str) -> None:
    w = node.workers.get(wid)
    loaded = set(w.loaded) if w else set()
    with self.db:
      for tr in self.db.owned_runs(node.id, node.boot_id, wid):
        if tr.status != RunStatus.LIVE:
          self.db.clear_run_owner(tr.run.id, lose=False)
        elif tr.run.id not in loaded:
          self.db.clear_run_owner(tr.run.id, lose=True)
    node.plan.workers.pop(wid, None)

  def _train_calls(self, node: NodeConn) -> tuple[TrainCall, ...]:
    calls = []
    for tc in self.db.claimed_commands(node.id, node.boot_id):
      if tc.cmd.request_id in node.active:
        continue
      full = self.db.get_command(tc.cmd.request_id, hydrate=True)
      tr = self.db.get_run(tc.cmd.run)
      if full is None or tr is None:
        continue
      cmd = full.cmd
      if cmd.op == Op.FORWARD_BACKWARD and full.uri:
        cmd = Cmd(cmd.run, cmd.entry_id, cmd.op, cmd.body, cmd.cost, cmd.stability, self.get_custom_loss(full.uri))
      calls.append(TrainCall(cmd.request_id, tc.owner[0], tr.run.spec, tc.gpus, cmd, tr.run, tc.snapshot, tc.version))
    return tuple(calls)

  def _build_plan(self, node: NodeConn, *, ack: tuple[str, ...] = (), sweep: tuple[str, ...] | None = None) -> NodePlan:
    train_calls = self._train_calls(node)
    sample_calls, want_samples = self.samples.calls_for_node(node.id, node.boot_id, node.active)
    return NodePlan(dict(node.plan.workers), train_calls, sample_calls, want_samples, node.plan.stage, sweep, ack)

  def _wake_node(self, node: NodeConn) -> None:
    if not node.gpus:
      return
    encoded = msgspec.msgpack.encode(self._build_plan(node))
    if encoded != node.last_pushed:
      node.push_ev.set()

  def poll_push(self, node_id: str, boot_id: str) -> bytes | None:
    node = self.nodes.get(node_id)
    if node is None or node.boot_id != boot_id or not node.gpus:
      return None
    node.push_ev.clear()
    encoded = msgspec.msgpack.encode(self._build_plan(node))
    if encoded == node.last_pushed:
      return None
    node.last_pushed = encoded
    return encoded

  def schedule(self) -> float | None:
    now, deadlines = time.monotonic(), []
    for tr in self.db.list_runs(live_only=True):
      rid = tr.run.id
      while (head := self.db.head_command(rid)) is not None and head.owner is None:
        op, req_id = head.cmd.op, head.cmd.request_id
        if op == Op.LOAD_WEIGHTS and self.get_checkpoint(head.uri or "") is None:
          self.finish_train(req_id, None, Reply.error(ValueError(f"no checkpoint at {head.uri}")))
        elif tr.owner is None and tr.status == RunStatus.LOST and op not in (Op.CREATE_MODEL, Op.LOAD_WEIGHTS):
          rep = (
            Reply(True, "application/json", json.dumps({"type": "delete_model", "model_id": rid}).encode())
            if op == Op.DELETE_MODEL
            else Reply.error(KeyError(f"model {rid} lost its unsaved steps when its trainer stopped; call load_state"))
          )
          self.finish_train(req_id, None, rep)
        else:
          break
        if (tr := self.db.get_run(rid)) is None or not tr.live:
          break

    for node in self.nodes.values():
      if node.draining:
        for wid in list(node.workers):
          if not self.db.claimed_commands(node.id, node.boot_id, wid) and not self.samples.worker_items(
            (wid, node.id, node.boot_id)
          ):
            self.evict_worker(node, wid)
        node.plan = NodePlan()

    if self.healthy_nodes():
      goals, stage_map, sched_dl = self.scheduler(self, now)
      deadlines.extend(sched_dl)
      for nid, node in self.healthy_nodes().items():
        node.plan = NodePlan(workers=goals.get(nid, {}), stage=stage_map.get(nid, ()))

    for node in self.nodes.values():
      self._wake_node(node)
    self.next_wake = min((d for d in deadlines if d > now), default=None)
    return self.next_wake

  # --- node liveness & level-triggered sync ---

  def live_nodes(self) -> dict[str, int]:
    self.expire_nodes()
    return {nid: n.gpus for nid, n in self.nodes.items() if n.gpus}

  def expire_node(self, nid: str, bid: str) -> None:
    if (n := self.nodes.get(nid)) is not None and n.boot_id == bid:
      del self.nodes[nid]
    self.record_event(Ev.NODE_LOST, {"node": nid})
    for tc in self.db.claimed_commands(nid, bid):
      err = Reply.error(RuntimeError(f"its trainer died, or lost ownership, during {tc.cmd.op}"))
      self.finish_train(tc.cmd.request_id, tc.owner, err, dead=True)
    with self.db:
      self.db.add_fenced(bid)
      self.db.clear_owners_on(nid, bid, lose=True)
    self.samples.reclaim(lambda it: it.owner[1:] == (nid, bid))

  def expire_nodes(self) -> bool:
    now = time.monotonic()
    stale = [(nid, n.boot_id) for nid, n in list(self.nodes.items()) if n.until <= now]
    for nid, bid in stale:
      self.expire_node(nid, bid)
    return bool(stale)

  def _drop_worker(self, node: NodeConn, wid: str, *, emit_event: bool = True) -> None:
    node.workers.pop(wid, None)
    node.plan.workers.pop(wid, None)
    owner = (wid, node.id, node.boot_id)
    for tc in self.db.claimed_commands(node.id, node.boot_id, wid):
      err = Reply.error(RuntimeError(f"its trainer died, or lost ownership, during {tc.cmd.op}"))
      self.finish_train(tc.cmd.request_id, tc.owner, err, dead=True)
    self.samples.reclaim(lambda it: it.owner == owner)
    with self.db:
      self.db.clear_owners_on(node.id, node.boot_id, wid, lose=True)
    if emit_event:
      self.record_event(Ev.UNPLACED, {"proc": wid, "node": node.id})

  def sync(self, snap: NodeSnapshot) -> NodePlan:
    self.expire_nodes()
    now = time.monotonic()
    if self.db.is_fenced(snap.boot_id):
      return NodePlan(reset=True)
    node = self.nodes.get(snap.node)
    if node is not None and node.boot_id != snap.boot_id:
      self.expire_node(node.id, node.boot_id)
      node = None
    was_up = bool(node and node.gpus)
    if node is None:
      node = self.nodes[snap.node] = NodeConn(snap.node, snap.boot_id, snap.gpus, snap.gpu_mib)
    if not was_up and snap.gpus:
      self.record_event(Ev.NODE_UP, {"node": snap.node, "gpus": snap.gpus, "memory": snap.gpu_mib * 2**20})

    prev_workers = set(node.workers)
    rep_workers = {w.id: w for w in snap.workers}
    rep_staged = set(snap.staged)
    lost_stage = bool(node.staged - rep_staged)
    node.gpus = snap.gpus or node.gpus
    node.gpu_mib = snap.gpu_mib or node.gpu_mib
    node.until = now + LEASE_MS / 1000
    node.lag, node.draining = snap.lag, snap.draining
    node.workers, node.staged, node.active = rep_workers, rep_staged, set(snap.active)
    if not was_up:
      # Recover existing ownership before treating absence from a plan as eviction.
      owned = self.db.owned_runs(node.id, node.boot_id)
      node.plan = NodePlan(
        workers={
          wid: WorkerGoal(w.spec, w.gpus, tuple(tr.run.id for tr in owned if tr.owner[0] == wid))
          for wid, w in rep_workers.items()
        }
      )

    ack: list[str] = []
    for s in snap.saved:
      with self.db:
        self.db.commit_snapshot(s.run_id, (s.worker, node.id, node.boot_id), s.version)
      ack.append(f"save:{s.worker}:{s.run_id}")

    on_done_cb = getattr(self.scheduler, "on_done", None)
    for d in (*snap.train_done, *snap.sample_done):
      owner = (d.worker, node.id, node.boot_id)
      is_train = isinstance(d, TrainDone)
      dead = d.dead or (is_train and not d.ok)
      rep = d.reply or Reply.error(RuntimeError("train failed" if is_train else "sample failed"))
      if is_train:
        eff = d.effect or Effect()
        accepted = self.finish_train(
          d.req_id, owner, rep, d.charge, mutated=eff.mutated, checkpoint=eff.checkpoint, dead=dead, loaded=eff.loaded
        )
      elif (d.dead or not d.ok) and d.reply is None:
        accepted = bool(
          self.samples.reclaim(
            lambda it, d=d, owner=owner: (it.cmd.request_id, it.owner, it.attempt) == (d.req_id, owner, d.attempt)
          )
        )
      else:
        accepted = self.finish_sample(d.req_id, owner, rep, d.charge, d.attempt)
      if dead and (accepted or d.worker not in rep_workers):
        self._drop_worker(node, d.worker, emit_event=(d.worker in prev_workers or d.pid is not None))
        prev_workers.discard(d.worker)
      elif accepted and on_done_cb:
        on_done_cb(
          node.id,
          d.worker,
          is_train=is_train,
          gpu_ms=d.charge.gpu_ms if d.charge else 0.0,
          duration_s=d.duration_s,
          now=now,
        )
      ack.append(d.req_id)

    on_park_cb = getattr(self.scheduler, "on_park", None)
    for wid, dur in snap.parked:
      if on_park_cb:
        on_park_cb(node.id, wid, dur)
      ack.append(f"park:{wid}")

    for wid in sorted(prev_workers - rep_workers.keys()):
      self._drop_worker(node, wid, emit_event=True)

    if not was_up or snap.draining or lost_stage:
      self.samples.reclaim(
        lambda it: (
          it.owner[1:] == (node.id, node.boot_id)
          and it.cmd.request_id not in node.active
          and (node.draining or (it.version is not None and it.version not in node.staged))
        )
      )

    self.schedule()
    sweep: tuple[str, ...] | None = None
    if snap.want_sweep and not node.draining and now >= self.sweep_due:
      self.sweep_due, sweep = now + SWEEP_S, tuple(self.live_versions())
    plan = self._build_plan(node, ack=tuple(ack), sweep=sweep)
    node.last_pushed = msgspec.msgpack.encode(self._build_plan(node))
    node.push_ev.clear()
    return plan

  # --- maintenance & inspection ---

  def maintain(self) -> None:
    changed, now, mono = self.expire_nodes(), time.time(), time.monotonic()
    for sid in self.db.expired_active_sessions(now - SESSION_GRACE):
      self.end_session(sid)
    self.advance_lag()
    if mono >= self.gc_due:
      with self.db:
        self.db.gc(now, SESSION_TTL)
      live_s = self.db.session_ids()
      self.samples.gc(now, SESSION_TTL, live_s)
      self.db.vacuum(256)
      self.gc_due = mono + GC_S
    if changed or (self.next_wake is not None and mono >= self.next_wake):
      self.schedule()

  def workers_of(self, run_id: str) -> list[str]:
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      if not ep.live:
        return []
      return sorted(
        wid for n in self.nodes.values() if n.gpus for wid, g in n.plan.workers.items() if g.spec == ep.run.spec
      )
    tr = self.db.get_run(run_id)
    return [tr.owner[0]] if (tr is not None and tr.live and tr.owner) else []

  def snapshot_scheduling(self) -> dict:
    self.expire_nodes()
    up = {nid: n for nid, n in sorted(self.nodes.items()) if n.gpus}
    procs = {}
    for nid, n in up.items():
      for wid, g in sorted(n.plan.workers.items()):
        w = n.workers.get(wid)
        gpus = w.gpus if w else ()
        procs[wid] = {
          "spec": asdict(g.spec),
          "node": nid,
          **({"pid": w.pid} if w and w.pid else {}),
          **({"gpus": list(gpus)} if gpus else {}),
        }
    tr_list = self.db.list_runs(live_only=True)
    q_counts = self.db.queue_counts()
    home = {tr.run.id: tr.owner[0] for tr in tr_list if tr.owner and tr.owner[0] in procs}
    jobs = {tr.run.id: {"spec": asdict(tr.run.spec), "backlog": q_counts.get(tr.run.id, 0)} for tr in tr_list} | {
      r: {"spec": asdict(ep.run.spec), "backlog": len(ep.queue)}
      for r, ep in sorted(self.samples.endpoints.items())
      if ep.live
    }
    service, lag, seen, weights = self.db.load_accounts()
    state = {
      "procs": procs,
      "home": home,
      "jobs": jobs,
      "lag": lag,
      "seen": seen,
      "service": service,
      "weights": weights,
    }
    return {"nodes": {nid: n.gpus for nid, n in up.items()}, "state": state}


__all__ = [
  "COUNTERS",
  "Controller",
  "NodeConn",
  "SAMPLE_QUEUE_BYTES",
  "SAMPLE_REPLY_BYTES",
  "TICK_MS",
]
