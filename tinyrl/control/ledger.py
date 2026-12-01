"""Controller ledger: sessions, runs, checkpoints, placement loop, and fleet-wide GPU grants."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
import weakref
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from typing import Literal

import msgspec

from tinyrl import types
from tinyrl.control import scheduler
from tinyrl.control.db import DB, Table
from tinyrl.control.fairness import update_lag
from tinyrl.control.inbox import Inbox
from tinyrl.control.nodes import Node, NodeTable
from tinyrl.control.samples import STABILITY_BYTES, STABILITY_TTL
from tinyrl.control.scheduler import schedule
from tinyrl.helpers import SWEEP_S, getenv
from tinyrl.types import (
  Charge,
  Checkpoint,
  Cmd,
  Completion,
  Ev,
  Event,
  LocalWorker,
  NodePlan,
  NodeStatus,
  Op,
  Owner,
  Release,
  Reply,
  Role,
  Run,
  RunStatus,
  entry_sort_key,
  parse_uri,
)

LIVE_SECONDS, SESSION_GRACE, GC_S, TICK_MS = 30, getenv("SESSION_GRACE", 60), 10, getenv("TICK_MS", 100)
REPLY_TTL, READ_REPLY_TTL, SESSION_TTL = getenv("REPLY_TTL", 3600), 60, getenv("SESSION_TTL", 7 * 24 * 3600)
COUNTERS = ("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms")


class OnTrainer(msgspec.Struct, tag=True, frozen=True):
  owner: Owner
  revision: str | None


class InStore(msgspec.Struct, tag=True, frozen=True):
  version: str | None


@dataclass
class RunRow:
  run: Run
  created: float
  source: Literal["fresh", "lost", "deleted"] | OnTrainer | InStore = RunStatus.FRESH
  clients: int = 0
  deleted_at: float = 0.0
  fair_ms: float | None = None
  counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))

  @property
  def status(self):
    if isinstance(self.source, OnTrainer):
      return RunStatus.LIVE
    return RunStatus.SAVED if isinstance(self.source, InStore) else self.source

  @property
  def snapshot(self):
    return self.source.version if isinstance(self.source, InStore) else None

  @property
  def owner(self):
    return self.source.owner if isinstance(self.source, OnTrainer) else None

  @property
  def live(self):
    return self.source != RunStatus.DELETED


class Ledger:
  def __init__(self, path: str | None = None, *, scheduler=None):
    self.schedule = schedule if scheduler is None else scheduler
    self.db = DB(getenv("TINYRL_DB", "/tmp/tinyrl.db") if path is None else path)
    self.runs = Table(self.db, "runs", RunRow, volatile=lambda row: row.run.role == Role.SAMPLER)
    self.checkpoints = Table(self.db, "checkpoints", Checkpoint)
    self.sessions, self.meta = Table(self.db, "sessions"), Table(self.db, "meta")
    self.transfer_pins = lambda: ()
    self.losses = Table(self.db, "custom_losses")

    self.inbox = Inbox(self.db, self.losses)
    self.seq = max(self.meta.get("seq", 0), max((c.seq for c in self.inbox.pending.values()), default=0))
    self.nodes = NodeTable(
      self.meta, chain((c.owner for c in self.inbox.owned()), (r.owner for r in self.runs.values() if r.live))
    )

    self.events, self.waiters, self.work_event = deque(maxlen=100_000), weakref.WeakValueDictionary(), asyncio.Event()
    self.plan_due = self.gc_due = self.sweep_due = 0.0

  @property
  def service(self):
    return self.meta.setdefault("service", {})

  def flush(self, service=None) -> None:
    balances = self.service if service is None else service
    if balances != self.meta.get("service", {}):
      self.meta["service"] = dict(balances)
    if self.seq > self.meta.get("seq", 0):
      self.meta["seq"] = self.seq

  async def aclose(self) -> None:
    if self.db is not None:
      with self.db:
        self.flush()
      self.db.conn.close()
      self.db = None

  def notify(self, req_id: str) -> None:
    if ev := self.waiters.pop(req_id, None):
      ev.set()

  def notify_work(self) -> None:
    ev, self.work_event = self.work_event, asyncio.Event()
    ev.set()

  def record_event(self, kind: Ev, body: dict) -> Event:
    self.seq += 1
    self.events.append(ev := Event(f"{int((now := time.time()) * 1000)}-{self.seq}", now, str(Ev(kind)), body))
    self.plan_due = 0.0 if kind in (Ev.RUN_CREATED, Ev.RUN_DELETED, Ev.NODE_UP, Ev.NODE_LOST) else self.plan_due
    return ev

  def is_sampler(self, rid: str, req_id: str = "") -> bool:
    return self.runs[rid].run.role == Role.SAMPLER if rid in self.runs else req_id.startswith("samp-")

  def bill(self, row: RunRow, cmd: Cmd, reply: Reply, charge: Charge | None, service: dict[str, float]) -> None:
    c = row.counters
    c["failed"], c["steps"] = c["failed"] + (not reply.ok), c["steps"] + (reply.ok and cmd.op == Op.OPTIM_STEP)
    if charge:
      if row.fair_ms is not None:
        row.fair_ms += charge.gpu_ms
      c["cmds"], c["busy_ms"] = c["cmds"] + 1, c["busy_ms"] + charge.busy_ms
      c["wait_ms"] += max(0, charge.started_ms - entry_sort_key(cmd.entry_id)[0])
      c["tokens"] += cmd.cost if reply.ok else 0
    run = row.run
    if not run.account and run.train_run and (trainer := self.runs.get(run.train_run)):
      run = trainer.run
    if charge and charge.gpu_ms and (acct := run.account or run.session or run.id):
      service[acct] = service.get(acct, 0.0) + charge.gpu_ms

  def clear_owners(self, pred) -> None:
    for rid, row in self.runs.items():
      if row.owner and pred(row.owner):
        row.source = RunStatus.LOST
        self.runs.save(rid)

  def remove_run(self, rid: str, *, owned_ckpts: bool = False) -> None:
    if r := self.runs.get(rid):
      r.source, r.deleted_at = RunStatus.DELETED, time.time()
      self.runs.save(rid)
    for call in list(self.inbox.rows(rid)):
      key = call.cmd.request_id
      self.inbox.remove(call)
      if not call.sample and not call.cancelled:
        self.inbox.store_reply(key, Reply.error(RuntimeError(f"run {rid} was deleted")), REPLY_TTL)
      self.notify(key)
    for u in [u for u, c in self.checkpoints.items() if owned_ckpts and parse_uri(u)[0] == rid and c.owned]:
      del self.checkpoints[u]

  def fence(self, node: str, boot_id: str) -> Node | None:
    self.db.refresh()
    self.expire_nodes()
    return self.nodes.fence(node, boot_id)

  # ***** sessions, runs, commands, checkpoints *****

  async def refresh(self):
    """Refresh this gateway's read view on its event-loop thread before serving a request."""
    self.db.refresh()

  def assign_project(self, sid, project):
    with self.db:
      if (s := self.sessions.get(sid)) is None:
        return False
      self.sessions[sid] = s | {"project_id": project, "seen": time.time()}
    return True

  def heartbeat_session(
    self, sid: str, metadata: dict | None = None, *, finish: bool = False, finish_reason=None, **fields
  ) -> None:
    now = time.time()
    with self.db:
      s = self.sessions.get(sid) or (None if finish else {"created": round(now, 6), "metadata": {}, "active": True})
      if s and (not finish or s["active"]):
        patch = (
          {"seen": 0.0, "finish_reason": finish_reason or "success"}
          if finish
          else {"seen": now, "active": True, "finish_reason": None} | ({"metadata": metadata} if metadata else {})
        )
        self.sessions[sid] = s | fields | patch
    if finish:
      self.notify_work()

  def get_session(self, sid: str) -> dict | None:
    if (s := self.sessions.get(sid)) is None:
      return None
    runs = sorted(r for r, row in self.runs.items() if row.run.session == sid)
    return s | {
      "session_id": sid,
      "metadata": dict(s["metadata"]),
      "runs": runs,
      "live": time.time() - s["seen"] < LIVE_SECONDS,
      "project_id": s.get("project_id") or "default",
      "display_name": s.get("display_name"),
      "finish_reason": s.get("finish_reason"),
      "training_run_ids": [r for r in runs if not self.is_sampler(r)],
      "sampler_ids": [r for r in runs if self.is_sampler(r)],
    }

  def end_session(self, sid: str) -> None:
    live = sorted(r for r, row in self.runs.items() if row.live and row.run.session == sid)
    tr = [bool(self.submit_command(r, Op.DELETE_MODEL, b"{}")) for r in live if not self.is_sampler(r)]
    for r in live:
      if self.is_sampler(r):
        self.delete_run(r)
    if s := self.sessions.get(sid):
      with self.db:
        self.sessions[sid] = s | ({"seen": time.time()} if any(tr) else {"active": False})

  def create_run(self, run: Run) -> None:
    with self.db:
      self.runs[run.id] = RunRow(run, time.time())
    self._created(run)

  def _created(self, run):
    info = {k: getattr(run, k) for k in ("role", "base", "rank", "exclusive", "train_run", "gpus")}
    self.record_event(Ev.RUN_CREATED, {"run": run.id} | info)
    self.notify_work()

  def join_sampling_session(self, rid: str) -> int:
    if (row := self.runs.get(rid)) is None:
      return 1
    row.clients += 1
    with self.db:
      self.runs.save(rid)
    return row.clients

  def model(self, rid):
    return row.run if (row := self.runs.get(rid)) else None

  def session_metadata(self, sid):
    return self.sessions.get(sid, {}).get("metadata", {})

  def create_custom_loss(self, session_id, seq_id, spec):
    types.validate_custom_loss(spec)
    loss_id = f"{session_id}-loss-{seq_id}"
    req = f"{loss_id}/0-0"
    with self.db:
      if loss_id not in self.losses:
        self.losses[loss_id] = spec | {"session_id": session_id, "loss_id": loss_id}
      body = msgspec.json.encode({"type": "create_custom_loss", "loss_id": loss_id})
      self.inbox.store_reply(req, Reply(True, "application/json", body), REPLY_TTL)
    return req, loss_id

  def get_custom_loss(self, loss_id):
    return self.losses.get(loss_id)

  def get_run(self, rid: str) -> dict | None:
    if (r := self.runs.get(rid)) is None:
      return None
    owner = r.owner or (head.owner if (head := self.inbox.head(rid)) and not head.sample else None)
    extra = ({"owner": list(owner)} if owner else {}) | ({"snapshot": r.snapshot} if r.snapshot else {})
    return {**asdict(r.run), "created": r.created, "status": str(r.status), **extra, **r.counters}

  def delete_run(self, rid: str) -> None:
    if self.is_sampler(rid):
      self.inbox.samples.drop(rid)
    with self.db:
      self.remove_run(rid)
    self.record_event(Ev.RUN_DELETED, {"run": rid})
    self.notify_work()

  def seen_request(self, rid: str, seq_id: int | None) -> str | None:
    return self.inbox.seen_id(rid, seq_id, self.is_sampler(rid))

  def submit_command(
    self,
    target: str | Run,
    op: Op,
    body: bytes | dict,
    seq_id=None,
    cost=1,
    uri=None,
    stability_refs=None,
    *,
    sampler=None,
  ) -> str | None:
    rid = target.id if isinstance(target, Run) else target
    sample = target.role == Role.SAMPLER if isinstance(target, Run) else self.is_sampler(rid)
    with contextlib.nullcontext() if sample else self.db:
      if existing := self.seen_request(rid, seq_id):
        return existing
      row = self.runs.get(rid)
      new = row is None and isinstance(target, Run)
      if new:
        row = RunRow(target, time.time())
      if row is None or not row.live:
        return None
      if isinstance(target, Run) and target.role != row.run.role:
        raise ValueError(f"conflicting roles for run {rid}")
      self.seq = max(self.seq, self.meta.get("seq", 0)) + 1
      body = msgspec.json.encode(body) if isinstance(body, dict) else body
      cmd = Cmd(rid, f"{time.time_ns() // 1_000_000}-{self.seq}", Op(op), body, cost)
      path = row.run.model_path if sample else None
      ckpt = self.get_checkpoint(path) if path else None
      self.inbox.submit(cmd, self.seq, seq_id, SESSION_TTL, uri, stability_refs, ckpt.version if ckpt else None)
      if not sample:
        self.meta["seq"] = self.seq
      if new:
        self.runs[rid] = row
    if new:
      self._created(row.run)
    if sampler is not None:
      self.create_run(sampler)
    if sample and path and not ckpt:
      self.settle(cmd.request_id, None, Completion(Reply.error(ValueError(f"no checkpoint at {path}"))))
    self.notify_work()
    return cmd.request_id

  async def _wait(self, key, read, timeout):
    deadline = time.monotonic() + timeout
    while (value := read()) is None and (remaining := deadline - time.monotonic()) > 0:
      event = self.waiters.setdefault(key, asyncio.Event())
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(event.wait(), remaining)
    return value

  async def wait_for_reply(self, req_id: str, timeout: float) -> Reply | None:
    sample = self.is_sampler(req_id.partition("/")[0], req_id)
    return await self._wait(
      req_id, lambda: self.inbox.read_reply(req_id, sample, min(REPLY_TTL, READ_REPLY_TTL)), timeout
    )

  async def retrieve_futures(self, sid, clone=0, prev_cursor=0, timeout=30, retrieved_request_ids=()):
    self.inbox.samples.discard(retrieved_request_ids)
    key = (sid, clone)
    return await self._wait(key, lambda: self.inbox.samples.completions(key, prev_cursor), timeout) or ([], prev_cursor)

  def cancel_request(self, req_id):
    error = Reply.error(RuntimeError(f"request {req_id} was cancelled"))
    if (entry := self.inbox.pending.get(req_id)) and entry.sample:
      return self.settle(req_id, entry.owner, Completion(error, attempt=entry.attempt))
    with self.db:
      if (item := self.inbox.pending.get(req_id)) is None:
        return False
      if item.owner and not item.sample:
        if not item.cancelled:
          item.cancelled = True
          self.inbox.pending.save(req_id)
          self.inbox.store_reply(req_id, error, REPLY_TTL)
          self.notify(req_id)
      else:
        self.settle(req_id, item.owner, Completion(error, attempt=item.attempt))
    self.notify_work()
    return True

  def queue_state(self, req_id):
    rid = req_id.partition("/")[0]
    if not (row := self.runs.get(rid)) or not row.live or req_id not in self.inbox.pending:
      return "active"
    return "active" if any(n >= row.run.gpus for n in self.nodes.active_gpus().values()) else "paused_capacity"

  def queued_and_in_flight(self, rid: str) -> dict:
    if (row := self.runs.get(rid)) is None or not row.live:
      return {"live": False}
    return self.inbox.status(rid)

  def bind_weights(self, run, checkpoint):
    if run.id not in self.runs:
      self.runs[run.id] = RunRow(run, checkpoint.time, source=InStore(None))
    self.checkpoints[checkpoint.uri] = checkpoint.for_run(run)
    return checkpoint.uri

  def import_weights(self, uid, request, version, size):
    lora = request.get("lora_config") or {}
    rank = int(lora.get("rank", 16))
    run = Run(str(uuid.UUID(uid)), request["base_model"], rank, lora=lora)
    meta = {
      "optimizer": False,
      "flags": {k: bool(lora.get(k, True)) for k in ("train_unembed", "train_mlp", "train_attn")},
    }
    if project := request.get("destination_project_id"):
      meta["project_id"] = project
    c = Checkpoint(f"tinker://{run.id}/external_weights/uploaded", version, size, time.time(), meta=meta)
    with self.db:
      return self.bind_weights(run, c)

  def copy_weights(self, req, ttl):
    sid, seq = req.get("session_id"), req.get("model_seq_id")
    rid = f"{sid}-{seq}" if sid and seq is not None else str(uuid.uuid4())
    with self.db:
      if (src := self.get_checkpoint(req["source_path"])) is None:
        raise LookupError(f"no checkpoint {req['source_path']}")
      parent, kind = parse_uri(src.uri)
      origin = self.runs.get(parent)
      base, rank, lora = src.definition(origin.run if origin else None)
      run = Run(rid, base, rank or 0, sid or "", lora=lora)
      uri = f"tinker://{rid}/{kind.partition('/')[0]}/copy-{uuid.uuid4().hex[:8]}"
      project = req.get("destination_project_id")
      meta = src.meta | ({"project_id": project} if project else {})
      now = time.time()
      return self.bind_weights(run, Checkpoint(uri, src.version, src.size, now, now + ttl if ttl else None, meta=meta))

  def visible_checkpoints(self, run=None):
    now = time.time()
    return (
      c
      for c in self.checkpoints.values()
      if (c.expires_at is None or c.expires_at > now) and (run is None or c.uri.startswith(f"tinker://{run}/"))
    )

  def list_checkpoints(self, run: str | None = None) -> list[Checkpoint]:
    return sorted(
      self.visible_checkpoints(run),
      key=(lambda c: (c.time, c.uri)) if run is None else (lambda c: c.time),
      reverse=run is None,
    )

  def get_checkpoint(self, uri: str) -> Checkpoint | None:
    parse_uri(uri)
    c = self.checkpoints.get(uri)
    return c if c and (c.expires_at is None or c.expires_at > time.time()) else None

  def checkpoint_version(self, uri: str) -> str:
    if ckpt := self.get_checkpoint(uri):
      return ckpt.version
    raise ValueError(f"no checkpoint at {uri}")

  def modify_checkpoint(self, uri, update) -> bool:
    with self.db:
      if (c := self.get_checkpoint(uri)) is None:
        return False
      if update:
        self.checkpoints[uri] = update(c)
      else:
        del self.checkpoints[uri]
      return True

  def set_checkpoint_ttl(self, uri, ttl):
    return self.modify_checkpoint(uri, lambda c: replace(c, expires_at=time.time() + ttl if ttl else None))

  def delete_checkpoint(self, uri):
    return self.modify_checkpoint(uri, None)

  def live_versions(self) -> list[str]:
    with self.db:
      v = {c.version for c in self.checkpoints.values() if c.version}
      v.update(r.snapshot for r in self.runs.values() if r.live and r.snapshot)
      v.update(self.inbox.versions() | self.db.stability_versions(time.time()))
      v.update(self.transfer_pins())
      return sorted({x.partition("@")[0] for x in v})

  # ***** placement, liveness, and maintenance *****

  def rejection(self, item):
    rid, op = item.cmd.run, item.cmd.op
    if op == Op.LOAD_WEIGHTS:
      try:
        self.checkpoint_version(item.uri or "")
      except ValueError as error:
        return Reply.error(error)
    elif self.runs[rid].status == RunStatus.LOST and op != Op.CREATE_MODEL:
      if op == Op.DELETE_MODEL:
        return Reply(True, "application/json", msgspec.json.encode({"type": op, "model_id": rid}))
      return Reply.error(KeyError(f"model {rid} lost its unsaved steps when its trainer stopped; call load_state"))

  def _reject_heads(self):
    for run in tuple(self.inbox.pending.by_run):
      head = self.inbox.head(run)
      if head.sample or head.owner or (head.cmd.op != Op.LOAD_WEIGHTS and self.runs[run].status != RunStatus.LOST):
        continue
      with self.db:
        while (item := self.inbox.head(run)) and not item.owner:
          if not (reply := self.rejection(item)) or not self.settle(item.cmd.request_id, None, Completion(reply)):
            break

  def state(self) -> scheduler.State:
    jobs = {}
    for rid, r in sorted(self.runs.items()):
      if r.live:
        u = r.run
        qlen = len(self.inbox.rows(rid))
        jobs[rid] = scheduler.Job(u.spec, u.train_run, u.account or ("" if u.train_run else u.session), r.owner, qlen)
    jobs = {r: j for r, j in jobs.items() if not j.spec.train_run or j.spec.train_run in jobs}
    state = scheduler.State(nodes=self.nodes.active_gpus(), jobs=jobs, service=self.service)
    balances = self.meta.get("plan", {})
    state.lag, state.seen, state.weights = [balances.get(k, {}) for k in ("lag", "seen", "weights")]

    def slot(wid, node, spec):
      if wid not in state.procs:
        st = self.nodes[node].status if node in self.nodes else NodeStatus(0)
        state.procs[wid] = scheduler.Slot(node, wid, spec, st.workers.get(wid, LocalWorker()))
      return state.procs[wid]

    for node, n in self.nodes.items():
      for wid, view in n.status.workers.items():
        if view.spec:
          slot(wid, node, view.spec)
        for rid, receipt in view.loaded.items():
          if rid in jobs and (not self.runs[rid].snapshot or self.runs[rid].snapshot == receipt.snapshot):
            state.home[rid] = wid
    for rid, job in jobs.items():
      if job.owner:
        wid, node, _ = job.owner
        slot(wid, node, job.spec)
        state.home[rid] = wid
    for call in self.inbox.owned():
      if (rid := call.cmd.run) in jobs:
        wid, node, _ = call.owner
        slot(wid, node, jobs[rid].spec).claims.append((rid, call.block))
        if not call.sample:
          state.home[rid] = wid
    return state

  def live_nodes(self) -> dict[str, int]:
    self.expire_nodes()
    return {nid: n.status.gpus for nid, n in self.nodes.items() if n.status.gpus}

  def node_status(self) -> dict[str, NodeStatus]:
    self.expire_nodes()
    return {nid: n.status for nid, n in self.nodes.items() if n.status.gpus}

  def expire_node(self, node_id: str, boot_id: str) -> None:
    with self.db:
      self.nodes.mark_fenced(node_id, boot_id)
      self.lose_trainers(node_id, boot_id)
    if (cur := self.nodes.get(node_id)) and cur.boot_id == boot_id:
      for wid in cur.status.workers:
        self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.node_lost"})
      del self.nodes[node_id]
    self.inbox.reclaim(lambda item: item.owner[1:] == (node_id, boot_id))
    self.record_event(Ev.NODE_LOST, {"node": node_id})
    self.notify_work()

  def expire_nodes(self) -> None:
    for nid, bid in self.nodes.expired():
      self.expire_node(nid, bid)

  def reconcile(self) -> list[tuple[Ev, dict]]:
    self._reject_heads()
    self.plan_due = time.monotonic() + TICK_MS / 1000
    state = self.state()
    cap = sum(state.nodes.values())
    lag, seen = update_lag(state.lag, state.seen, state.service, cap, scheduler.demand(state, cap), state.weights)
    if (lag, seen) != (state.lag, state.seen):
      with self.db:
        self.meta["plan"] = {"lag": lag, "seen": seen, "weights": state.weights}
    return []

  def maintain(self) -> list[tuple[Ev, dict]]:
    self.expire_nodes()
    now, mono = time.time(), time.monotonic()
    for sid in [s for s, v in list(self.sessions.items()) if v["active"] and v["seen"] <= now - SESSION_GRACE]:
      self.end_session(sid)
    run_gc = mono >= self.gc_due
    with self.db:
      self.flush()
      for u in [u for u, c in self.checkpoints.items() if c.expires_at is not None and c.expires_at <= now]:
        del self.checkpoints[u]
      if run_gc:
        self.gc_due, cut = mono + GC_S, now - SESSION_TTL
        self.inbox.gc(now, self.runs)
        for s in [s for s, v in self.sessions.items() if not v["active"] and v["seen"] <= cut]:
          del self.sessions[s]
        for r in [
          r for r, row in self.runs.items() if 0 < row.deleted_at <= cut and row.run.session not in self.sessions
        ]:
          del self.runs[r]
    if run_gc:
      self.db.vacuum()
    return self.reconcile()

  def read_events(self, after: str = "0-0", count: int = 10_000) -> list[Event]:
    cut = entry_sort_key(after)
    return [ev for ev in self.events if entry_sort_key(ev.id) > cut][:count]

  def run_priorities(self, state):
    """Newly backlogged runs join compatible peers at their current minimum virtual service."""
    ready = {r: (state.account(r), job.spec) for r, job in state.jobs.items() if job.backlog}
    floors = {}
    for r, group in ready.items():
      if (v := self.runs[r].fair_ms) is not None:
        floors[group] = min(floors.get(group, v), v)
    for r, group in ready.items():
      if self.runs[r].fair_ms is None:
        self.runs[r].fair_ms = floors.get(group, 0.0)
    return {r: self.runs[r].fair_ms for r in ready}

  def dispatch(self, node: str, boot: str, st: NodeStatus) -> NodePlan:
    staged = set(st.staged)
    holding = {rid for w in st.workers.values() for rid in w.holding}
    # An unstarted sample may lose its staged checkpoint between pulls. A new attempt fences a delayed receipt.
    self.inbox.reclaim(
      lambda e: (
        e.owner[1:] == (node, boot)
        and e.cmd.request_id not in holding
        and (st.draining or (e.version is not None and e.version not in staged))
      )
    )
    cancel = tuple(
      (wid, rid, attempt)
      for wid, w in st.workers.items()
      if isinstance(w.holding, dict)
      for rid, attempt in w.holding.items()
      if (entry := self.inbox.pending.get(rid)) is None or (entry.owner, entry.attempt) != ((wid, node, boot), attempt)
    )
    if st.draining:
      return NodePlan(release={wid: Release.STOP for wid in st.workers}, cancel=cancel)
    plan = self.schedule(self, node)
    return replace(plan, cancel=cancel) if cancel else plan

  async def take(self, node: str, boot_id: str, st: NodeStatus, wait_ms: int = 0) -> NodePlan:
    now = time.monotonic()
    self.db.refresh()
    self.expire_nodes()
    self.nodes.check_fence(node, boot_id)
    if self.meta.get("live_boots", {}).get(node) != boot_id:
      previous = self.meta.get("live_boots", {}).get(node) or (cur.boot_id if (cur := self.nodes.get(node)) else None)
      if previous and previous != boot_id:
        self.expire_node(node, previous)
      with self.db:
        self.nodes.fence(node, boot_id)
        self.meta["live_boots"] = self.meta.get("live_boots", {}) | {node: boot_id}
    if st.completed:
      for wid, rid, result in st.completed:
        self.settle(rid, (wid, node, boot_id), result)
      st = replace(st, completed=())  # Inventory never retains response bodies after acknowledgement.
    retry = tuple(
      (wid, rid)
      for wid, rid, image in st.detaching
      if self.detach(node, boot_id, wid, rid, image.snapshot, revision=image.revision) is None
    )
    # A first delivery can be retried without a reported process. A vanished
    # trainer or its last dirty revision cannot be recreated from initial weights.
    expected = set(previous.status.workers) if (previous := self.nodes.get(node)) else set()
    expected.update(r.owner[0] for r in self.runs.values() if r.owner and r.owner[1:] == (node, boot_id))
    if missing := expected - st.workers.keys():
      self.lose_trainers(node, boot_id, missing)
      for wid in sorted(missing):
        self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.emptied"})
    is_new, changed = self.nodes.record(node, boot_id, st, now)
    if is_new:
      self.record_event(Ev.NODE_UP, {"node": node, "gpus": st.gpus, "memory": 0})
    elif changed:
      self.plan_due = 0.0
    if now >= self.plan_due:
      self.reconcile()
    plan = self.dispatch(node, boot_id, st)
    if retry:
      plan = replace(plan, retry_detach=retry)
    if st.want_sweep and now >= self.sweep_due:
      self.sweep_due = now + SWEEP_S
      return replace(plan, sweep=self.live_versions())
    if wait_ms > 0 and not (st.detaching or st.draining or plan.stage or plan.release or plan.grants or plan.cancel):
      delay = wait_ms / 1000 if plan.wake_after is None else min(wait_ms / 1000, plan.wake_after)
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(self.work_event.wait(), delay)
      current = self.fence(node, boot_id)
      if time.monotonic() >= self.plan_due:
        self.reconcile()
      return self.dispatch(node, boot_id, current.status)
    return plan

  def lose_trainers(self, node, boot, workers=None):
    def lost(owner):
      return owner[1:] == (node, boot) and (workers is None or owner[0] in workers)

    with self.db:
      for row in list(self.inbox.owned()):
        if not row.sample and lost(row.owner):
          err = RuntimeError(f"its trainer died, or lost ownership, during {row.cmd.op}")
          self.settle(row.cmd.request_id, row.owner, Completion(Reply.error(err), dead=True))
      self.clear_owners(lost)

  def grant_training(self, rid, owner, block):
    with self.db:
      if (current := self.inbox.head(rid)) is None or current.owner or self.inbox.held(owner):
        return []
      row, key, op = self.runs[rid], current.cmd.request_id, current.cmd.op
      if row.owner not in (None, owner):
        return []
      if reply := self.rejection(current):
        self.settle(key, None, Completion(reply))
        return []
      version = self.checkpoint_version(current.uri) if op == Op.LOAD_WEIGHTS else None
      if op in (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_FOR_SAMPLER, Op.SAVE_WEIGHTS_EXTERNAL):
        version = uuid.uuid4().hex
      snapshot = row.snapshot if op != Op.LOAD_WEIGHTS else None
      return [self.inbox.claim(current, owner, block, row.run, snapshot=snapshot, version=version)]

  def settle(self, key, owner, result: Completion):
    reply = result.reply
    with self.db:
      if (call := self.inbox.pending.get(key)) is None or (call.owner, call.attempt) != (owner, result.attempt):
        return False
      cmd = call.cmd
      row = self.runs[cmd.run]
      balances = self.service.copy()
      if call.sample:
        row = replace(row, counters=row.counters.copy())
        if reply.stability:
          self.db.record_stability(reply.stability, time.time() + STABILITY_TTL, STABILITY_BYTES)
      self.bill(row, cmd, reply, result.charge, balances)
      self.flush(balances)
      if len(self.inbox.rows(cmd.run)) == 1:
        row.fair_ms = None
      if not call.sample:
        self.inbox.remove(call)
        if not call.cancelled:
          self.inbox.store_reply(key, reply, REPLY_TTL)
        if (checkpoint := result.checkpoint) and reply.ok:
          self.checkpoints[checkpoint.uri] = checkpoint.for_run(row.run)
        if cmd.op == Op.DELETE_MODEL and reply.ok:
          self.remove_run(cmd.run, owned_ckpts=True)
        else:
          if result.revision == key:
            row.source = OnTrainer(owner, key)
          if result.dead and owner:
            self.clear_owners(lambda o: o == owner)
          self.runs.save(cmd.run)
    if call.sample:
      self.inbox.remove(call)
      self.inbox.samples.publish(call, reply, REPLY_TTL)
      self.runs[cmd.run] = row
      self.notify((cmd.run, call.clone))
    elif cmd.op == Op.DELETE_MODEL and reply.ok:
      self.record_event(Ev.RUN_DELETED, {"run": cmd.run})
    self.notify(key)
    self.notify_work()
    return True

  def finish(self, node, boot, wid, rid, rep, ch=None, **effects):
    self.fence(node, boot)
    return self.settle(rid, (wid, node, boot), Completion(rep, ch, **effects))

  def detach(
    self, node: str, boot_id: str, wid: str, rid: str, snapshot: str | None = None, *, revision: str | None = None
  ) -> bool | None:
    self.fence(node, boot_id)
    owner = (wid, node, boot_id)
    with self.db:
      if (row := self.runs.get(rid)) is None:
        return False
      if any(item.owner == owner for item in self.inbox.rows(rid)):
        return None
      if not isinstance(row.source, OnTrainer):
        return bool(snapshot and row.snapshot == snapshot)
      if row.owner != owner:
        return False
      if row.source.revision is not None and revision != row.source.revision:
        return None
      row.source = InStore(snapshot) if snapshot else RunStatus.LOST
      self.runs.save(rid)
    self.notify_work()
    return True
