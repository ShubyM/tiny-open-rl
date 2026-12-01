"""Handle requests and node leases using SQLite and in-memory sampling sessions."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
import weakref
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace

import msgspec

from tinyrl import types
from tinyrl.control import samples
from tinyrl.control.db import COUNTERS, DB
from tinyrl.control.queue import PAYLOAD, CommandQueue, Sample
from tinyrl.control.samples import STABILITY_BYTES, STABILITY_TTL, SamplingSession, flight_status
from tinyrl.control.scheduler import SchedulerState, schedule, service_budget
from tinyrl.helpers import LEASE_MS, SWEEP_S, getenv
from tinyrl.types import (
  Completion,
  DetachRun,
  DisplacedError,
  Ev,
  Event,
  FencedError,
  NodePlan,
  NodeStatus,
  Op,
  Release,
  Reply,
  Residency,
  Role,
  Run,
  boot_epoch,
  entry_sort_key,
  parse_uri,
)

SESSION_GRACE, GC_S, TICK_MS = getenv("SESSION_GRACE", 60), 10, getenv("TICK_MS", 100)
REPLY_TTL, READ_REPLY_TTL, SESSION_TTL = getenv("REPLY_TTL", 3600), 60, getenv("SESSION_TTL", 7 * 24 * 3600)


@dataclass
class Node:
  boot_id: str
  until: float
  status: NodeStatus


class Controller:
  def __init__(self, path=None, *, scheduler=None):
    self.db = DB(getenv("TINYRL_DB", "/tmp/tinyrl.db") if path is None else path)
    self.queue = CommandQueue(self.db)
    until = time.monotonic() + LEASE_MS / 1000
    self.nodes = {n: Node(boot, until, NodeStatus(0)) for n, boot in self.db.sql("SELECT id,boot FROM live_nodes")}
    self.schedule = scheduler or schedule
    self.events, self.waiters = deque(maxlen=100_000), weakref.WeakValueDictionary()
    self.peer_version = self.db.one("PRAGMA data_version")[0]
    self.plan_due = self.gc_due = self.sweep_due = 0.0
    self.seq = self.db.one("SELECT coalesce(max(seq),0) FROM sqlite_sequence WHERE name='commands'")[0]

  async def aclose(self):
    if self.db:
      self.db.close()
      self.db = None

  def record(self, rid):
    return self.queue.sampling_sessions.get(rid) or self.db.one(
      "SELECT *,0 AS sample FROM training_runs WHERE id=?", (rid,)
    )

  def model(self, rid):
    return r.model if (r := self.record(rid)) else None

  def is_sampler(self, rid, req_id=""):
    return bool(r.sample) if (r := self.record(rid)) else req_id.startswith("samp-")

  def insert_model(self, u, created=None, status="fresh"):
    if u.role == Role.SAMPLER:
      self.queue.sampling_sessions.setdefault(u.id, SamplingSession(u, created or time.time()))
      return
    self.db.add_trainer(u, created, status)

  def create_run(self, run):
    with self.db:
      self.insert_model(run)
    self._created(run)

  def join_sampling_session(self, rid):
    if s := self.queue.sampling_sessions.get(rid):
      s.clients += 1
      return s.clients
    return 1

  def get_run(self, rid):
    if r := self.record(rid):
      head = None if r.sample or r.owner else self.queue.head(rid)
      owner = r.owner or (head.owner if head else None)
      fields = {"created": r.created, "status": r.status} | (r.counters)
      if owner:
        fields["owner"] = list(owner)
      if r.snapshot:
        fields["snapshot"] = r.snapshot
      return asdict(r.model) | fields

  def get_session(self, sid):
    sampler_ids = (rid for rid, s in self.queue.sampling_sessions.items() if s.model.session == sid)
    return self.db.get_session(sid, sampler_ids)

  def live_versions(self):
    sampler_versions = (version for s in self.queue.sampling_sessions.values() for version in s.streams if version)
    return self.db.live_versions(sampler_versions)

  def end_session(self, sid):
    train = False
    with self.db:
      for (rid,) in list(
        self.db.sql("SELECT id FROM training_runs WHERE session_id=? AND status!='deleted' ORDER BY id", (sid,))
      ):
        train |= bool(self.submit_command(rid, Op.DELETE_MODEL, b"{}"))
      self.db.sql(
        "UPDATE sessions SET seen=CASE WHEN ? THEN ? ELSE seen END,active=? WHERE id=?",
        (train, time.time(), train, sid),
      )
    for rid, session in self.queue.sampling_sessions.items():
      if not session.deleted_at and session.model.session == sid:
        self.delete_run(rid)

  def create_custom_loss(self, session_id, seq_id, spec):
    types.validate_custom_loss(spec)
    loss = f"{session_id}-loss-{seq_id}"
    req = f"{loss}/0-0"
    with self.db:
      self.db.sql(
        "INSERT OR IGNORE INTO custom_losses VALUES(?,?,?)",
        (loss, session_id, msgspec.msgpack.encode(spec | dict(session_id=session_id, loss_id=loss))),
      )
      self.put_reply(
        req, Reply(True, "application/json", msgspec.json.encode(dict(type="create_custom_loss", loss_id=loss)))
      )
    return req, loss

  def get_custom_loss(self, loss):
    return (
      msgspec.msgpack.decode(row[0])
      if (row := self.db.one("SELECT data FROM custom_losses WHERE id=?", (loss,)))
      else None
    )

  def put_reply(self, key, reply):
    self.db.sql(
      "INSERT INTO replies VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET expires=excluded.expires",
      (key, time.time() + REPLY_TTL, msgspec.msgpack.encode(reply)),
    )

  def seen_request(self, rid, seq):
    if seq is None:
      return None
    if session := self.queue.sampling_sessions.get(rid):
      hit = session.seen.get(seq)
      return hit[0] if hit and hit[1] > time.time() else None
    hit = self.db.one("SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (rid, seq, time.time()))
    return hit[0] if hit else None

  def submit_command(self, target, op, body, seq_id=None, cost=1, uri=None, stability_refs=None, *, sampler=None):
    model = target if isinstance(target, Run) else None
    rid = model.id if model else target
    volatile = model.role == Role.SAMPLER if model else rid in self.queue.sampling_sessions
    with contextlib.nullcontext() if volatile else self.db:
      if existing := self.seen_request(rid, seq_id):
        return existing
      row = self.record(rid)
      if row and row.sample != volatile:
        raise ValueError(f"conflicting roles for run {rid}")
      if (not row and not model) or (row and row.status == "deleted"):
        return None
      if not volatile:
        self.seq = max(
          self.seq, self.db.one("SELECT coalesce(max(seq),0) FROM sqlite_sequence WHERE name='commands'")[0]
        )
      self.seq += 1
      entry = f"{time.time_ns() // 1_000_000}-{self.seq}"
      req, payload = f"{rid}/{entry}", msgspec.json.encode(body) if isinstance(body, dict) else body
      expires = time.time() + SESSION_TTL
      if volatile:
        session = row or SamplingSession(model, time.time())
        path = session.model.model_path
        checkpoint = self.db.get_checkpoint(path) if path else None
        expected = session.model.base, session.model.spec.lora
        incompatible = checkpoint and checkpoint.sampling_model(*expected) != expected
        value = Sample(
          rid, entry, payload, cost, checkpoint.version if checkpoint else None, max(0, seq_id or 0) // 1_000_000_000
        )
        if self.queue.queued_bytes + len(payload) > samples.SAMPLE_QUEUE_BYTES:
          raise samples.QueueFullError("sampling queue memory limit reached")
        self.queue.sampling_sessions[rid] = session
        session.calls[req] = session.streams[value.version][req] = value
        self.queue.queued_bytes += len(payload)
        if seq_id is not None:
          session.seen[seq_id] = (req, expires)
        if path and not checkpoint:
          self.complete_command(req, None, Completion(Reply.error(ValueError(f"no checkpoint at {path}"))))
        elif incompatible:
          error = ValueError(f"checkpoint {path} changed base model or adapter type. Create a new sampling session.")
          self.complete_command(req, None, Completion(Reply.error(error)))
      else:
        if not row:
          self.insert_model(model)
        pins = self.db.read_stability(stability_refs, time.time()) if stability_refs else None
        saved_pins = msgspec.msgpack.encode(pins) if pins else None
        self.db.sql(
          "INSERT INTO commands(seq,id,run_id,op,cost,uri,body,stab) VALUES(?,?,?,?,?,?,?,?)",
          (self.seq, req, rid, Op(op), cost, uri, payload, saved_pins),
        )
        if seq_id is not None:
          self.db.sql("INSERT OR REPLACE INTO dedup VALUES(?,?,?,?)", (rid, seq_id, req, expires))
    if not row:
      self._created(model)
    if sampler:
      self.insert_model(sampler)
      self._created(sampler)
    self.notify()
    return req

  def cancel_request(self, req):
    with contextlib.nullcontext() if req.partition("/")[0] in self.queue.sampling_sessions else self.db:
      if not (c := self.queue.get(req)):
        return False
      error = Reply.error(RuntimeError(f"request {req} was cancelled"))
      if c.owner and not c.sample:
        # Publish cancellation now and retain the in-flight command until the trainer reports its state.
        self.put_reply(req, error)
        self.notify(req)
      else:
        self.complete_command(req, c.owner, Completion(error, attempt=c.attempt))
    self.notify()
    return True

  async def retrieve_futures(self, sid, clone=0, prev_cursor=0, timeout=30, retrieved_request_ids=()):
    self.queue.sample_replies.discard(retrieved_request_ids)
    key = (sid, clone)

    def read():
      return s.completions(clone, prev_cursor) if (s := self.queue.sampling_sessions.get(sid)) else None

    return await self._wait(key, read, timeout) or ([], prev_cursor)

  def queue_state(self, req):
    if (
      (c := self.queue.get(req))
      and (r := self.record(c.run))
      and r.status != "deleted"
      and max(self.available_gpus().values(), default=0) < r.model.gpus
    ):
      return "paused_capacity"
    return "active"

  def queued_and_in_flight(self, rid):
    if not (r := self.record(rid)) or r.status == "deleted":
      return {"live": False}
    if r.sample:
      held = [(c.id, c.owner[0], c.claimed_at) for c in self.queue.claimed_samples.values() if c.run == rid]
      return flight_status(r.depth, held, time.time())
    n = self.db.one("SELECT count(*) FROM commands WHERE run_id=?", (rid,))[0]
    held = self.db.sql(
      "SELECT id,owner_wid,claimed_at FROM commands WHERE run_id=? AND owner_wid IS NOT NULL ORDER BY seq", (rid,)
    )
    return flight_status(n, held, time.time())

  def delete_run(self, rid, owned=False):
    with self.db:
      if not (r := self.record(rid)):
        return
      if owned:
        self.db.sql("DELETE FROM checkpoints WHERE run_id=? AND owned", (rid,))
      if not r.sample:
        self.set_source("deleted", "id=?", (rid,))
        error = msgspec.msgpack.encode(Reply.error(RuntimeError(f"run {rid} was deleted")))
        self.db.sql(
          """INSERT INTO replies SELECT id,?,? FROM commands WHERE run_id=?
          ON CONFLICT(id) DO UPDATE SET expires=excluded.expires""",
          (time.time() + REPLY_TTL, error, rid),
        )
        for (req,) in self.db.sql("DELETE FROM commands WHERE run_id=? RETURNING id", (rid,)):
          self.notify(req)
    if r.sample:
      r.deleted_at = time.time()
      r.receipts.clear()
      r.seen.clear()
      for c in list(r.calls.values()):
        self.queue.remove_sample(c)
        self.notify(c.id)
    self.record_event(Ev.RUN_DELETED, {"run": rid})
    self.notify()

  def account(self, rid):
    return self.model(rid).billing_account(self.model)

  @property
  def service(self):
    return dict(self.db.sql("SELECT id,service FROM accounts"))

  def start_demand(self, runs):
    """A newly backlogged run starts at its least-served peer's clock."""
    cohorts = defaultdict(list)
    for run in runs:
      if run.depth:
        cohorts[run.account, run.spec].append(run)
    for peers in cohorts.values():
      floor = min((run.fair_ms for run in peers if run.fair_ms is not None), default=0)
      for run in peers:
        if run.fair_ms is None:
          run.fair_ms = floor
          if run.row.sample:
            run.row.fair_ms = floor
          else:
            self.db.sql("UPDATE training_runs SET fair_ms=? WHERE id=? AND fair_ms IS NULL", (floor, run.model.id))

  def rejection(self, c):
    if c.op == Op.LOAD_WEIGHTS:
      if c.source_version is None or c.source_expires is not None and c.source_expires <= time.time():
        try:
          parse_uri(c.uri or "")
        except ValueError as err:
          return Reply.error(err)
        return Reply.error(ValueError(f"no checkpoint at {c.uri}"))
    elif c.run_status == "lost" and c.op != Op.CREATE_MODEL:
      if c.op == Op.DELETE_MODEL:
        return Reply(True, "application/json", msgspec.json.encode(dict(type=c.op, model_id=c.run)))
      return Reply.error(KeyError(f"model {c.run} lost its unsaved steps when its trainer stopped; call load_state"))

  def _reject_heads(self):
    with self.db:
      candidates = self.db.sql("SELECT * FROM ready_trainers WHERE run_status='lost' OR op='load_weights'").fetchall()
      for c in candidates:
        while c and not c.owner and (reply := self.rejection(c)):
          self.complete_command(c.id, None, Completion(reply))
          c = self.queue.head(c.run)

  def reserve(self, c, owner, block):
    if c.sample:
      if c.owner or self.queue.get(c.id) is not c:
        return None
      c.owner, c.block, c.claimed_at = owner, block, time.time()
      self.queue.claimed_samples[c.id] = c
      return c
    with self.db:
      head = self.queue.head(c.run)
      if not head or head.id != c.id or head.owner:
        return None
      run = self.record(c.run)
      if run.owner not in (None, owner) or any(s.owner == owner for s in self.queue.claimed_samples.values()):
        return None
      if reply := self.rejection(head):
        self.complete_command(c.id, None, Completion(reply))
        return None
      if self.queue.worker_has_training_command(owner):
        return None
      version = head.source_version
      if c.op in (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_EXTERNAL, Op.SAVE_WEIGHTS_FOR_SAMPLER):
        version = uuid.uuid4().hex
      snapshot = None if c.op == Op.LOAD_WEIGHTS else head.saved
      return self.db.one(
        f"""UPDATE commands SET owner_wid=?,owner_node=?,owner_boot=?,gpus=?,claimed_at=?,snapshot=?,version=?
        WHERE id=? AND owner_wid IS NULL RETURNING {PAYLOAD},0 AS sample""",
        (*owner, ",".join(map(str, block)), time.time(), snapshot, version, c.id),
      )

  def claim(self, c, owner, block):
    claimed = self.reserve(c, owner, block)
    return self.queue.work(claimed, None if c.sample else self.model(c.run)) if claimed else None

  def complete_command(self, key, owner, result):
    with self.db:
      session = self.queue.sampling_sessions.get(key.partition("/")[0])
      if session is None:
        c = self.queue.delete_claimed_training_command(key, owner, result.attempt)
      else:
        c = self.queue.claimed_sample(session, key, owner, result.attempt)
      if c is None:
        return False
      charge, reply = result.charge, result.reply
      if c.sample and reply.stability:
        self.db.record_stability(reply.stability, time.time() + STABILITY_TTL, STABILITY_BYTES)
      gpu = charge.gpu_ms if charge else 0
      delta = dict(
        cmds=int(charge is not None),
        failed=int(not reply.ok),
        steps=int(reply.ok and c.op == Op.OPTIM_STEP),
        tokens=c.cost if charge and reply.ok else 0,
        busy_ms=charge.busy_ms if charge else 0,
        wait_ms=max(0, charge.started_ms - entry_sort_key(c.entry_id)[0]) if charge else 0,
      )
      if not c.sample:
        self.put_reply(c.id, reply)
        changes = ",".join(f"{k}={k}+:{k}" for k in COUNTERS)
        self.db.sql(
          f"UPDATE training_runs SET {changes},fair_ms=CASE WHEN EXISTS(SELECT 1 FROM commands WHERE run_id=:run) THEN fair_ms+:gpu END WHERE id=:run",
          delta | dict(gpu=gpu, run=c.run),
        )
      if gpu:
        self.db.sql(
          "INSERT INTO accounts(id,service) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET service=service+excluded.service",
          (self.account(c.run), gpu),
        )
      if not c.sample:
        if result.checkpoint and reply.ok:
          self.db.put_checkpoint(result.checkpoint, self.model(c.run))
        if c.op == Op.DELETE_MODEL and reply.ok:
          self.delete_run(c.run, True)
        elif result.residency and result.residency.revision == key and owner:
          self.set_source("live", "id=?", (c.run,), owner=owner, revision=key)
        if result.dead and owner:
          self.lose_trainers(owner[1], owner[2], [owner[0]])
    if session is not None:
      self.queue.remove_sample(c)
      for k, n in delta.items():
        session.counters[k] += n
      session.fair_ms = session.fair_ms + gpu if session.depth and session.fair_ms is not None else None
      self.queue.sample_replies.publish(session, c, reply, REPLY_TTL)
      self.notify((c.run, c.clone))
    self.notify(key)
    self.notify()
    return True

  def set_source(self, state, where, args, *, owner=(None, None, None), revision=None, snapshot=None):
    self.db.sql(
      f"""UPDATE training_runs SET status=?,snapshot=?,revision=?,owner_wid=?,owner_node=?,owner_boot=?,
      deleted_at=coalesce(?,deleted_at) WHERE {where}""",
      (state, snapshot, revision, *owner, time.time() if state == "deleted" else None, *args),
    )

  def lose_trainers(self, node, boot, workers=None):
    where, args = "owner_node=? AND owner_boot=?", (node, boot)
    if workers is not None:
      where += " AND owner_wid IN (SELECT value FROM json_each(?))"
      args += (json.dumps(list(workers)),)
    with self.db:
      for c in self.db.sql("SELECT * FROM pending WHERE " + where, args).fetchall():
        error = Reply.error(RuntimeError(f"its trainer died, or lost ownership, during {c.op}"))
        self.complete_command(c.id, c.owner, Completion(error))
      self.set_source("lost", "status='live' AND " + where, args)

  def detach(self, node, boot, wid, rid, snapshot=None, *, revision=None):
    with self.node_command(node, boot), self.db:
      if not (r := self.record(rid)):
        return False
      if self.db.one(
        "SELECT 1 FROM commands WHERE run_id=? AND owner_wid=? AND owner_node=? AND owner_boot=?",
        (rid, wid, node, boot),
      ):
        return None
      if r.status != "live":
        return bool(snapshot and r.snapshot == snapshot)
      if r.owner != (wid, node, boot):
        return False
      if r.revision and revision != r.revision:
        return None
      self.set_source("saved" if snapshot else "lost", "id=?", (rid,), snapshot=snapshot)
    self.notify()
    return True

  def notify(self, req_id=None) -> None:
    if ev := self.waiters.pop(req_id, None):
      ev.set()

  def record_event(self, kind: Ev, body: dict) -> Event:
    self.seq += 1
    self.events.append(ev := Event(f"{int((now := time.time()) * 1000)}-{self.seq}", now, str(Ev(kind)), body))
    self.plan_due = 0.0 if kind in (Ev.RUN_CREATED, Ev.RUN_DELETED, Ev.NODE_UP, Ev.NODE_LOST) else self.plan_due
    return ev

  def read_events(self, after: str = "0-0", count: int = 10_000) -> list[Event]:
    cut = entry_sort_key(after)
    return [ev for ev in self.events if entry_sort_key(ev.id) > cut][:count]

  def _created(self, run):
    info = {k: getattr(run, k) for k in ("role", "base", "rank", "exclusive", "train_run", "gpus")}
    self.record_event(Ev.RUN_CREATED, {"run": run.id} | info)
    self.notify()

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
      req_id, lambda: self.queue.read_reply(req_id, sample, min(REPLY_TTL, READ_REPLY_TTL)), timeout
    )

  def state(self):
    return SchedulerState(self)

  def available_gpus(self):
    return {n: h.status.gpus for n, h in self.nodes.items() if h.status.gpus and not h.status.draining}

  def live_nodes(self) -> dict[str, int]:
    self.expire_nodes()
    return {nid: n.status.gpus for nid, n in self.nodes.items() if n.status.gpus}

  def node_status(self) -> dict[str, NodeStatus]:
    self.expire_nodes()
    return {nid: n.status for nid, n in self.nodes.items() if n.status.gpus}

  def expire_node(self, node_id: str, boot_id: str) -> None:
    with self.db:
      self.db.sql("DELETE FROM live_nodes WHERE id=? AND boot=?", (node_id, boot_id))
      self.db.sql("INSERT OR IGNORE INTO fenced(boot_id) VALUES(?)", (msgspec.msgpack.encode((node_id, boot_id)),))
      self.lose_trainers(node_id, boot_id)
    if (cur := self.nodes.get(node_id)) and cur.boot_id == boot_id:
      for wid in cur.status.workers:
        self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.node_lost"})
      del self.nodes[node_id]
    self.queue.reclaim(node_id, boot_id)
    self.record_event(Ev.NODE_LOST, {"node": node_id})
    self.notify()

  def expire_nodes(self) -> None:
    now = time.monotonic()
    for n, state in list(self.nodes.items()):
      if state.until <= now:
        self.expire_node(n, state.boot_id)

  def dispatch(self, node: str, boot: str, st: NodeStatus) -> NodePlan:
    staged = set(st.staged)
    holding = {rid for w in st.workers.values() for rid in w.holding}
    # An unstarted sample may lose its staged checkpoint between pulls. A new attempt fences a delayed receipt.
    self.queue.reclaim(node, boot, holding, staged, st.draining)
    cancel = tuple(
      (wid, rid, attempt)
      for wid, w in st.workers.items()
      if isinstance(w.holding, dict)
      for rid, attempt in w.holding.items()
      if (entry := self.queue.get(rid)) is None or (entry.owner, entry.attempt) != ((wid, node, boot), attempt)
    )
    if st.draining:
      return NodePlan(release={wid: Release.STOP for wid in st.workers}, cancel=cancel)
    plan = self.schedule(self, node)
    return replace(plan, cancel=cancel) if cancel else plan

  def observe(self, node, boot_id, st, previous):
    now = time.monotonic()
    if st.completed:
      for wid, rid, result in st.completed:
        self.complete_command(rid, (wid, node, boot_id), result)
      st = replace(st, completed=())  # Inventory never retains response bodies after acknowledgement.
    commits = {}
    for wid, worker in st.workers.items():
      rid = worker.offering
      if rid and (image := worker.loaded.get(rid)):
        if self.detach(node, boot_id, wid, rid, image.snapshot, revision=image.revision) is not None:
          commits[wid] = DetachRun(rid, discard=image)
    with self.db:
      # A first delivery can be retried without a reported process. A vanished
      # trainer or its last dirty revision cannot be recreated from initial weights.
      expected = set(previous.status.workers) if previous else set()
      expected.update(
        w
        for (w,) in self.db.sql(
          "SELECT owner_wid FROM training_runs WHERE status='live' AND owner_node=? AND owner_boot=?", (node, boot_id)
        )
      )
      if missing := expected - st.workers.keys():
        self.lose_trainers(node, boot_id, missing)
        for wid in sorted(missing):
          self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.emptied"})
      self.nodes[node] = Node(boot_id, now + LEASE_MS / 1000, st)
      if not previous or not previous.status.gpus:
        self.record_event(Ev.NODE_UP, {"node": node, "gpus": st.gpus, "memory": 0})
      elif (st.gpus, st.draining) != (previous.status.gpus, previous.status.draining):
        self.plan_due = 0.0
      if now >= self.plan_due:
        self.reconcile()
      plan = self.dispatch(node, boot_id, st)
      plan.release.update(commits)
      if st.want_sweep and now >= self.sweep_due:
        self.sweep_due = now + SWEEP_S
        plan = replace(plan, sweep=self.live_versions())
      return plan

  async def take(self, node: str, boot_id: str, st: NodeStatus, wait_ms: int = 0) -> NodePlan:
    with self.node_command(node, boot_id, register=True) as previous:
      plan = self.observe(node, boot_id, st, previous)
    if wait_ms > 0 and not (
      plan.sweep is not None
      or st.draining
      or set(plan.stage).difference(st.staged)
      or plan.release
      or plan.grants
      or plan.cancel
    ):
      delay = wait_ms / 1000 if plan.wake_after is None else min(wait_ms / 1000, plan.wake_after)
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(self.waiters.setdefault(None, asyncio.Event()).wait(), delay)
      with self.node_command(node, boot_id) as current, self.db:
        if time.monotonic() >= self.plan_due:
          self.reconcile()
        return self.dispatch(node, boot_id, current.status)
    return plan

  def finish(self, node, boot, wid, rid, rep, ch=None, *, revision=None, **effects):
    with self.node_command(node, boot):
      return self.complete_command(
        rid, (wid, node, boot), Completion(rep, ch, residency=Residency(revision=revision), **effects)
      )

  @contextlib.contextmanager
  def node_command(self, node, boot, *, register=False):
    # A heartbeat can acknowledge several independently committed calls. Every writer it opens
    # must still belong to this epoch. The scope ends before the asynchronous long poll.
    prior = self.db.node_epoch
    current = self.nodes.get(node) if prior == (node, boot) else self.fence(node, boot, register=register)
    self.db.node_epoch = node, boot
    try:
      yield current
    finally:
      self.db.node_epoch = prior

  def fence(self, node, boot, *, register=False):
    self.expire_nodes()
    local = self.nodes.get(node)
    with self.db:
      registered = self.db.one("SELECT boot FROM live_nodes WHERE id=?", (node,))
      active = registered.boot if registered else None
      denied = self.db.one("SELECT 1 FROM fenced WHERE boot_id IN (?,?)", (boot, msgspec.msgpack.encode((node, boot))))
      # A fresh daemon may take this name. A reset only advances its original process, in restart order.
      process, generation = boot_epoch(boot)
      if active and active != boot and generation:
        incumbent, current = boot_epoch(active)
        if incumbent != process or current >= generation:
          raise DisplacedError(f"superseded process {node}/{boot}")
      if denied or (active != boot and not register):
        raise FencedError(f"fenced boot {node}/{boot}")
      for old in dict.fromkeys((active, local.boot_id if local else None)):
        if old and old != boot:
          self.expire_node(node, old)
      if active != boot:
        if generation:
          # The original startup packet may still be in transit after a disconnected first boot.
          self.db.sql("INSERT OR IGNORE INTO fenced(boot_id) VALUES(?)", (msgspec.msgpack.encode((node, process)),))
        self.db.sql("INSERT INTO live_nodes VALUES(?,?)", (node, boot))
    if local and local.boot_id == boot:
      local.until = time.monotonic() + LEASE_MS / 1000
      return local

  def reconcile(self):
    self._reject_heads()
    self.plan_due = time.monotonic() + TICK_MS / 1000
    return []

  def wake_peer_waiters(self):
    """SQLite's data version changes only when another connection commits."""
    if self.waiters and (version := self.db.one("PRAGMA data_version")[0]) != self.peer_version:
      self.peer_version = version
      keys = [key for key in self.waiters if isinstance(key, str)]
      if keys:
        for (req,) in self.db.sql(
          """SELECT id FROM replies WHERE id IN (SELECT value FROM json_each(?))
             AND (expires>? OR EXISTS(SELECT 1 FROM commands WHERE id=replies.id))""",
          (json.dumps(keys), time.time()),
        ):
          self.notify(req)
      if None in self.waiters and self.db.one("SELECT 1 FROM ready_trainers LIMIT 1"):
        self.notify()

  def maintain(self):
    self.wake_peer_waiters()
    self.expire_nodes()
    now, mono = time.time(), time.monotonic()
    for (sid,) in list(self.db.sql("SELECT id FROM sessions WHERE active AND seen<=?", (now - SESSION_GRACE,))):
      self.end_session(sid)
    with self.db:
      if self.db.one(
        "SELECT 1 FROM accounts WHERE (lag!=0 OR service!=seen OR weight!=1) AND (service!=seen OR lag>0) LIMIT 1"
      ):
        service_budget(self, SchedulerState(self, planning=True), ())
      self.db.sql("DELETE FROM checkpoints WHERE expires_at<=?", (now,))
      if mono >= self.gc_due:
        self.gc_due = mono + GC_S
        self.db.sql(
          "DELETE FROM replies WHERE expires<=? AND NOT EXISTS(SELECT 1 FROM commands WHERE commands.id=replies.id)",
          (now,),
        )
        for table in ("dedup", "stability"):
          self.db.sql(f"DELETE FROM {table} WHERE expires<=?", (now,))
        self.db.expire_transfers(now)
        cutoff = now - SESSION_TTL
        self.db.sql("DELETE FROM sessions WHERE NOT active AND seen<=?", (cutoff,))
        self.db.sql(
          "DELETE FROM training_runs WHERE 0<deleted_at AND deleted_at<=? AND session_id NOT IN (SELECT id FROM sessions)",
          (cutoff,),
        )
        self.queue.sample_replies.gc(now)
        for rid, s in list(self.queue.sampling_sessions.items()):
          s.seen = {k: v for k, v in s.seen.items() if v[1] > now}
          if 0 < s.deleted_at <= cutoff and not self.db.one("SELECT 1 FROM sessions WHERE id=?", (s.model.session,)):
            del self.queue.sampling_sessions[rid]
    return self.reconcile()
