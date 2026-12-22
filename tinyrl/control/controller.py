"""Handle requests and node leases using SQLite and in-memory sampling sessions."""

import asyncio
import contextlib
import json
import time
import weakref
from collections import deque
from dataclasses import asdict, dataclass, replace
from time import monotonic

import msgspec
from msgspec import msgpack

from tinyrl import types
from tinyrl.control.db import COUNTERS, DB, OWNER, UNSETTLED
from tinyrl.control.queue import EXPIRED_REPLY, CommandQueue
from tinyrl.control.samples import STABILITY_BYTES, STABILITY_TTL, SamplingSession, flight_status
from tinyrl.control.scheduler import SchedulerState, schedule, service_budget
from tinyrl.helpers import LEASE_MS, SWEEP_S, getenv
from tinyrl.types import Completion, Ev, NodePlan, NodeStatus, Op, Reply, Role, Run

SESSION_GRACE, GC_S, TICK_MS = getenv("SESSION_GRACE", 60), 10, getenv("TICK_MS", 100)
REPLY_TTL, READ_REPLY_TTL, SESSION_TTL = getenv("REPLY_TTL", 3600), 60, getenv("SESSION_TTL", 7 * 24 * 3600)


# Only a backlogged run keeps its fairness clock after the head is removed.
BILL = "INSERT INTO accounts(id,service) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET service=service+excluded.service"
SETTLE = f"""UPDATE training_runs SET {",".join(f"{k}={k}+:{k}" for k in COUNTERS)},
  fair_ms=CASE WHEN EXISTS(SELECT 1 FROM commands WHERE run_id=:run) THEN fair_ms+:gpu END WHERE id=:run"""


@dataclass
class Node:
  boot_id: str
  until: float
  status: NodeStatus


class Controller:
  def __init__(self, path=None, *, scheduler=None):
    self.db = DB(getenv("TINYRL_DB", "/tmp/tinyrl.db") if path is None else path)
    self.queue = CommandQueue(self.db)
    self.samplers = self.queue.sampling_sessions
    until = monotonic() + LEASE_MS / 1000
    self.nodes = {n: Node(boot, until, NodeStatus(0)) for n, boot in self.db.sql("SELECT id,boot FROM live_nodes")}
    self.schedule = scheduler or schedule
    self.events, self.waiters = deque(maxlen=100_000), weakref.WeakValueDictionary()
    self.peer_version = self.db.scalar("PRAGMA data_version")
    self.plan_due = self.gc_due = self.sweep_due = 0.0
    self.seq = self.queue.last_seq()

  async def aclose(self):
    if self.db:
      self.db.close()
      self.db = None

  def record(self, rid):
    return self.samplers.get(rid) or self.db.trainer(rid)

  def model(self, rid):
    return r.model if (r := self.record(rid)) else None

  def insert_model(self, run, created=None, status="fresh"):
    if run.role == Role.SAMPLER:
      self.samplers.setdefault(run.id, SamplingSession(run, created or time.time()))
    else:
      with self.db:
        self.db.add_trainer(run, created, status)

  def create_run(self, run):
    self.insert_model(run)
    self._created(run)

  def join_sampling_session(self, rid):
    if s := self.samplers.get(rid):
      s.clients += 1
      return s.clients
    return 1

  def get_run(self, rid):
    if not (row := self.record(rid)):
      return None
    info = asdict(row.model) | dict(created=row.created, status=row.status) | row.counters
    owner = row.owner
    if not owner and not row.sample and (head := self.queue.head(rid)):
      owner = head.owner
    if owner:
      info["owner"] = list(owner)
    if row.snapshot:
      info["snapshot"] = row.snapshot
    return info

  def session_samplers(self, sid):
    return (rid for rid, s in self.samplers.items() if s.model.session == sid)

  def get_session(self, sid):
    return self.db.get_session(sid, self.session_samplers(sid))

  def live_versions(self):
    return self.db.live_versions(v for s in self.samplers.values() for v in s.streams if v)

  def end_session(self, sid):
    with self.db as db:
      trainers = db.column("SELECT id FROM training_runs WHERE session_id=? AND status!='deleted' ORDER BY id", (sid,))
      for rid in trainers:
        self.submit_command(rid, Op.DELETE_MODEL, b"{}")
      # Retry expiry until deletion reaches the front of every trainer FIFO.
      # Replace the immediate-expiry marker (seen=0) so a finished session survives until its normal TTL.
      db.sql("UPDATE sessions SET active=?,seen=? WHERE id=?", (bool(trainers), time.time(), sid))
    for rid in self.session_samplers(sid):
      if not self.samplers[rid].deleted_at:
        self.delete_run(rid)

  def create_custom_loss(self, session_id, seq_id, spec):
    types.validate_custom_loss(spec)
    loss = f"{session_id}-loss-{seq_id}"
    req = f"{loss}/0-0"
    with self.db:
      self.db.sql(
        "INSERT OR IGNORE INTO custom_losses VALUES(?,?,?)",
        (loss, session_id, msgpack.encode(spec | dict(session_id=session_id, loss_id=loss))),
      )
      self.put_reply(req, Reply.json(type="create_custom_loss", loss_id=loss))
    return req, loss

  def custom_loss_owner(self, loss):
    return self.db.one("SELECT session_id FROM custom_losses WHERE id=?", (loss,))

  def put_reply(self, key, reply):
    self.db.sql(
      "INSERT INTO replies VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET expires=excluded.expires",
      (key, time.time() + REPLY_TTL, msgpack.encode(reply)),
    )

  def seen_request(self, rid, seq):
    if seq is None:
      return None
    if session := self.samplers.get(rid):
      req, expires = session.seen.get(seq, (None, 0))
      return req if expires > time.time() else None
    return self.db.scalar("SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (rid, seq, time.time()))

  def submit_command(self, target, op, body, seq_id=None, cost=1, uri=None, stability_refs=None, *, sampler=None):
    model = target if isinstance(target, Run) else None
    rid = model.id if model else target
    volatile = model.role == Role.SAMPLER if model else rid in self.samplers
    with contextlib.nullcontext() if volatile else self.db:
      if existing := self.seen_request(rid, seq_id):
        return existing
      row = self.record(rid)
      if row and row.sample != volatile:
        raise ValueError(f"conflicting roles for run {rid}")
      if (not row and not model) or (row and row.status == "deleted"):
        return None
      if not volatile:
        self.seq = max(self.seq, self.queue.last_seq())
      self.seq += 1
      entry = f"{time.time_ns() // 1_000_000}-{self.seq}"
      payload = msgspec.json.encode(body) if isinstance(body, dict) else body
      cmd = types.Cmd(rid, entry, Op.SAMPLE if volatile else Op(op), payload, cost)
      req = cmd.request_id
      expires = time.time() + SESSION_TTL
      if volatile:
        session = row or SamplingSession(model, time.time())
        if error := self.queue.add_sample(session, cmd, seq_id, expires):
          self.complete_command(req, None, Completion(Reply.error(error)))
      else:
        if not row:
          self.db.add_trainer(model)
        self.queue.add_training(cmd, self.seq, seq_id, expires, uri, stability_refs)
    if not row:
      self._created(model)
    else:
      self.notify()
    if sampler:
      self.create_run(sampler)
    return req

  def cancel_request(self, req):
    with contextlib.nullcontext() if req.partition("/")[0] in self.samplers else self.db:
      if not (c := self.queue.get(req)):
        return False
      error = Reply.error(RuntimeError(f"request {req} was cancelled"))
      if c.owner and not c.sample:
        # Publish cancellation now and retain the in-flight command until the trainer reports its state.
        self.put_reply(req, error)
        self.notify(req, None)
        return True
      return self.complete_command(req, c.owner, Completion(error, attempt=c.attempt))

  async def retrieve_futures(self, sid, clone=0, prev_cursor=0, timeout=30, retrieved_request_ids=()):
    self.queue.sample_replies.discard(retrieved_request_ids)

    def read():
      return s.completions(clone, prev_cursor) if (s := self.samplers.get(sid)) else None

    return await self._wait((sid, clone), read, timeout) or ([], prev_cursor)

  def queue_state(self, req):
    if (c := self.queue.get(req)) and (r := self.record(c.run)) and r.status != "deleted":
      if max(self.available_gpus().values(), default=0) < r.model.gpus:
        return "paused_capacity"
    return "active"

  def queued_and_in_flight(self, rid):
    counts = "SELECT depth,status,sample FROM trainers WHERE id=?"
    row = self.samplers.get(rid) or self.db.one(counts, (rid,))
    if not row or row.status == "deleted":
      return {"live": False}
    if row.sample:
      held = ((c.id, c.owner[0], c.claimed_at) for c in self.queue.claimed_samples.values() if c.run == rid)
    else:
      query = "SELECT id,owner_wid,claimed_at FROM commands WHERE run_id=? AND owner_wid IS NOT NULL ORDER BY seq"
      held = self.db.sql(query, (rid,))
    return flight_status(row.depth, held, time.time())

  def delete_run(self, rid, owned=False):
    r = None if owned else self.samplers.get(rid)
    if r is None:
      with self.db as db:
        if not (r := self.record(rid)):
          return
        if owned:
          db.sql("DELETE FROM checkpoints WHERE run_id=? AND owned", (rid,))
        if not r.sample:
          self.set_source("deleted", "id=?", (rid,))
          error = msgpack.encode(Reply.error(RuntimeError(f"run {rid} was deleted")))
          db.sql(
            """INSERT INTO replies SELECT id,?,? FROM commands WHERE run_id=?
            ON CONFLICT(id) DO UPDATE SET expires=excluded.expires""",
            (time.time() + REPLY_TTL, error, rid),
          )
          for (req,) in db.sql("DELETE FROM commands WHERE run_id=? RETURNING id", (rid,)):
            self.notify(req)
    if r.sample:
      r.deleted_at = time.time()
      r.receipts.clear()
      r.seen.clear()
      for c in list(r.calls.values()):
        self.queue.remove_sample(c)
        self.notify(c.id)
    self.record_event(Ev.RUN_DELETED, {"run": rid})

  @property
  def service(self):
    return dict(self.db.sql("SELECT id,service FROM accounts"))

  @staticmethod
  def rejection(c):
    if c.op == Op.LOAD_WEIGHTS:
      if c.source_version is not None and (c.source_expires is None or c.source_expires > time.time()):
        return None
      try:
        types.parse_uri(c.uri or "")
      except ValueError as err:
        return Reply.error(err)
      return Reply.error(ValueError(f"no checkpoint at {c.uri}"))
    if c.run_status == "lost" and c.op != Op.CREATE_MODEL:
      if c.op == Op.DELETE_MODEL:
        return Reply.json(type=c.op, model_id=c.run)
      return Reply.error(types.lost_model(c.run))

  def reconcile(self):
    """Resolve invalid FIFO heads even on a fleet with no available GPUs."""
    query = "SELECT * FROM ready_trainers WHERE run_status='lost' OR op='load_weights'"
    if rows := self.db.sql(query).fetchall():
      with self.db:
        for c in rows:
          while c and not c.owner and (reply := self.rejection(c)):
            if not self.complete_command(c.id, None, Completion(reply)):
              break
            c = self.queue.head(c.run)
    self.plan_due = monotonic() + TICK_MS / 1000
    return []

  def reserve(self, c, owner, block):
    if c.sample:
      return self.queue.reserve_sample(c, owner, block)
    with self.db:
      head = self.queue.head(c.run, owner)
      if not head or head.id != c.id:
        return None
      if reply := self.rejection(head):
        self.complete_command(c.id, None, Completion(reply))
        return None
      return self.queue.reserve_training(head, owner, block)

  def claim(self, c, owner, block):
    claimed = self.reserve(c, owner, block)
    return self.queue.work(claimed, None if c.sample else self.model(c.run)) if claimed else None

  def complete_command(self, key, owner, result):
    with self.db as db:
      c = self.queue.take_claim(key, owner, result.attempt)
      if c is None:
        return False
      charge, reply = result.charge, result.reply
      gpu = charge.gpu_ms if charge else 0
      delta = dict(
        cmds=int(charge is not None),
        failed=int(not reply.ok),
        steps=int(reply.ok and c.op == Op.OPTIM_STEP),
        tokens=c.cost if charge and reply.ok else 0,
        busy_ms=charge.busy_ms if charge else 0,
        wait_ms=max(0, charge.started_ms - types.entry_sort_key(c.entry_id)[0]) if charge else 0,
      )
      save = not c.sample and result.checkpoint and reply.ok
      model = self.model(c.run) if gpu or save else None
      if gpu:
        db.sql(BILL, (model.billing_account(self.model), gpu))
      if c.sample and reply.stability:
        db.record_stability(reply.stability, time.time() + STABILITY_TTL, STABILITY_BYTES)
      if not c.sample:
        self.put_reply(c.id, reply)
        db.sql(SETTLE, delta | dict(gpu=gpu, run=c.run))
        if save:
          db.put_checkpoint(result.checkpoint, model)
        if c.op == Op.DELETE_MODEL and reply.ok:
          self.delete_run(c.run, True)
        elif result.residency and result.residency.revision == key and owner:
          self.set_source("live", "id=?", (c.run,), owner=owner, revision=key)
        if result.dead and owner:
          self.lose_trainers(owner[1], owner[2], [owner[0]])
    if c.sample:
      self.queue.finish_sample(c, delta, gpu, reply, REPLY_TTL)
      self.notify((c.run, c.clone))
    self.notify(key, None)
    return True

  def set_source(self, state, where, args, *, owner=(None, None, None), revision=None, snapshot=None):
    self.db.sql(
      f"""UPDATE training_runs SET status=?,snapshot=?,revision=?,{OWNER}=(?,?,?),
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
      r = self.db.one(
        f"""SELECT r.*, EXISTS(SELECT 1 FROM commands WHERE run_id=r.id AND {OWNER}=(?,?,?)) AS claimed
            FROM training_runs r WHERE r.id=?""",
        (wid, node, boot, rid),
      )
      if not r:
        return False
      if r.claimed:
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

  def notify(self, *keys) -> None:
    """Wake scheduler (None), reply (ID), or batch (session, clone) waiters."""
    for key in keys or (None,):
      if ev := self.waiters.pop(key, None):
        ev.set()

  def record_event(self, kind: Ev, body: dict) -> types.Event:
    self.seq += 1
    now = time.time()
    ev = types.Event(f"{int(now * 1000)}-{self.seq}", now, str(Ev(kind)), body)
    self.events.append(ev)
    if kind in (Ev.RUN_CREATED, Ev.RUN_DELETED, Ev.NODE_UP, Ev.NODE_LOST):
      self.plan_due = 0.0
      self.notify()
    return ev

  def read_events(self, after: str = "0-0", count: int = 10_000) -> list[types.Event]:
    cut = types.entry_sort_key(after)
    return [ev for ev in self.events if types.entry_sort_key(ev.id) > cut][:count]

  def _created(self, run):
    info = {k: getattr(run, k) for k in ("role", "base", "rank", "exclusive", "train_run", "gpus")}
    self.record_event(Ev.RUN_CREATED, {"run": run.id} | info)

  async def wait_event(self, key, timeout):
    event = self.waiters.setdefault(key, asyncio.Event())
    with contextlib.suppress(TimeoutError):
      await asyncio.wait_for(event.wait(), timeout)

  async def _wait(self, key, read, timeout):
    deadline = monotonic() + timeout
    while (value := read()) is None and (remaining := deadline - monotonic()) > 0:
      await self.wait_event(key, remaining)
    return value

  async def wait_for_reply(self, req_id: str, timeout: float) -> Reply | None:
    # Only the prefix survives sampler expiry. A trainer can also have a samp- prefix.
    rid = req_id.partition("/")[0]
    sample = rid in self.samplers or (rid.startswith("samp-") and not self.db.trainer(rid))
    ttl = min(REPLY_TTL, READ_REPLY_TTL)
    return await self._wait(req_id, lambda: self.queue.read_reply(req_id, sample, ttl), timeout)

  def state(self, *, active=False):
    return SchedulerState(self, active=active)

  def available_gpus(self):
    return {n: h.status.gpus for n, h in self.nodes.items() if h.status.gpus and not h.status.draining}

  def live_nodes(self) -> dict[str, int]:
    return {nid: st.gpus for nid, st in self.node_status().items()}

  def node_status(self) -> dict[str, NodeStatus]:
    self.expire_nodes()
    return {nid: n.status for nid, n in self.nodes.items() if n.status.gpus}

  def deny_boot(self, node, boot):
    self.db.sql("INSERT OR IGNORE INTO fenced(boot_id) VALUES(?)", (msgpack.encode((node, boot)),))

  def revoke(self, node, boot):
    """Revoke durable ownership in the caller's transaction."""
    self.db.sql("DELETE FROM live_nodes WHERE id=? AND boot=?", (node, boot))
    self.deny_boot(node, boot)
    self.lose_trainers(node, boot)

  def forget(self, node, boot):
    """Release in-memory work after commit."""
    if (cur := self.nodes.get(node)) and cur.boot_id == boot:
      del self.nodes[node]
      for wid in cur.status.workers:
        self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.node_lost"})
    self.queue.reclaim(node, boot)
    self.record_event(Ev.NODE_LOST, {"node": node})

  def expire_node(self, node_id: str, boot_id: str) -> None:
    with self.db:
      self.revoke(node_id, boot_id)
    self.forget(node_id, boot_id)

  def expire_nodes(self) -> None:
    now = monotonic()
    for name, lease in list(self.nodes.items()):
      if lease.until <= now:
        self.expire_node(name, lease.boot_id)

  def dispatch(self, node: str, boot: str, st: NodeStatus) -> NodePlan:
    if monotonic() >= self.plan_due:
      self.reconcile()
    cancel = self.queue.reclaim(node, boot, st)
    if st.draining:
      return NodePlan(release=dict.fromkeys(st.workers, types.Release.STOP), cancel=cancel)
    plan = self.schedule(self, node)
    return replace(plan, cancel=cancel) if cancel else plan

  def observe(self, node, boot_id, st, lease):
    now = monotonic()
    for wid, req, result in st.completed:
      self.complete_command(req, (wid, node, boot_id), result)
    if st.completed:
      st = replace(st, completed=())  # Inventory never retains response bodies after acknowledgement.
    commits = {}
    for wid, worker in st.workers.items():
      rid = worker.offering
      if rid and (image := worker.loaded.get(rid)):
        if self.detach(node, boot_id, wid, rid, image.snapshot, revision=image.revision) is not None:
          commits[wid] = types.DetachRun(rid, discard=image)
    with self.db:
      # First deliveries can replay. Missing workers with unsaved weights cannot.
      query = "SELECT owner_wid FROM training_runs WHERE status='live' AND owner_node=? AND owner_boot=?"
      prior = lease.status
      expected = prior.workers.keys() | self.db.column(query, (node, boot_id))
      if missing := expected - st.workers.keys():
        self.lose_trainers(node, boot_id, missing)
        for wid in sorted(missing):
          self.record_event(Ev.UNPLACED, {"proc": wid, "rule": "place.emptied"})
      lease.status = st
      if not prior.gpus:
        self.record_event(Ev.NODE_UP, {"node": node, "gpus": st.gpus, "memory": 0})
      elif (st.gpus, st.draining) != (prior.gpus, prior.draining):
        self.plan_due = 0.0
      plan = self.dispatch(node, boot_id, st)
      plan.release.update(commits)
    if st.want_sweep and now >= self.sweep_due:
      self.sweep_due = now + SWEEP_S
      plan = replace(plan, sweep=self.live_versions())
    return plan

  async def take(self, node: str, boot_id: str, st: NodeStatus, wait_ms: int = 0) -> NodePlan:
    with self.node_command(node, boot_id, register=True) as lease:
      plan = self.observe(node, boot_id, st, lease)
    if wait_ms <= 0 or plan.actionable(st):
      return plan
    delay = wait_ms / 1000
    await self.wait_event(None, delay if plan.wake_after is None else min(delay, plan.wake_after))
    with self.node_command(node, boot_id) as current, self.db:
      return self.dispatch(node, boot_id, current.status)

  def finish(self, node, boot, wid, rid, rep, ch=None, *, revision=None, **effects):
    with self.node_command(node, boot):
      result = Completion(rep, ch, residency=types.Residency(revision=revision), **effects)
      return self.complete_command(rid, (wid, node, boot), result)

  @contextlib.contextmanager
  def node_command(self, node, boot, *, register=False):
    # Every receipt commits independently under the same lease. Never hold it across an await.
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
    with self.db as db:
      active, denied = db.one(
        "SELECT (SELECT boot FROM live_nodes WHERE id=?), EXISTS(SELECT 1 FROM fenced WHERE boot_id IN (?,?))",
        (node, boot, msgpack.encode((node, boot))),
      )
      # A fresh daemon may take this name. A reset only advances its original process, in restart order.
      process, generation = types.boot_epoch(boot)
      if active and active != boot and generation:
        incumbent, current = types.boot_epoch(active)
        if incumbent != process or current >= generation:
          raise types.DisplacedError(f"superseded process {node}/{boot}")
      if denied or (active != boot and not register):
        raise types.FencedError(f"fenced boot {node}/{boot}")
      retired = {active, local.boot_id if local else None} - {None, boot}
      for old in retired:
        self.revoke(node, old)
      if active != boot:
        if generation:
          # The original startup packet may still be in transit after a disconnected first boot.
          self.deny_boot(node, process)
        db.sql("INSERT INTO live_nodes VALUES(?,?)", (node, boot))
    for old in retired:
      self.forget(node, old)
    # A registered boot has no capacity until its first inventory is accepted.
    if not local or local.boot_id != boot:
      local = self.nodes[node] = Node(boot, 0, NodeStatus(0))
    local.until = monotonic() + LEASE_MS / 1000
    return local

  def wake_peer_waiters(self):
    """SQLite's data version changes only when another connection commits."""
    if self.waiters and (version := self.db.scalar("PRAGMA data_version")) != self.peer_version:
      self.peer_version = version
      keys = [key for key in self.waiters if isinstance(key, str)]
      if keys:
        query = f"SELECT id FROM replies WHERE id IN (SELECT value FROM json_each(?)) AND NOT {EXPIRED_REPLY}"
        for req in self.db.column(query, (json.dumps(keys), time.time())):
          self.notify(req)
      if None in self.waiters and self.db.one("SELECT 1 FROM ready_trainers LIMIT 1"):
        self.notify()

  def maintain(self):
    self.wake_peer_waiters()
    self.expire_nodes()
    now, mono = time.time(), monotonic()
    for sid in self.db.column("SELECT id FROM sessions WHERE active AND seen<=?", (now - SESSION_GRACE,)):
      self.end_session(sid)
    unsettled = f"SELECT 1 FROM accounts WHERE ({UNSETTLED}) AND (service!=seen OR lag>0) LIMIT 1"
    expired = "SELECT 1 FROM checkpoints WHERE expires_at<=? LIMIT 1"
    if mono >= self.gc_due or self.db.one(unsettled) or self.db.one(expired, (now,)):
      with self.db as db:
        if db.one(unsettled):
          service_budget(self, self.state(active=True), ())
        db.sql("DELETE FROM checkpoints WHERE expires_at<=?", (now,))
        if mono >= self.gc_due:
          self.gc_due = mono + GC_S
          db.sql(f"DELETE FROM replies WHERE {EXPIRED_REPLY}", (now,))
          for table in ("dedup", "stability"):
            db.sql(f"DELETE FROM {table} WHERE expires<=?", (now,))
          db.expire_transfers(now)
          cutoff = now - SESSION_TTL
          db.sql(
            "DELETE FROM custom_losses WHERE session_id IN (SELECT id FROM sessions WHERE NOT active AND seen<=?)",
            (cutoff,),
          )
          db.sql("DELETE FROM sessions WHERE NOT active AND seen<=?", (cutoff,))
          db.sql(
            "DELETE FROM training_runs WHERE 0<deleted_at AND deleted_at<=? AND session_id NOT IN (SELECT id FROM sessions)",
            (cutoff,),
          )
          self.queue.sample_replies.gc(now)
          for rid, s in list(self.samplers.items()):
            while s.seen and next(iter(s.seen.values()))[1] <= now:
              s.seen.pop(next(iter(s.seen)))
            if 0 < s.deleted_at <= cutoff and not db.one("SELECT 1 FROM sessions WHERE id=?", (s.model.session,)):
              del self.samplers[rid]
    return self.reconcile()
