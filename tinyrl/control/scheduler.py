"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from math import ceil

from tinyrl import types
from tinyrl.control.fairness import admit_samples, rank_runs, update_lag, waterfill
from tinyrl.helpers import getenv
from tinyrl.types import (
  MAX_SEQS,
  DetachRun,
  Ev,
  Grant,
  LocalWorker,
  NodePlan,
  Op,
  Release,
  Role,
  blocks,
)
from tinyrl.types import WorkerSpec as Spec

REBALANCE_MS = getenv("REBALANCE_MS", 20_000)
QUANTUM_MS, MAX_QUANTUM_MS = getenv("QUANTUM_MS", 2000), getenv("MAX_QUANTUM_MS", 15000)
CYCLE_GRACE = getenv("CYCLE_GRACE_MS", 100) / 1000
SWITCH_BUDGET = max(0.01, getenv("SWITCH_BUDGET", 0.1))


@dataclass(eq=False)
class Slot:
  node: str
  worker: str
  spec: Spec
  view: LocalWorker = field(default_factory=LocalWorker)
  claims: list = field(default_factory=list)
  block: tuple = ()  # Protected by a grant, a physical operation, or the current GPU turn.

  def occupied(self):
    return self.claims[0].block if self.claims else self.view.current

  def describe(self):
    out = {"spec": asdict(self.spec), "node": self.node}
    if self.view.pid:
      out["pid"] = self.view.pid
    if self.view.current:
      out["gpus"] = list(self.view.current)
    return out


class State:
  """A request-scoped view of live models, observed processes, and the claims their nodes still owe."""

  def __init__(self, ledger, *, planning=False):
    self.nodes = ledger.available_gpus()
    self.records = {rid: s for rid, s in ledger.inbox.sessions.items() if not s.deleted_at}
    source, args = "SELECT * FROM trainers WHERE status!='deleted'", ()
    if planning:
      needed = {r for n in ledger.nodes.values() for w in n.status.workers.values() for r in w.loaded}
      needed.update(s.model.train_run for s in self.records.values() if s.model.train_run)
      source += (
        " AND (owner_wid IS NOT NULL OR id IN (SELECT run_id FROM commands) OR id IN (SELECT value FROM json_each(?)))"
      )
      args = (json.dumps(list(needed)),)
    self.records.update((r.id, r) for r in ledger.sql(source + " ORDER BY id", args))
    runs = {k: r.model for k, r in self.records.items()}
    self.jobs = {k: u for k, u in runs.items() if not u.spec.train_run or u.spec.train_run in runs}
    self.backlog = {k: self.records[k].depth for k in self.jobs}
    self.procs, self.home = {}, {}
    account_filter = " WHERE lag!=0 OR service!=seen OR weight!=1" if planning else ""
    accounts = list(ledger.sql("SELECT id,service,lag,seen,weight FROM accounts" + account_filter))
    self.service, self.lag, self.seen, self.weights = (
      {r.id: r[k] for r in accounts if r[k] != (1 if k == "weight" else 0)}
      for k in ("service", "lag", "seen", "weight")
    )

    def account(k):
      u = runs[k]
      u = runs.get(u.train_run, u) if not u.account else u
      return u.account or u.session or u.id

    self.account = account
    for n, node in ledger.nodes.items():
      for wid, obs in node.status.workers.items():
        if obs.spec:
          self.procs[wid] = Slot(n, wid, obs.spec, obs)
        for r, receipt in obs.loaded.items():
          if r in self.jobs and (not (version := self.records[r].snapshot) or version == receipt.snapshot):
            self.home[r] = wid
    claims = ((c.run, c.owner, c) for c in ledger.inbox.owned())
    for r, owner, call in chain(((r, self.records[r].owner, None) for r in self.jobs), claims):
      if not owner or r not in self.jobs:
        continue
      wid, n, _ = owner
      if wid not in self.procs:
        node = ledger.nodes.get(n)
        view = (node.status.workers.get(wid) if node else None) or LocalWorker()
        self.procs[wid] = Slot(n, wid, self.jobs[r].spec, view)
      if call:
        self.procs[wid].claims.append(call)
      if not call or not call.sample:
        self.home[r] = wid

  def describe(self, nodes):
    procs = {wid: w.describe() for wid, w in self.procs.items() if w.node in nodes}
    return dict(
      procs=procs,
      home={r: w for r, w in self.home.items() if w in procs},
      jobs={r: {"spec": asdict(run.spec), "backlog": self.backlog[r]} for r, run in self.jobs.items()},
      lag=self.lag,
      seen=self.seen,
      service=self.service,
      weights=self.weights,
    )

  def procs_of(self, run):
    if (j := self.jobs.get(run)) and j.role == Role.SAMPLER:
      return sorted(wid for wid, p in self.procs.items() if p.spec == j.spec)
    return [p] if (p := self.home.get(run)) in self.procs else []

  def ready_lag(self, run):
    account = self.account(run)
    return self.lag.get(account, 0.0) - max(0.0, self.service.get(account, 0.0) - self.seen.get(account, 0.0))


def demand(s: State, cap: float) -> dict[str, float]:
  biggest, want = max(s.nodes.values(), default=0), {}
  for r, j in s.jobs.items():
    if s.backlog[r] > 0 and j.spec.gpus <= biggest:
      reps = min(int(cap) // j.spec.gpus, max(1, (s.backlog[r] + MAX_SEQS - 1) // MAX_SEQS)) if j.spec.elastic else 1
      a = s.account(r)
      want[a] = want.get(a, 0.0) + reps * j.spec.gpus
  return want


def projected_lag(state, slots, capacity, desired):
  reserved = Counter(state.service)
  for w in slots:
    if w.claims:
      for account, k in Counter(state.account(c.run) for c in w.claims).items():
        reserved[account] += k * w.spec.gpus * QUANTUM_MS / len(w.claims)
  projected, _ = update_lag(state.lag, state.seen, reserved, capacity, desired, state.weights)
  return lambda r: projected.get(state.account(r), 0)


class Match:
  """Assign a cluster-wide sequence of GPU turns and issue only the next physical action for each turn."""

  def __init__(self, db, node):
    self.db, self.here, self.s, self.out = db, node, State(db, planning=True), NodePlan()
    self.actors = [w for w in self.s.procs.values() if w.node in self.s.nodes]
    self.ready, self.fair = db.inbox.ready(self.s.jobs), db.run_priorities(self.s)
    self.capacity = sum(self.s.nodes.values())
    self.want = demand(self.s, self.capacity)
    self.cache = {n: set(db.nodes[n].status.staged) | {None} for n in self.s.nodes}
    self.by_spec, self.pools = defaultdict(list), defaultdict(list)
    self.used, self.wait, self.stage = set(), [], set()
    self.physical = {(w.node, g): w for w in self.actors for g in w.occupied()}
    for r, u in self.s.jobs.items():
      if u.role == Role.SAMPLER:
        self.pools[u.spec].append(r)
    for w in self.actors:
      self.by_spec[w.spec].append(w)
      w.block = self.lease(w)
    rates = waterfill(self.capacity, self.want, self.s.weights)
    trainers = [r for r, u in self.s.jobs.items() if u.role == Role.TRAINER and self.s.backlog[r]]
    peers = Counter(map(self.s.account, trainers))
    self.share = {r: rates.get(self.s.account(r), 0) / peers[self.s.account(r)] for r in trainers}
    self.load, self.floor = Counter(), {}
    for r, wid in self.s.home.items():
      if self.s.backlog.get(r) and (w := self.s.procs.get(wid)):
        self.load[w.node] += self.share.get(r, 0)
        self.floor[w.node] = min(self.floor.get(w.node, float("inf")), self.s.ready_lag(r))
    self.keep, self.limit = set(), {}
    for spec, runs in self.pools.items():
      depths = [self.s.backlog[r] for r in runs if self.s.backlog[r]]
      copies = (
        max(1, ceil(sum(depths) / types.MAX_SEQS), ceil(len(depths) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
      self.limit[spec] = copies
      self.keep.update(w.worker for w in sorted(self.by_spec[spec], key=lambda w: (w.node, w.worker))[:copies])

  def lease(self, w):
    v = w.view
    if w.claims or v.busy or w.spec.exclusive:
      return w.occupied()
    if not v.current:
      return ()
    ready = self.ready.keys() & set(self.pools.get(w.spec, v.loaded))
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and v.loaded else 0
    if grace > 0:
      self.wait.append(grace)
    if ready or grace > 0:
      quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and quantum > v.resident_s:
        self.wait.append(quantum - v.resident_s)
        return v.current
      if any(
        rc.open_grad and (not ready or r in ready and next(iter(self.ready[r].values())).op == Op.OPTIM_STEP)
        for r, rc in v.loaded.items()
      ):
        return v.current
    return ()

  def open_slot(self, node, r):
    return Slot(node, "p" + uuid.uuid4().hex, self.s.jobs[r].spec)

  def workers_for(self, r):
    spec = self.s.jobs[r].spec
    return [w for w in self.by_spec[spec] if spec.shareable or self.s.home.get(r) == w.worker or r in w.view.loaded] + [
      None
    ]

  def choices(self, r):
    spec = self.s.jobs[r].spec
    src = self.s.procs.get(self.s.home.get(r))
    owner = self.s.records[r].owner
    parent = self.s.procs.get(self.s.home.get(self.s.jobs[r].train_run))
    workers = self.workers_for(r)
    can_stay = src and any(
      not any((a := self.physical.get((src.node, g))) and a is not src and a.spec.exclusive for g in block)
      for block in blocks(self.s.nodes.get(src.node, 0), spec.gpus)
    )
    for n, capacity in self.s.nodes.items():
      if owner and n != src.node and can_stay:
        balance = round(
          (self.load[src.node] - self.share.get(r, 0)) / self.s.nodes[src.node] - self.load[n] / capacity, 6
        )
        if balance < 0 or balance == 0 and self.s.ready_lag(r) - self.floor.get(n, float("inf")) <= REBALANCE_MS:
          continue
      for block in blocks(capacity, spec.gpus):
        cards = {(n, g) for g in block}
        if cards & self.used:
          continue
        occupants = {self.physical[k] for k in cards if k in self.physical}
        usable = [
          w for w in workers if w and w.node == n and w.view.bound in ((), block) and w.occupied() in ((), block)
        ]
        w = min(usable, key=lambda w: (w is not src, w not in occupants, w.worker), default=None)
        copies = self.by_spec[spec]
        if not w and (
          None not in workers
          or spec.role == Role.SAMPLER
          and len(copies) >= self.limit[spec]
          and (spec.exclusive or any(not self.cache[c.node].isdisjoint(self.ready[r]) for c in copies))
        ):
          continue
        others = occupants - {w}
        if any(o.spec.exclusive for o in others) or owner and src.spec.exclusive and w is not src:
          continue
        busy = any(o.block for o in others) or bool(
          w
          and (
            w.view.busy
            or any(c.id not in w.view.holding for c in w.claims)
            or w.claims
            and (not spec.elastic or len(w.claims) >= types.MAX_SEQS)
          )
        )
        foreign = bool(owner and w is not src)
        if foreign:
          if any(c.run == r for c in src.claims):
            continue
          if (
            n == src.node
            and (others or set(src.occupied()).intersection(block))
            and not (src.view.bound and src.view.bound != block)
          ):
            continue
        needs_stage = self.cache[n].isdisjoint(self.ready[r])
        # First choose a turn the node can serve, then minimize physical work and favor the warm copy.
        disruption = spec.exclusive and any(
          a.node == n and a.spec.gpus > 1 and set(block).intersection(a.view.bound) for a in self.actors
        )
        room = spec.role == Role.TRAINER and not spec.lora and not src and capacity < 2 * spec.gpus
        rank = (
          needs_stage,
          busy,
          foreign,
          bool(others),
          w is None,
          bool(w and not w.occupied()),
          bool(parent and n != parent.node),
          bool(room),
          disruption,
          n,
          block,
        )
        yield rank, n, block, w, src if foreign else None, others

  def plan(self):
    heads = [next(iter(q.values())) for q in self.ready.values()]
    pending = {r: i for i, r in enumerate(rank_runs(heads, lambda _: 0, self.fair))}
    debt = projected_lag(self.s, self.actors, self.capacity, self.want)
    charged = Counter()
    while pending and len(self.used) < self.capacity:
      r = min(
        pending,
        key=lambda r: (not self.s.jobs[r].exclusive, round(charged[self.s.account(r)] - debt(r), 3), pending[r]),
      )
      del pending[r]
      chosen = min(self.choices(r), key=lambda x: x[0], default=None)
      if not chosen:
        continue
      rank, n, block, w, source, others = chosen
      spec = self.s.jobs[r].spec
      if n == self.here and spec.role == Role.SAMPLER:
        self.stage.update(v for k in self.pools[spec] for v in self.ready.get(k, {}) if v)
      if rank[0]:
        continue
      cards = {(n, g) for g in block}
      if rank[1]:
        cards -= {(a.node, g) for a in self.actors if not a.claims for g in a.block}
      self.used.update(cards)
      charged[self.s.account(r)] += QUANTUM_MS * len(block)
      if rank[1]:
        continue
      if source:
        if source.node == self.here:
          rebind = source.node == n and source.view.bound and source.view.bound != block
          self.out.release[source.worker] = Release.STOP if rebind else DetachRun(r)
        continue
      if n != self.here:
        continue
      if others:
        # An empty offer clears this block. The physical node owns parking and never starts a claimed command early.
        self.out.grants.append(Grant(w.worker if w else "", spec, block, ()))
        continue
      w = w or self.open_slot(n, r)
      owner = w.worker, n, self.db.nodes[n].boot_id
      requests = self.ready[r].values()
      if spec.role == Role.SAMPLER:
        heads = [
          c
          for k in self.pools[spec]
          if (c := next((c for v, c in self.ready.get(k, {}).items() if v in self.cache[n]), None))
        ]
        active = [c for actor in self.by_spec[spec] for c in actor.claims]
        requests = admit_samples(heads, self.db.inbox.queued, self.s.account, debt, self.fair, spec, w.claims, active)
      batch = [c for req in requests if (c := self.db.reserve(req, owner, block))]
      if batch:
        if not w.view.spec and not w.claims:
          self.db.record_event(Ev.PLACED, {"proc": w.worker, "node": n, "rule": "place.new"})
        if spec.role == Role.TRAINER and self.s.home.get(r) != w.worker:
          self.db.record_event(Ev.ASSIGNED, {"run": r, "proc": w.worker})
        w.claims.extend(batch)
        if w not in self.actors:
          self.actors.append(w)
          self.by_spec[spec].append(w)
    for w in self.actors:
      if w.node != self.here:
        continue
      if w.claims:
        owed = [c for c in w.claims if c.id not in w.view.holding]
        if owed:
          work = tuple(self.db.inbox.work(c, None if c.sample else self.s.jobs[c.run]) for c in owed)
          self.out.grants.append(Grant(w.worker, w.spec, w.occupied(), work))
      elif invalid := w.view.loaded.keys() - self.s.jobs.keys():
        self.out.release[w.worker] = DetachRun(min(invalid))
      elif w.view.spec and not w.view.loaded and w.worker not in self.keep:
        self.out.release[w.worker] = Release.STOP
    return replace(self.out, stage=tuple(sorted(self.stage)), wake_after=min(self.wait, default=None))


def schedule(db, node):
  return Match(db, node).plan()
