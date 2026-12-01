"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum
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

  def __init__(self, ledger):
    self.nodes = ledger.nodes.active_gpus()
    self.records = {r.id: r for r in ledger.sql("SELECT * FROM trainers WHERE status!='deleted' ORDER BY id")} | {
      rid: s for rid, s in ledger.inbox.sessions.items() if not s.deleted_at
    }
    runs = {k: r.model for k, r in self.records.items()}
    self.jobs = {k: u for k, u in runs.items() if not u.spec.train_run or u.spec.train_run in runs}
    self.backlog = {k: self.records[k].depth for k in self.jobs}
    self.procs, self.home = {}, {}
    accounts = list(ledger.sql("SELECT id,service,lag,seen,weight FROM accounts"))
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


class Setup(IntEnum):
  RESIDENT = 0
  RESUME = 1
  RESTORE = 2
  START = 3
  SNAPSHOT = 4


class Match:
  """Each physical actor offers one local turn. The broker gives a ready turn to the least-served account."""

  def __init__(self, db, node):
    self.db, self.s, self.here, self.out = db, db.state(), node, NodePlan()
    self.actors = {wid: w for wid, w in self.s.procs.items() if w.node in self.s.nodes}
    self.local = [w for w in self.actors.values() if w.node == node]
    self.cached = {n: set(db.nodes[n].status.staged) | {None} for n in self.s.nodes}
    self.ready = {r: q for r in self.s.jobs if (q := db.inbox.ready(self.s.jobs[r]))}
    self.fair = db.run_priorities(self.s)
    self.wait, self.reserved, self.stage = [], set(), set()
    self.pools = defaultdict(list)
    for r, u in self.s.jobs.items():
      if u.role == Role.SAMPLER:
        self.pools[u.spec].append(r)
    self.limit = {}
    for spec, rs in self.pools.items():
      busy = [self.s.backlog[r] for r in rs if self.s.backlog[r]]
      self.limit[spec] = (
        max(1, ceil(sum(busy) / types.MAX_SEQS), ceil(len(busy) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
    for w in self.local:
      w.block = self.lease(w)
    self.capacity = sum(self.s.nodes.values())
    self.want = demand(self.s, self.capacity)
    self.routes = self.route()

  def route(self):
    """Keep an incumbent while its host can deliver its share. Assign new and saved work to the lightest capable host."""
    jobs = {r: u for r, u in self.s.jobs.items() if u.role == Role.TRAINER and self.s.backlog[r]}
    counts = Counter(map(self.s.account, jobs))
    rates = waterfill(self.capacity, self.want, self.s.weights)
    share = {r: rates.get(self.s.account(r), 0) / counts[self.s.account(r)] for r in jobs}
    lag = {r: self.s.ready_lag(r) for r in jobs}
    load, floor, homes = Counter(), {}, {}
    fixed = defaultdict(set)
    occupied = defaultdict(set)
    pair = Counter()
    subscribed = {u.train_run for u in self.s.jobs.values() if u.train_run}
    for w in self.actors.values():
      occupied[w.node].update(w.occupied())
      if w.spec.exclusive:
        fixed[w.node].update(w.occupied())
      if w.view.loaded and w.spec.role == Role.TRAINER and not w.spec.lora and subscribed.isdisjoint(w.view.loaded):
        pair[w.node] += w.spec.gpus
    allowed = {
      width: [n for n, cap in self.s.nodes.items() if any(fixed[n].isdisjoint(b) for b in blocks(cap, width))]
      for width in {j.gpus for j in jobs.values()}
    }
    for r, j in jobs.items():
      w = self.s.procs.get(self.s.home.get(r))
      if (
        w
        and w.node in self.s.nodes
        and (w.node in allowed[j.gpus] or j.exclusive and w.occupied() in blocks(self.s.nodes[w.node], j.gpus))
      ):
        n = homes[r] = w.node
        load[n] += share[r] / self.s.nodes[n]
        floor[n] = min(floor.get(n, float("inf")), lag[r])
    moved = False

    def score(n, old, r):
      room = self.s.nodes[n] - len(occupied[n]) - pair[n]
      paid = lag[r] - floor.get(n, float("inf")) <= REBALANCE_MS
      return (
        not old and room < jobs[r].gpus * (1 if jobs[r].spec.lora else 2),
        round(load[n], 6),
        bool(old and n != old and paid),
        floor.get(n, float("inf")),
        n,
      )

    for r in sorted(jobs, key=lambda r: (-share[r], -lag[r], r)):
      old = homes.get(r)
      if not allowed[jobs[r].gpus] or old and (moved or jobs[r].exclusive):
        continue
      if old:
        load[old] -= share[r] / self.s.nodes[old]
      n = homes[r] = min(allowed[jobs[r].gpus], key=lambda n: score(n, old, r))
      load[n] += share[r] / self.s.nodes[n]
      moved |= bool(old and old != n)
    self.spare = {n: g - len(occupied[n]) - pair[n] for n, g in self.s.nodes.items()}
    return homes

  def lease(self, w):
    if w.claims or w.view.busy or w.spec.exclusive:
      return w.occupied()
    v = w.view
    if not v.current:
      return ()
    ready = self.ready.keys() & set(self.pools.get(w.spec, v.loaded))
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and w.spec.role == Role.TRAINER else 0
    if grace > 0:
      self.wait.append(grace)
    if ready or grace > 0:
      time = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and time > v.resident_s:
        self.wait.append(time - v.resident_s)
        return v.current
      if any(
        rc.open_grad and (not ready or r in ready and next(iter(self.ready[r].values())).op == Op.OPTIM_STEP)
        for r, rc in v.loaded.items()
      ):
        return v.current
    return ()

  def paired(self, r):
    w = self.s.procs.get(self.s.home.get(self.s.jobs[r].train_run))
    return w.node if w and self.spare.get(w.node, 0) >= self.s.jobs[r].gpus else None

  def workers_for(self, r):
    spec = self.s.jobs[r].spec
    if (src := self.s.records[r].owner) and src[1] != self.here:
      return []
    copies = [w for w in self.actors.values() if w.spec == spec]

    def ready(n):
      return not self.cached[n].isdisjoint(self.ready[r])

    if not ready(self.here) or not copies and (parent := self.paired(r)) and parent != self.here and ready(parent):
      return []
    ws = [
      w
      for w in copies
      if w.node == self.here and (spec.shareable or self.s.home.get(r) == w.worker or r in w.view.loaded)
    ]
    if (
      spec.role == Role.TRAINER
      or len(copies) < self.limit[spec]
      or not spec.exclusive
      and not any(ready(w.node) for w in copies)
    ):
      ws.append(None)
    return ws

  def open_slot(self, node, r):
    return Slot(node, "p" + uuid.uuid4().hex, self.s.jobs[r].spec)

  def offer(self, r):
    spec = self.s.jobs[r].spec
    owner = self.s.records[r].owner
    workers = self.workers_for(r)
    for block in blocks(self.s.nodes[self.here], spec.gpus):
      cards = set(block)
      if cards & self.reserved:
        continue
      present = {p for p in self.local if not cards.isdisjoint(p.occupied())}
      held = {p for p in self.local if not cards.isdisjoint(p.block)}
      for w in workers:
        if w and (w.view.busy or w.block not in ((), block)):
          continue
        others = present - {w}
        if any(p.spec.exclusive for p in (present | held) - {w}):
          continue
        fixed = w and w.view.bound not in ((), block)
        if fixed and not owner:
          continue
        wait = bool(held - {w} or w and w.claims and (spec.role == Role.TRAINER or len(w.claims) >= types.MAX_SEQS))
        if owner and (not w or owner[0] != w.worker or fixed):
          src = self.s.procs[owner[0]]
          rebind = src.view.bound and src.view.bound != block
          if not rebind and (not src.view.loaded or not cards.isdisjoint(src.occupied()) or others):
            continue
          actions = {src.worker: Release.STOP if rebind else DetachRun(r)}
          setup = Setup.SNAPSHOT
        else:
          actions = {p.worker: Release.PARK for p in others}
          if w is None:
            setup = Setup.START
          elif (snap := self.s.records[r].snapshot) and getattr(w.view.loaded.get(r), "snapshot", None) != snap:
            setup = Setup.RESTORE
          else:
            setup = Setup.RESIDENT if w.occupied() == block else Setup.RESUME
        gang = spec.exclusive and any(
          p.spec.gpus > 1 and not cards.isdisjoint(p.view.bound) for p in self.local if p is not w
        )
        yield (wait, bool(actions), setup, bool(gang)), block, w, actions

  def admit(self, r, lag):
    if not (offer := min(self.offer(r), key=lambda o: o[0], default=None)):
      return
    (wait, _, _, _), block, w, actions = offer
    protected = {g for p in self.local if not p.claims for g in p.block} if wait else set()
    self.reserved.update(set(block) - protected)
    if wait:
      return
    if actions:
      self.out.release.update(actions)
      return
    if not w:
      w = self.open_slot(self.here, r)
      self.local.append(w)
      self.actors[w.worker] = w
    owner = (w.worker, self.here, self.db.nodes[self.here].boot_id)
    if w.spec.role == Role.TRAINER:
      requests = self.ready[r].values()
    else:
      cache = self.cached[self.here]
      heads = [
        c for k in self.pools[w.spec] if (c := next((c for v, c in self.ready.get(k, {}).items() if v in cache), None))
      ]
      active = [c for p in self.actors.values() if p.spec == w.spec for c in p.claims]
      requests = admit_samples(heads, self.db.inbox.queued, self.s.account, lag, self.fair, w.spec, w.claims, active)
    batch = [work for c in requests if (work := self.db.claim(c, owner, block))]
    if batch:
      if not w.view.spec and not w.claims:
        self.db.record_event(Ev.PLACED, {"proc": w.worker, "node": self.here, "rule": "place.new"})
      if w.spec.role == Role.TRAINER and self.s.home.get(r) != w.worker:
        self.db.record_event(Ev.ASSIGNED, {"run": r, "proc": w.worker})
      w.claims.extend(self.db.inbox.get(i.cmd.request_id) for i in batch)
      w.block = block
      self.out.grants.append(Grant(w.worker, w.spec, block, tuple(batch)))

  def plan(self):
    if self.here not in self.s.nodes:
      return self.out
    keep = set()
    for spec, runs in self.pools.items():
      copies = sorted((w for w in self.actors.values() if w.spec == spec), key=lambda w: (w.node, w.worker))
      existing = {w.node for w in copies}
      parents = {self.paired(r) for r in runs}
      sites = sorted(
        (n for n, g in self.s.nodes.items() if g >= spec.gpus),
        key=lambda n: (n not in existing, n not in parents, -self.spare[n], n),
      )
      keep.update(w.worker for w in copies[: self.limit[spec]])
      if self.here in sites[: self.limit[spec]]:
        self.stage.update(v for r in runs for v in self.ready.get(r, {}) if v)
    for r, dest in self.routes.items():
      src = self.s.records[r].owner
      if src and src[1] == self.here and src[1] != dest and all(c.run != r for c in self.s.procs[src[0]].claims):
        self.out.release[src[0]] = DetachRun(r)
    for w in self.local:
      missed = [
        self.db.inbox.work(c, None if c.sample else self.s.jobs[c.run]) for c in w.claims if c.id not in w.view.holding
      ]
      if missed:
        self.reserved.update(w.block)
        self.out.grants.append(Grant(w.worker, w.spec, w.block, tuple(missed)))
    remaining = {r for r in self.ready if self.routes.get(r, self.here) == self.here}
    while remaining and len(self.reserved) < self.s.nodes[self.here]:
      lag = projected_lag(self.s, self.actors.values(), self.capacity, self.want)
      heads = [next(iter(self.ready[r].values())) for r in remaining]
      r = rank_runs(heads, lag, self.fair, lambda k: self.s.jobs[k].exclusive)[0]
      remaining.remove(r)
      self.admit(r, lag)
    for w in self.local:
      if w.view.spec and not w.claims:
        if invalid := w.view.loaded.keys() - self.s.jobs.keys():
          self.out.release[w.worker] = DetachRun(min(invalid))
        elif not w.view.loaded and w.worker not in keep:
          self.out.release[w.worker] = Release.STOP
    return replace(self.out, stage=tuple(sorted(self.stage)), wake_after=min(self.wait, default=None))


def schedule(db, node):
  return Match(db, node).plan()
