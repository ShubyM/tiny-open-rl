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
    self.account, self.nodes = ledger.account, ledger.nodes.active_gpus()
    runs = {r: row.run for r, row in ledger.runs.items() if row.live}
    self.jobs = {r: u for r, u in runs.items() if not u.spec.train_run or u.spec.train_run in runs}
    self.backlog = {r: ledger.inbox.depth(r) for r in self.jobs}
    self.service, self.procs, self.home = ledger.service, {}, {}
    balances = ledger.meta.get("plan", {})
    self.lag, self.seen, self.weights = (balances.get(k, {}) for k in ("lag", "seen", "weights"))
    for n, node in ledger.nodes.items():
      for wid, obs in node.status.workers.items():
        if obs.spec:
          self.procs[wid] = Slot(n, wid, obs.spec, obs)
        for r, receipt in obs.loaded.items():
          if r in self.jobs and (not (version := ledger.runs[r].snapshot) or version == receipt.snapshot):
            self.home[r] = wid
    claims = ((c.cmd.run, c.owner, c) for c in ledger.inbox.owned())
    for r, owner, call in chain(((r, ledger.runs[r].owner, None) for r in self.jobs), claims):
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
      for account, k in Counter(state.account(c.cmd.run) for c in w.claims).items():
        reserved[account] += k * w.spec.gpus * QUANTUM_MS / len(w.claims)
  projected, _ = update_lag(state.lag, state.seen, reserved, capacity, desired, state.weights)
  return lambda r: projected.get(state.account(r), 0)


@dataclass
class FleetNode:
  gpus: int
  staged: set
  workers: list = field(default_factory=list)
  reserved: set = field(default_factory=set)
  load: float = 0.0
  room: int = 0
  least_lag: float = float("inf")


Transition = IntEnum("Transition", "RUN RESUME RESTORE START SHARE PARK TRANSFER")


class Match:
  """A run bids for a GPU block by naming the operations that must finish before it can execute."""

  def __init__(self, ledger, node):
    self.db, self.here, self.s = ledger, node, ledger.state()
    self.inbox, self.plan_out = ledger.inbox, NodePlan()
    self.fleet = {n: FleetNode(g, set(ledger.nodes[n].status.staged)) for n, g in sorted(self.s.nodes.items())}
    self.capacity = sum(self.s.nodes.values())
    self.want, self.fair = demand(self.s, self.capacity), ledger.run_priorities(self.s)
    self.pending = {r: heads for r in self.s.jobs if (heads := self.inbox.ready(r))}
    self.groups, self.copies = defaultdict(list), {}
    for r, run in self.s.jobs.items():
      if run.role == Role.SAMPLER:
        self.groups[run.spec].append(r)
    self.wait, self.stage = [], set()
    for w in self.s.procs.values():
      if w.node in self.fleet:
        self.fleet[w.node].workers.append(w)
        w.block = self.hold(w)
    paired = {u.train_run for u in self.s.jobs.values() if u.train_run}
    for h in self.fleet.values():
      used = {g for w in h.workers for g in w.occupied()}
      waiting = sum(
        w.spec.gpus
        for w in h.workers
        if w.spec.role == Role.TRAINER and not w.spec.lora and w.view.loaded and paired.isdisjoint(w.view.loaded)
      )
      h.room = h.gpus - len(used) - waiting
    for spec, runs in self.groups.items():
      active = [self.s.backlog[r] for r in runs if self.s.backlog[r]]
      self.copies[spec] = (
        max(1, ceil(sum(active) / types.MAX_SEQS), ceil(len(active) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
    self.targets = self.homes()
    self.attachments = defaultdict(list)
    for run, node in self.targets.items():
      if (owner := ledger.runs[run].owner) and owner[1] == node:
        self.attachments[owner[0]].append(run)

  def homes(self):
    """Partition measured service entitlements across hosts. Dirty runs move one snapshot at a time."""
    rates = waterfill(self.capacity, self.want, self.s.weights)
    specs = {r: j.spec for r, j in self.s.jobs.items() if self.s.backlog[r] and j.spec.role == Role.TRAINER}
    counts = Counter(map(self.s.account, specs))
    cost = {r: rates.get(self.s.account(r), 0) / counts[self.s.account(r)] for r in specs}
    lag = {r: self.s.ready_lag(r) for r in specs}
    feasible = defaultdict(list)
    for n, h in self.fleet.items():
      fixed = {g for w in h.workers if w.spec.exclusive for g in w.occupied()}
      for width in {s.gpus for s in specs.values()}:
        if any(fixed.isdisjoint(b) for b in blocks(h.gpus, width)):
          feasible[width].append(n)
    homes = {}
    for r, spec in specs.items():
      w = self.s.procs.get(self.s.home.get(r))
      if w and (
        w.node in feasible[spec.gpus]
        or (w.spec.exclusive and w.occupied() in blocks(self.s.nodes.get(w.node, 0), spec.gpus))
      ):
        homes[r] = w.node
        h = self.fleet[w.node]
        h.load += cost[r] / h.gpus
        h.least_lag = min(h.least_lag, lag[r])
    moved = False
    for r in sorted(specs, key=lambda r: (-cost[r], -lag[r], r)):
      spec, before = specs[r], homes.get(r)
      if before and (moved or spec.exclusive):
        continue
      if not (eligible := feasible[spec.gpus]):
        continue
      if before:
        self.fleet[before].load -= cost[r] / self.fleet[before].gpus
      pair = spec.gpus * (1 if spec.lora else 2)

      def pressure(n, before=before, owed=lag[r], pair=pair):
        h = self.fleet[n]
        save = before and n != before and owed - h.least_lag <= REBALANCE_MS
        return not before and h.room < pair, round(h.load, 6), bool(save), h.least_lag, n

      n = min(eligible, key=pressure)
      moved |= before is not None and before != n
      homes[r] = n
      h = self.fleet[n]
      h.load += cost[r] / h.gpus
    return homes

  def hold(self, w):
    if w.claims:
      return w.occupied()
    v = w.view
    if not v.current or w.spec.exclusive or v.busy:
      return v.current
    ready = set(self.groups.get(w.spec, v.loaded)) & self.pending.keys()
    closes = any(
      r in v.loaded and v.loaded[r].open_grad and next(iter(self.pending[r].values())).cmd.op == Op.OPTIM_STEP
      for r in ready
    )
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and w.spec.role == Role.TRAINER else 0
    if grace > 0:
      self.wait.append(grace)
      closes |= not ready and any(state.open_grad for state in v.loaded.values())
    if ready or grace > 0:
      quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and v.resident_s < quantum:
        self.wait.append(quantum - v.resident_s)
        return v.current
      if closes:
        return v.current
    return ()

  def slots(self):
    return chain.from_iterable(h.workers for h in self.fleet.values())

  def paired(self, r):
    parent = self.s.procs.get(self.s.home.get(self.s.jobs[r].train_run))
    if (
      parent and (h := self.fleet.get(parent.node)) and h.gpus >= self.s.jobs[r].gpus and h.room >= self.s.jobs[r].gpus
    ):
      return parent.node

  def split(self, host):
    """Two active adapters can share a resident process until another GPU is available to run them concurrently."""
    for w in host.workers:
      runs = self.attachments[w.worker]
      if not w.spec.shareable or len(runs) < 2 or w.worker in self.plan_out.release:
        continue
      occupied = {g for p in host.workers if p is not w for g in p.occupied()}
      free = [set(b) for b in blocks(host.gpus, w.spec.gpus) if occupied.isdisjoint(b)]
      held = {c.cmd.run for c in w.claims}
      ready = (set(runs) & w.view.loaded.keys()) - held
      if ready and len(free) >= 2 and free[0].isdisjoint(free[-1]):
        self.plan_out.release[w.worker] = DetachRun(max(ready, key=lambda r: (self.s.ready_lag(r), r)))
        return

  def workers_for(self, r):
    spec = self.s.jobs[r].spec
    copies = [p for p in self.slots() if p.spec == spec]
    if owner := self.db.runs[r].owner:
      if owner[0] in self.plan_out.release:
        return []
      return [self.s.procs[owner[0]]] if owner[1] == self.here else []
    workers = [
      p
      for p in copies
      if p.node == self.here and (spec.shareable or self.s.home.get(r) == p.worker or r in p.view.loaded)
    ]

    def ready(n):
      return any(v is None or v in self.fleet[n].staged for v in self.pending[r])

    if not copies and (parent := self.paired(r)) and parent != self.here and ready(parent):
      return []
    if (
      spec.role == Role.TRAINER
      or len(copies) < self.copies[spec]
      or (not spec.exclusive and not any(ready(p.node) for p in copies))
    ):
      workers.append(None)
    return workers if ready(self.here) else []

  def turns(self, r):
    host, spec = self.fleet[self.here], self.s.jobs[r].spec
    options = self.workers_for(r)
    source = self.db.runs[r].owner
    for block in blocks(host.gpus, spec.gpus):
      cards = set(block)
      if not host.reserved.isdisjoint(cards):
        continue
      present = {w for w in host.workers if not cards.isdisjoint(w.occupied())}
      held = {w for w in host.workers if not cards.isdisjoint(w.block)}
      for w in options:
        others = present - {w}
        locked = held - {w}
        if any(p.spec.exclusive for p in others | locked):
          continue
        if w and (w.view.busy or w.block not in ((), block)):
          continue
        binds = w and w.view.bound not in ((), block)
        if binds and not source:
          continue
        full = w and w.claims and (spec.role == Role.TRAINER or len(w.claims) >= types.MAX_SEQS)
        wait = bool(locked or full)
        if binds:
          cost, actions = Transition.TRANSFER, {w.worker: Release.STOP}
        elif others:
          cost, actions = Transition.PARK, {p.worker: Release.PARK for p in others}
        elif w is None:
          cost, actions = Transition.START, {}
        else:
          snap = self.db.runs[r].snapshot
          stale = snap and getattr(w.view.loaded.get(r), "snapshot", None) != snap
          cost = Transition.RESTORE if stale else Transition.RUN if w.occupied() == block else Transition.RESUME
          if not source and self.attachments[w.worker] and r not in self.attachments[w.worker]:
            cost = Transition.SHARE
          actions = {}
        gang = spec.exclusive and any(
          p.spec.gpus > 1 and not cards.isdisjoint(p.view.bound) for p in host.workers if p is not w
        )
        yield (wait, cost, bool(gang)), block, w, actions

  def open_slot(self, node, run):
    return Slot(node, "p" + uuid.uuid4().hex, self.s.jobs[run].spec)

  def samples(self, w, lag):
    local = self.fleet[w.node].staged | {None}
    heads = [
      c for r in self.groups[w.spec] if (c := next((v for k, v in self.pending.get(r, {}).items() if k in local), None))
    ]
    active = [c for p in self.slots() if p.spec == w.spec for c in p.claims]
    return admit_samples(heads, self.inbox.queued, self.s.account, lag, self.fair, w.spec, w.claims, active)

  def choose(self, r, lag):
    if not (bid := min(self.turns(r), key=lambda b: b[0], default=None)):
      return
    price, block, w, release = bid
    n, spec = self.here, self.s.jobs[r].spec
    host = self.fleet[n]
    protected = {g for p in host.workers if not p.claims for g in p.block} if price[0] else set()
    host.reserved.update(set(block) - protected)
    if not price[0]:
      self.plan_out.release.update(release)
    if price[0] or price[1] >= Transition.PARK:
      return
    if w is None:
      w = self.open_slot(n, r)
      host.workers.append(w)
    w.block = block
    owner = (w.worker, n, self.db.nodes[n].boot_id)
    if spec.role == Role.TRAINER:
      batch = self.db.grant_training(r, owner, block)
    else:
      batch = [self.inbox.claim(c, owner, block) for c in self.samples(w, lag)]
    if batch:
      if not w.view.spec and not w.claims:
        self.db.record_event(Ev.PLACED, {"proc": w.worker, "node": n, "rule": "place.new"})
      if spec.role == Role.TRAINER and self.s.home.get(r) != w.worker:
        self.db.record_event(Ev.ASSIGNED, {"run": r, "proc": w.worker})
      self.plan_out.grants.append(Grant(w.worker, spec, block, tuple(batch)))
      w.claims.extend(self.inbox[item.cmd.request_id] for item in batch)

  def plan(self):
    if self.here not in self.fleet:
      return NodePlan()
    host = self.fleet[self.here]
    keep = set()
    for spec, runs in self.groups.items():
      replicas = sorted((w for w in self.slots() if w.spec == spec), key=lambda w: (w.node, w.worker))
      preferred = {w.node for w in replicas}
      parents = {self.paired(r) for r in runs}
      sites = sorted(
        (n for n, h in self.fleet.items() if h.gpus >= spec.gpus),
        key=lambda n: (n not in preferred, n not in parents, self.fleet[n].load, n),
      )
      if self.here in sites[: self.copies[spec]]:
        self.stage.update(v for r in runs for v in self.pending.get(r, {}) if v and v not in host.staged)
      keep.update(w.worker for w in replicas[: self.copies[spec]])
    for w in host.workers:
      if w.claims:
        missed = [
          self.inbox.work(c, None if c.sample else self.db.runs[c.cmd.run].run)
          for c in w.claims
          if c.cmd.request_id not in w.view.holding
        ]
        if missed:
          host.reserved.update(w.block)
          self.plan_out.grants.append(Grant(w.worker, w.spec, w.block, tuple(missed)))
    for r, dest in self.targets.items():
      if (owner := self.db.runs[r].owner) and owner[1] == self.here and dest != self.here:
        source = self.s.procs[owner[0]]
        if all(c.cmd.run != r for c in source.claims):
          self.plan_out.release[owner[0]] = DetachRun(r)
    self.split(host)
    remaining = {r for r in self.pending if self.targets.get(r, self.here) == self.here}
    while remaining and len(host.reserved) < host.gpus:
      lag = projected_lag(self.s, self.slots(), self.capacity, self.want)
      heads = [next(iter(self.pending[k].values())).cmd for k in remaining]
      r = rank_runs(heads, lag, self.fair, lambda k: self.s.jobs[k].exclusive)[0]
      remaining.remove(r)
      self.choose(r, lag)
    for w in host.workers:
      if not w.claims and w.view.spec:
        if invalid := w.view.loaded.keys() - self.s.jobs.keys():
          self.plan_out.release[w.worker] = DetachRun(min(invalid))
        elif not w.view.loaded and w.worker not in keep:
          self.plan_out.release[w.worker] = Release.STOP
    return replace(self.plan_out, stage=tuple(sorted(self.stage)), wake_after=min(self.wait, default=None))


def schedule(ledger, node):
  return Match(ledger, node).plan()
