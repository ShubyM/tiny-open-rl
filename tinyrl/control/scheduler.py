"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from functools import cached_property
from itertools import chain
from math import ceil

from tinyrl import types
from tinyrl.control.fairness import admit_samples, update_lag, waterfill
from tinyrl.helpers import getenv
from tinyrl.types import (
  MAX_SEQS,
  DetachRun,
  Ev,
  Grant,
  LocalWorker,
  NodePlan,
  Op,
  Owner,
  Release,
  Role,
  blocks,
  entry_sort_key,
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
    return self.claims[0][1] if self.claims else self.view.current


@dataclass
class Job:
  spec: Spec
  train_run: str | None = None
  account: str = ""
  owner: Owner | None = None  # process holding this run's live weights
  backlog: int = 0


@dataclass
class State:
  nodes: dict[str, int] = field(default_factory=dict)
  procs: dict[str, Slot] = field(default_factory=dict)
  home: dict[str, str] = field(default_factory=dict)  # training run -> single trainer proc
  jobs: dict[str, Job] = field(default_factory=dict)
  lag: dict[str, float] = field(default_factory=dict)
  seen: dict[str, float] = field(default_factory=dict)
  service: dict[str, float] = field(default_factory=dict)
  weights: dict[str, float] = field(default_factory=dict)

  def describe(self, nodes):
    procs = {
      wid: {
        "spec": asdict(w.spec),
        "node": w.node,
        **({"pid": w.view.pid} if w.view.pid else {}),
        **({"gpus": list(w.view.current)} if w.view.current else {}),
      }
      for wid, w in self.procs.items()
      if w.node in nodes
    }
    return {
      "procs": procs,
      "home": {r: wid for r, wid in self.home.items() if wid in procs},
      "jobs": {r: {"spec": asdict(j.spec), "backlog": j.backlog} for r, j in self.jobs.items()},
      "lag": self.lag,
      "seen": self.seen,
      "service": self.service,
      "weights": self.weights,
    }

  def procs_of(self, run: str) -> list[str]:
    if not (j := self.jobs.get(run)):
      return []
    if j.spec.role == Role.SAMPLER:
      return [n for n, p in sorted(self.procs.items()) if p.spec == j.spec]
    return [p] if (p := self.home.get(run)) in self.procs else []

  def account(self, run: str) -> str:
    if (job := self.jobs.get(run)) is None:
      return run
    return job.account or (self.account(job.train_run) if job.train_run in self.jobs else run)

  def ready_lag(self, run: str) -> float:
    account = self.account(run)
    return self.lag.get(account, 0.0) - max(0.0, self.service.get(account, 0.0) - self.seen.get(account, 0.0))


def demand(s: State, cap: float) -> dict[str, float]:
  biggest, want = max(s.nodes.values(), default=0), {}
  for r, j in s.jobs.items():
    if j.backlog > 0 and j.spec.gpus <= biggest:
      reps = min(int(cap) // j.spec.gpus, max(1, (j.backlog + MAX_SEQS - 1) // MAX_SEQS)) if j.spec.elastic else 1
      a = s.account(r)
      want[a] = want.get(a, 0.0) + reps * j.spec.gpus
  return want


def projected_lag(state, slots, capacity, desired):
  reserved = Counter(state.service)
  for w in slots:
    if w.claims:
      for account, k in Counter(state.account(r) for r, _ in w.claims).items():
        reserved[account] += k * w.spec.gpus * QUANTUM_MS / len(w.claims)
  projected, _ = update_lag(state.lag, state.seen, reserved, capacity, desired, state.weights)
  return lambda r: projected.get(state.account(r), 0)


@dataclass
class Host:
  name: str
  gpus: int
  staged: set[str]
  slots: list[Slot] = field(default_factory=list)
  shares: dict[str, float] = field(default_factory=dict)
  reserved: set[int] = field(default_factory=set)
  unpaired: int = 0

  @cached_property
  def pressure(self):
    return sum(self.shares.values()) / self.gpus


@dataclass
class Pool:
  runs: list[str]
  copies: int


Availability = IntEnum("Availability", "READY STAGING WAITING")
Transition = IntEnum("Transition", "RUN RESUME RESTORE START PARK TRANSFER")
Layout = IntEnum("Layout", "FIT REMOTE_FROM_TRAINER NO_PAIR_ROOM BLOCKS_GANG")


@dataclass
class Offer:
  host: Host
  block: tuple[int, ...]
  slot: Slot | None
  occupants: list[Slot]
  when: Availability
  transition: Transition
  layout: Layout
  load: float

  def priority(self):
    return self.when, self.transition, self.layout, self.load


class Match:
  """Simulate the fleet allocation for this pull, then claim the work selected on the requesting node."""

  def __init__(self, ledger, requester):
    self.db, self.here, self.s = ledger, requester, ledger.state()
    self.hosts = {n: Host(n, gpus, set(ledger.nodes[n].status.staged)) for n, gpus in sorted(self.s.nodes.items())}
    groups, self.stage, self.deadlines = defaultdict(list), set(), []
    self.actions, self.grants = {}, []
    self.fair = ledger.run_priorities(self.s)
    train = ledger.inbox.heads(r for r, j in self.s.jobs.items() if j.spec.role == Role.TRAINER)
    self.pending = {r: [(row.cmd, None)] for r, row in train.items()}
    for r, job in self.s.jobs.items():
      if job.spec.role == Role.SAMPLER:
        groups[job.spec].append(r)
        if ready := list(ledger.inbox.sample_heads(r)):
          self.pending[r] = ready
    self.pools = {}
    for spec, runs in groups.items():
      live = [self.s.jobs[r].backlog for r in runs if self.s.jobs[r].backlog]
      copies = (
        max(1, ceil(sum(live) / types.MAX_SEQS), ceil(len(live) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
      self.pools[spec] = Pool(runs, copies)
    subscribed = {j.train_run for j in self.s.jobs.values() if j.train_run}
    for w in self.s.procs.values():
      if not (host := self.hosts.get(w.node)):
        continue
      host.slots.append(w)
      if (
        w.spec.role == Role.TRAINER and not w.spec.lora and w.view.loaded and not subscribed.intersection(w.view.loaded)
      ):
        host.unpaired += w.spec.gpus
      if w.claims:
        w.block = w.occupied()
      elif w.view.current:
        compatible = groups.get(w.spec, w.view.loaded)
        busy = [r for r in compatible if r in self.pending]
        close = any(
          r in w.view.loaded and w.view.loaded[r].open_grad and self.pending[r][0][0].op == Op.OPTIM_STEP for r in busy
        )
        grace = w.spec.role == Role.TRAINER and w.view.idle_s is not None and w.view.idle_s < CYCLE_GRACE
        if grace:
          self.deadlines.append(CYCLE_GRACE - w.view.idle_s)
          close |= not busy and any(state.open_grad for state in w.view.loaded.values())
        quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, w.view.switch_s / SWITCH_BUDGET))
        remaining = max(0, quantum - w.view.resident_s) if w.view.resident_s is not None else 0
        if w.spec.exclusive or w.view.busy or (busy or grace) and (close or remaining):
          w.block = w.view.current
          if remaining:
            self.deadlines.append(remaining)
    self.capacity = sum(self.s.nodes.values())
    self.demand = demand(self.s, self.capacity)

    rates = waterfill(self.capacity, self.demand, self.s.weights)
    participants = Counter(self.s.account(r) for r, j in self.s.jobs.items() if j.backlog)
    for r, name in self.s.home.items():
      if self.s.jobs[r].backlog and (w := self.s.procs.get(name)) and w.node in self.hosts:
        account = self.s.account(r)
        self.hosts[w.node].shares[r] = rates.get(account, 0) / participants[account]

  def slots(self):
    return chain.from_iterable(h.slots for h in self.hosts.values())

  def may_move(self, run, source, target):
    """Move dirty weights for capacity or sustained entitlement imbalance across hosts."""
    if source == target.name or source not in self.hosts:
      return True
    origin = self.hosts[source]
    occupied = {g for w in origin.slots if w.spec.exclusive and run not in w.view.loaded for g in w.occupied()}
    if not any(occupied.isdisjoint(b) for b in blocks(origin.gpus, self.s.jobs[run].spec.gpus)):
      return True
    if not target.shares:
      return len(origin.shares) > 1
    difference = origin.pressure - target.pressure
    if difference <= 1e-6:
      return False
    floor = min(map(self.s.ready_lag, target.shares))
    return difference > origin.shares[run] / target.gpus + 1e-6 or self.s.ready_lag(run) - floor > REBALANCE_MS

  def offered(self, run, slot, node, block):
    host, job = self.hosts[node], self.s.jobs[run]
    spec, cards = job.spec, set(block)
    if not host.reserved.isdisjoint(cards) or (job.owner and not self.may_move(run, job.owner[1], host)):
      return
    if slot:
      if slot.view.busy or slot.view.bound not in ((), block) or slot.block not in ((), block):
        return
      if not spec.shareable and run not in slot.view.loaded and self.s.home.get(run) != slot.worker:
        return
    elif spec.role == Role.SAMPLER:
      pool = [p for p in self.slots() if p.spec == spec]
      if len(pool) >= self.pools[spec].copies and (
        spec.exclusive or any(self.prepared(run, self.hosts[p.node]) for p in pool)
      ):
        return
    peers = [p for p in host.slots if p is not slot]
    occupants = [p for p in peers if not cards.isdisjoint(p.occupied())]
    protected = [p for p in peers if not cards.isdisjoint(p.block)]
    if any(p.spec.exclusive for p in occupants + protected):
      return
    full = slot and slot.claims and (spec.role == Role.TRAINER or len(slot.claims) >= types.MAX_SEQS)
    when = Availability.WAITING if full or protected else Availability.READY
    if spec.role == Role.SAMPLER and not self.prepared(run, host):
      when = Availability.STAGING

    if job.owner and (not slot or job.owner[:2] != (slot.worker, node)):
      change = Transition.TRANSFER
    elif occupants:
      change = Transition.PARK
    elif not slot:
      change = Transition.START
    elif (snapshot := self.db.runs[run].snapshot) and (
      not (receipt := slot.view.loaded.get(run)) or receipt.snapshot != snapshot
    ):
      change = Transition.RESTORE
    else:
      change = Transition.RUN if slot.occupied() == block else Transition.RESUME

    used = sum(p.spec.gpus for p in peers if p.occupied() or p.block)
    trainer = self.s.procs.get(self.s.home.get(job.train_run))
    pair = spec.gpus * (2 if spec.role == Role.TRAINER and not spec.lora else 1)
    if spec.exclusive and any(p.spec.gpus > 1 and not cards.isdisjoint(p.view.bound) for p in peers):
      layout = Layout.BLOCKS_GANG
    elif not slot and host.gpus - used - host.unpaired < pair:
      layout = Layout.NO_PAIR_ROOM
    elif trainer and trainer.node != node:
      layout = Layout.REMOTE_FROM_TRAINER
    else:
      layout = Layout.FIT
    return Offer(host, block, slot, occupants, when, change, layout, max(host.pressure, used / host.gpus))

  def prepared(self, run, host):
    return any(v is None or v in host.staged for _, v in self.pending[run])

  def destination(self, run):
    spec = self.s.jobs[run].spec
    offers = []
    for host in self.hosts.values():
      compatible = sorted((w for w in host.slots if w.spec == spec), key=lambda w: (len(w.view.loaded), w.worker))
      for block in blocks(host.gpus, spec.gpus):
        for slot in (*compatible, None):
          if offer := self.offered(run, slot, host.name, block):
            offers.append(offer)
    return min(offers, key=Offer.priority, default=None)

  def samples(self, w, lag):
    assert w.node == self.here
    versions = {}
    for r in self.pools[w.spec].runs:
      if r in self.pending:
        for _, v in self.pending[r]:
          if v is None or v in self.hosts[w.node].staged:
            versions[r] = v
            break
    heads = [next(c for c, v in self.pending[r] if v == version) for r, version in versions.items()]
    active = self.db.inbox.held((w.worker, w.node, self.db.nodes[w.node].boot_id))
    count = Counter(self.s.account(r) for p in self.slots() if p.spec == w.spec for r, _ in p.claims)
    return admit_samples(
      heads,
      lambda r, limit: self.db.inbox.queued(r, limit, versions[r]),
      self.s.account,
      lag,
      self.fair,
      versions.get,
      types.MAX_SEQS - len(active),
      types.MAX_LORAS if w.spec.lora else 1,
      active,
      occupancy=count,
      adapters=w.spec.lora,
    )

  def open_slot(self, node, run):
    worker = "p" + uuid.uuid4().hex
    return Slot(node, worker, self.s.jobs[run].spec)

  def choose(self, r, lag):
    spec, owner = self.s.jobs[r].spec, self.s.jobs[r].owner
    if not (offer := self.destination(r)):
      return
    host, block, w = offer.host, offer.block, offer.slot
    n = host.name
    if n == self.here and spec.role == Role.SAMPLER:
      self.stage.update(v for _, v in self.pending[r] if v and v not in host.staged)
    if offer.when == Availability.STAGING:
      return
    if offer.when == Availability.WAITING:
      protected = {g for p in host.slots if not p.claims for g in p.block}
      host.reserved.update(set(block) - protected)
    else:
      host.reserved.update(block)
    if offer.transition == Transition.TRANSFER:
      src = self.s.procs.get(owner[0])
      if src and src.node == self.here and all(run != r for run, _ in src.claims):
        if src.node != n or w is not None:
          self.actions[src.worker] = DetachRun(r)
        elif src.view.bound and src.view.bound != block:
          self.actions[src.worker] = Release.STOP
      return
    if offer.when == Availability.WAITING:
      return
    if offer.transition == Transition.PARK:
      self.actions.update(
        (p.worker, Release.PARK) for p in offer.occupants if n == self.here and not p.claims and not p.view.busy
      )
      return
    if w is None:
      w = self.open_slot(n, r) if n == self.here else Slot(n, "", spec)
      host.slots.append(w)
    w.block = block
    if n != self.here:
      w.claims.append((r, block))
      return
    token = (w.worker, n, self.db.nodes[n].boot_id)
    if spec.role == Role.TRAINER:
      batch = self.db.grant_training(r, token, block)
    else:
      batch = [self.db.inbox.claim(self.db.inbox.pending[cmd.request_id], token, block) for cmd in self.samples(w, lag)]
    if batch:
      if not w.view.spec and not w.claims:
        self.db.record_event(Ev.PLACED, {"proc": w.worker, "node": n, "rule": "place.new"})
      if spec.role == Role.TRAINER and self.s.home.get(r) != w.worker:
        self.db.record_event(Ev.ASSIGNED, {"run": r, "proc": w.worker})
      w.claims.extend((item.cmd.run, block) for item in batch)
      self.grants.append(Grant(w.worker, spec, block, tuple(batch)))

  def plan(self):
    if self.here not in self.hosts:
      return NodePlan()
    host = self.hosts[self.here]
    for spec, pool in self.pools.items():
      sites = sorted(
        (h for h in self.hosts.values() if h.gpus >= spec.gpus),
        key=lambda h: (not any(w.spec == spec for w in h.slots), h.pressure, h.name),
      )
      if host in sites[: self.pools[spec].copies]:
        self.stage.update(v for r in pool.runs for _, v in self.pending.get(r, ()) if v and v not in host.staged)
    for w in self.slots():
      if w.node != self.here or not w.claims:
        continue
      owner = (w.worker, w.node, self.db.nodes[w.node].boot_id)
      batch = [
        self.db.inbox.work(c, None if c.sample else self.db.runs[c.cmd.run].run)
        for c in self.db.inbox.held(owner)
        if c.cmd.request_id not in w.view.holding
      ]
      if batch:
        host.reserved.update(w.block)
        self.grants.append(Grant(w.worker, w.spec, w.block, tuple(batch)))
    remaining = set(self.pending)
    while remaining and any(len(h.reserved) < h.gpus for h in self.hosts.values()):
      lag = projected_lag(self.s, self.slots(), self.capacity, self.demand)
      r = min(
        remaining,
        key=lambda k: (
          not self.s.jobs[k].spec.exclusive,
          -round(lag(k), 3),
          self.fair.get(k, 0),
          entry_sort_key(self.pending[k][0][0].entry_id),
          k,
        ),
      )
      remaining.remove(r)
      self.choose(r, lag)
    keep_samplers = set()
    for spec in self.pools:
      replicas = sorted(
        (w for w in self.slots() if w.spec == spec),
        key=lambda w: (w.node, w.worker),
      )
      keep_samplers.update(w.worker for w in replicas[: self.pools[spec].copies])
    for w in self.slots():
      if w.node != self.here or not w.view.spec or w.claims:
        continue
      if w.spec.role == Role.TRAINER:
        if invalid := w.view.loaded.keys() - self.s.jobs.keys():
          self.actions[w.worker] = DetachRun(min(invalid))
        elif not w.view.loaded:
          self.actions[w.worker] = Release.STOP
      elif w.worker not in keep_samplers:
        self.actions[w.worker] = Release.STOP
    return NodePlan(
      self.grants,
      self.actions,
      tuple(sorted(self.stage)),
      wake_after=min(self.deadlines, default=None),
    )


def schedule(ledger, node):
  return Match(ledger, node).plan()
