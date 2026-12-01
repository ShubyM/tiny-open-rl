"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from heapq import merge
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
class WorkerSlot:
  node: str
  id: str
  spec: Spec
  observed: LocalWorker = field(default_factory=LocalWorker)
  claims: list = field(default_factory=list)
  protected_gpus: tuple = ()  # Protected by a grant, a physical operation, or the current GPU turn.

  @property
  def gpus(self):
    return self.claims[0].block if self.claims else self.observed.current

  def can_accept(self):
    if self.observed.busy or any(call.id not in self.observed.holding for call in self.claims):
      return False
    return not self.claims or (self.spec.elastic and len(self.claims) < types.MAX_SEQS)

  def describe(self):
    out = {"spec": asdict(self.spec), "node": self.node}
    if self.observed.pid:
      out["pid"] = self.observed.pid
    if self.observed.current:
      out["gpus"] = list(self.observed.current)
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
          self.procs[wid] = WorkerSlot(n, wid, obs.spec, obs)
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
        self.procs[wid] = WorkerSlot(n, wid, self.jobs[r].spec, view)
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


@dataclass
class Placement:
  node: str
  block: tuple[int, ...]
  worker: WorkerSlot | None
  source: WorkerSlot | None  # A live trainer must publish the run before this worker can resume it.
  needs_parking: bool
  waiting: bool
  needs_weights: bool

  def preparation(self):
    """Prefer a ready block, then the placement that needs the least physical work."""
    return (
      self.needs_weights,
      self.waiting,
      self.source is not None,
      self.needs_parking,
      self.worker is None,
      bool(self.worker and not self.worker.gpus),
    )


class Allocator:
  """Assign a cluster-wide sequence of GPU turns and issue only the next physical action for each turn."""

  def __init__(self, ledger, node):
    self.ledger = ledger
    self.requesting_node = node
    self.state = State(ledger, planning=True)
    self.response = NodePlan()
    self.workers = [w for w in self.state.procs.values() if w.node in self.state.nodes]
    self.ready, self.run_service = ledger.inbox.ready(self.state.jobs), ledger.run_priorities(self.state)
    self.capacity = sum(self.state.nodes.values())
    self.account_demand = demand(self.state, self.capacity)
    self.cache = {n: set(ledger.nodes[n].status.staged) | {None} for n in self.state.nodes}
    self.workers_by_spec, self.samplers_by_spec = defaultdict(list), defaultdict(list)
    self.reserved_gpus, self.wake_delays, self.versions_to_stage = set(), [], set()
    self.occupants = {(w.node, g): w for w in self.workers for g in w.gpus}
    for r, u in self.state.jobs.items():
      if u.role == Role.SAMPLER:
        self.samplers_by_spec[u.spec].append(r)
    for w in self.workers:
      self.workers_by_spec[w.spec].append(w)
      w.protected_gpus = self.lease(w)
    rates = waterfill(self.capacity, self.account_demand, self.state.weights)
    trainers = [r for r, u in self.state.jobs.items() if u.role == Role.TRAINER and self.state.backlog[r]]
    peers = Counter(map(self.state.account, trainers))
    self.share = {r: rates.get(self.state.account(r), 0) / peers[self.state.account(r)] for r in trainers}
    self.load, self.floor = Counter(), {}
    for r, wid in self.state.home.items():
      if self.state.backlog.get(r) and (w := self.state.procs.get(wid)):
        self.load[w.node] += self.share.get(r, 0)
        self.floor[w.node] = min(self.floor.get(w.node, float("inf")), self.state.ready_lag(r))
    self.keep_workers, self.replica_limit = set(), {}
    for spec, runs in self.samplers_by_spec.items():
      depths = [self.state.backlog[r] for r in runs if self.state.backlog[r]]
      copies = (
        max(1, ceil(sum(depths) / types.MAX_SEQS), ceil(len(depths) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
      self.replica_limit[spec] = copies
      self.keep_workers.update(w.id for w in sorted(self.workers_by_spec[spec], key=lambda w: (w.node, w.id))[:copies])

  def lease(self, w):
    v = w.observed
    if w.claims or v.busy or w.spec.exclusive:
      return w.gpus
    if not v.current:
      return ()
    ready = self.ready.keys() & set(self.samplers_by_spec.get(w.spec, v.loaded))
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and v.loaded else 0
    if grace > 0:
      self.wake_delays.append(grace)
    if ready or grace > 0:
      quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and quantum > v.resident_s:
        self.wake_delays.append(quantum - v.resident_s)
        return v.current
      if any(
        rc.open_grad and (not ready or r in ready and next(iter(self.ready[r].values())).op == Op.OPTIM_STEP)
        for r, rc in v.loaded.items()
      ):
        return v.current
    return ()

  def open_slot(self, node, run):
    return WorkerSlot(node, "p" + uuid.uuid4().hex, self.state.jobs[run].spec)

  def workers_for(self, run):
    spec = self.state.jobs[run].spec
    return [
      w
      for w in self.workers_by_spec[spec]
      if spec.shareable or self.state.home.get(run) == w.id or run in w.observed.loaded
    ]

  def can_start_worker(self, run):
    spec = self.state.jobs[run].spec
    existing = self.workers_by_spec[spec]
    if spec.role == Role.TRAINER or len(existing) < self.replica_limit[spec]:
      return True
    has_weights = any(not self.cache[w.node].isdisjoint(self.ready[run]) for w in existing)
    return not spec.exclusive and not has_weights

  def placements(self, run):
    job = self.state.jobs[run]
    spec = job.spec
    home = self.state.procs.get(self.state.home.get(run))
    owner = home if self.state.records[run].owner else None
    parent = self.state.procs.get(self.state.home.get(job.train_run))
    workers = self.workers_for(run)
    can_open = self.can_start_worker(run)

    def occupants(node, block):
      return {w for gpu in block if (w := self.occupants.get((node, gpu)))}

    can_stay = owner and any(
      all(w is owner or not w.spec.exclusive for w in occupants(owner.node, block))
      for block in blocks(self.state.nodes.get(owner.node, 0), spec.gpus)
    )
    for node, capacity in self.state.nodes.items():
      if can_stay and node != owner.node:
        remaining_load = (self.load[owner.node] - self.share.get(run, 0)) / self.state.nodes[owner.node]
        difference = round(remaining_load - self.load[node] / capacity, 6)
        lag = self.state.ready_lag(run) - self.floor.get(node, float("inf"))
        if difference < 0 or (difference == 0 and lag <= REBALANCE_MS):
          continue
      needs_weights = self.cache[node].isdisjoint(self.ready[run])
      away_from_parent = bool(parent and node != parent.node)
      small_host = spec.role == Role.TRAINER and not spec.lora and not home and capacity < 2 * spec.gpus
      for block in blocks(capacity, spec.gpus):
        if any((node, gpu) in self.reserved_gpus for gpu in block):
          continue
        resident = occupants(node, block)
        compatible = [
          w for w in workers if w.node == node and w.observed.bound in ((), block) and w.gpus in ((), block)
        ]
        worker = min(compatible, key=lambda w: (w is not home, w not in resident, w.id), default=None)
        if worker is None and not can_open:
          continue
        blockers = resident - {worker}
        if any(w.spec.exclusive for w in blockers):
          continue
        source = owner if worker is not owner else None
        if source:
          if source.spec.exclusive or any(call.run == run for call in source.claims):
            continue
          overlap = blockers or set(source.gpus).intersection(block)
          rebind = source.observed.bound and source.observed.bound != block
          if node == source.node and overlap and not rebind:
            continue
        waiting = any(w.protected_gpus for w in blockers) or (worker is not None and not worker.can_accept())
        placement = Placement(node, block, worker, source, bool(blockers), waiting, needs_weights)
        breaks_gang = spec.exclusive and any(
          w.node == node and w.spec.gpus > 1 and set(block).intersection(w.observed.bound) for w in self.workers
        )
        preference = placement.preparation(), away_from_parent, small_host, breaks_gang, node, block
        yield preference, placement

  def claim_turn(self, run, placement, debt):
    node, block = placement.node, placement.block
    worker = placement.worker or self.open_slot(node, run)
    spec = worker.spec
    requests = self.ready[run].values()
    if spec.role == Role.SAMPLER:
      heads = []
      for sampler in self.samplers_by_spec[spec]:
        for version, head in self.ready.get(sampler, {}).items():
          if version in self.cache[node]:
            heads.append(head)
            break
      active = [call for w in self.workers_by_spec[spec] for call in w.claims]
      requests = admit_samples(
        heads, self.ledger.inbox.queued, self.state.account, debt, self.run_service, spec, worker.claims, active
      )
    owner = worker.id, node, self.ledger.nodes[node].boot_id
    batch = [claim for req in requests if (claim := self.ledger.reserve(req, owner, block))]
    if not batch:
      return
    if not worker.observed.spec and not worker.claims:
      self.ledger.record_event(Ev.PLACED, {"proc": worker.id, "node": node, "rule": "place.new"})
    if spec.role == Role.TRAINER and self.state.home.get(run) != worker.id:
      self.ledger.record_event(Ev.ASSIGNED, {"run": run, "proc": worker.id})
    worker.claims.extend(batch)
    if worker not in self.workers:
      self.workers.append(worker)
      self.workers_by_spec[spec].append(worker)

  def turns(self, debt, charged):
    """Each account's requests stay in run order. Only the account just served needs a new priority."""
    widest = max(self.state.nodes.values(), default=0)
    heads = [next(iter(q.values())) for r, q in self.ready.items() if self.state.jobs[r].gpus <= widest]
    exclusive, shared = defaultdict(list), defaultdict(list)
    for position, run in enumerate(rank_runs(heads, lambda _: 0, self.run_service)):
      accounts = exclusive if self.state.jobs[run].exclusive else shared
      accounts[self.state.account(run)].append((position, run))

    def scores(account, requests):
      for position, run in requests:
        yield round(charged[account] - debt(run), 3), position, run

    for accounts in (exclusive, shared):
      for _, _, run in merge(*(scores(account, requests) for account, requests in accounts.items())):
        yield run

  def plan(self):
    debt = projected_lag(self.state, self.workers, self.capacity, self.account_demand)
    charged = Counter()
    for run in self.turns(debt, charged):
      if len(self.reserved_gpus) == self.capacity:
        break
      _, turn = min(self.placements(run), key=lambda pair: pair[0], default=(None, None))
      if turn is None:
        continue
      spec = self.state.jobs[run].spec
      if turn.node == self.requesting_node and spec.role == Role.SAMPLER:
        self.versions_to_stage.update(
          v for sampler in self.samplers_by_spec[spec] for v in self.ready.get(sampler, {}) if v
        )
      if turn.needs_weights:
        continue

      cards = {(turn.node, gpu) for gpu in turn.block}
      if turn.waiting:
        cards -= {(w.node, gpu) for w in self.workers if not w.claims for gpu in w.protected_gpus}
      self.reserved_gpus.update(cards)
      charged[self.state.account(run)] += QUANTUM_MS * len(turn.block)
      if turn.waiting:
        continue
      if source := turn.source:
        if source.node == self.requesting_node:
          rebind = source.node == turn.node and source.observed.bound and source.observed.bound != turn.block
          self.response.release[source.id] = Release.STOP if rebind else DetachRun(run)
      elif turn.node == self.requesting_node:
        if turn.needs_parking:
          # An empty grant asks the node to park the workers occupying this block.
          self.response.grants.append(Grant(turn.worker.id if turn.worker else "", spec, turn.block, ()))
        else:
          self.claim_turn(run, turn, debt)
    for w in self.workers:
      if w.node != self.requesting_node:
        continue
      if w.claims:
        owed = [c for c in w.claims if c.id not in w.observed.holding]
        if owed:
          work = tuple(self.ledger.inbox.work(c, None if c.sample else self.state.jobs[c.run]) for c in owed)
          self.response.grants.append(Grant(w.id, w.spec, w.gpus, work))
      elif invalid := w.observed.loaded.keys() - self.state.jobs.keys():
        self.response.release[w.id] = DetachRun(min(invalid))
      elif w.observed.spec and not w.observed.loaded and w.id not in self.keep_workers:
        self.response.release[w.id] = Release.STOP
    return replace(
      self.response, stage=tuple(sorted(self.versions_to_stage)), wake_after=min(self.wake_delays, default=None)
    )


def schedule(db, node):
  return Allocator(db, node).plan()
