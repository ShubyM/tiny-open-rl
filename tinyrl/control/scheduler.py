"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from math import ceil

from tinyrl import types
from tinyrl.control.db import Record
from tinyrl.control.fairness import Budget, account_turns, admit_samples, entitlements, rank_runs
from tinyrl.control.samples import SamplingSession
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
  Run,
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


@dataclass(slots=True)
class FleetRun:
  model: Run
  row: Record | SamplingSession
  account: str
  depth: int
  fair_ms: float | None
  share: float = 0
  worker_id: str | None = None
  heads: list = field(default_factory=list)

  @property
  def spec(self):
    return self.model.spec

  def staged_head(self, versions):
    """A trainer reads its checkpoint on execution. A sampler needs these weights on its node first."""
    return next((head for head in self.heads if not head.sample or head.version in versions), None)


class State:
  """A request-scoped view of live models, observed processes, and the claims their nodes still owe."""

  def __init__(self, ledger, *, planning=False):
    self.nodes = ledger.available_gpus()
    records = {rid: s for rid, s in ledger.inbox.sessions.items() if not s.deleted_at}
    heads = list(ledger.inbox.ready_heads()) if planning else []
    claims = list(ledger.inbox.owned())
    queued = {cmd.run for cmd in chain(heads, claims)}
    if planning:
      loaded = {rid for n in ledger.nodes.values() for worker in n.status.workers.values() for rid in worker.loaded}
      parents = {s.model.train_run for s in records.values() if s.model.train_run}
      rows = ledger.sql(
        """SELECT r.*,0 AS sample FROM training_runs r WHERE status!='deleted' AND id IN (
          SELECT id FROM training_runs WHERE owner_wid IS NOT NULL UNION ALL SELECT value FROM json_each(?))""",
        (json.dumps(list(queued | loaded | parents)),),
      )
    else:
      rows = ledger.sql("SELECT * FROM trainers WHERE status!='deleted' ORDER BY id")
    records.update((r.id, r) for r in rows)

    def lookup(rid):
      if row := records.get(rid):
        return row.model

    self.runs = {}
    for rid, row in records.items():
      model = row.model
      if not model.spec.train_run or model.spec.train_run in records:
        depth = int(rid in queued) if planning and not row.sample else row.depth
        self.runs[rid] = FleetRun(model, row, model.billing_account(lookup), depth, row.fair_ms)
    for head in heads:
      if run := self.runs.get(head.run):
        run.heads.append(head)
    self.procs = {}
    account_filter = " WHERE lag!=0 OR service!=seen OR weight!=1" if planning else ""
    accounts = list(ledger.sql("SELECT id,service,lag,seen,weight FROM accounts" + account_filter))
    self.service, self.lag, self.seen, self.weights = (
      {r.id: r[k] for r in accounts if r[k] != (1 if k == "weight" else 0)}
      for k in ("service", "lag", "seen", "weight")
    )

    for n, node in ledger.nodes.items():
      for wid, obs in node.status.workers.items():
        if obs.spec:
          self.procs[wid] = WorkerSlot(n, wid, obs.spec, obs)
        for r, receipt in obs.loaded.items():
          run = self.runs.get(r)
          if run and (not run.row.snapshot or run.row.snapshot == receipt.snapshot):
            run.worker_id = wid
    claimed = ((c.run, c.owner, c) for c in claims)
    owners = ((rid, run.row.owner, None) for rid, run in self.runs.items())
    for rid, owner, call in chain(owners, claimed):
      if not owner or (run := self.runs.get(rid)) is None:
        continue
      wid, n, _ = owner
      if wid not in self.procs:
        node = ledger.nodes.get(n)
        view = (node.status.workers.get(wid) if node else None) or LocalWorker()
        self.procs[wid] = WorkerSlot(n, wid, run.spec, view)
      if call:
        self.procs[wid].claims.append(call)
      if not call or not call.sample:
        run.worker_id = wid

  @property
  def home(self):
    return {rid: run.worker_id for rid, run in self.runs.items() if run.worker_id is not None}

  def worker_for(self, rid):
    return self.procs.get(run.worker_id) if (run := self.runs.get(rid)) else None

  def account(self, rid):
    return self.runs[rid].account

  def run_service(self, rid):
    return self.runs[rid].fair_ms

  def describe(self, nodes):
    procs = {wid: w.describe() for wid, w in self.procs.items() if w.node in nodes}
    return dict(
      procs=procs,
      home={r: w for r, w in self.home.items() if w in procs},
      jobs={rid: {"spec": asdict(run.spec), "backlog": run.depth} for rid, run in self.runs.items()},
      lag=self.lag,
      seen=self.seen,
      service=self.service,
      weights=self.weights,
    )

  def procs_of(self, run):
    if (j := self.runs.get(run)) and j.spec.role == Role.SAMPLER:
      return sorted(wid for wid, p in self.procs.items() if p.spec == j.spec)
    return [worker.id] if (worker := self.worker_for(run)) else []

  def ready_lag(self, run):
    return self.lag.get(self.account(run), 0)


def service_budget(ledger, state, workers):
  used = {a: ms - state.seen.get(a, 0) for a, ms in state.service.items() if ms > state.seen.get(a, 0)}
  biggest = max(state.nodes.values(), default=0)
  by_width = defaultdict(Counter)
  for job in state.runs.values():
    width, depth = job.spec.gpus, job.depth
    if depth and 0 < width <= biggest:
      copies = ceil(depth / MAX_SEQS) if job.spec.elastic else 1
      by_width[width][job.account] += width * copies
  # Receipts can remove the last queued call from the same account whose service they report.
  for account in used:
    if all(account not in demand for demand in by_width.values()):
      by_width[1][account] = 1
  rates = entitlements(by_width, tuple(state.nodes.values()) or (1,), state.weights)
  budget = Budget(rates, state.lag)
  budget.charge(used, state.weights)
  credit = budget.credit
  changed = used.keys() | {a for a in state.lag.keys() | credit.keys() if state.lag.get(a, 0) != credit.get(a, 0)}
  if changed:
    ledger.db.many(
      "INSERT INTO accounts(id,lag,seen) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET lag=excluded.lag,seen=accounts.service",
      ((a, credit.get(a, 0), state.service.get(a, 0)) for a in changed),
    )
  state.lag = credit
  reserved = Counter()
  for worker in workers:
    held = Counter(state.account(c.run) for c in worker.claims)
    for a, count in held.items():
      reserved[a] += QUANTUM_MS * worker.spec.gpus * count / len(worker.claims)
  budget.charge(reserved, state.weights)
  return budget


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
    ledger.start_demand(self.state.runs.values())
    self.capacity = sum(self.state.nodes.values())
    self.budget = service_budget(ledger, self.state, self.workers)
    self.cache = {n: set(ledger.nodes[n].status.staged) | {None} for n in self.state.nodes}
    self.workers_by_spec, self.samplers_by_spec = defaultdict(list), defaultdict(list)
    self.reserved_gpus, self.wake_delays, self.versions_to_stage = set(), [], set()
    self.occupants = {(w.node, g): w for w in self.workers for g in w.gpus}
    for job in self.state.runs.values():
      if job.spec.role == Role.SAMPLER:
        self.samplers_by_spec[job.spec].append(job)
    for w in self.workers:
      self.workers_by_spec[w.spec].append(w)
      w.protected_gpus = self.lease(w)
    trainers = [run for run in self.state.runs.values() if run.spec.role == Role.TRAINER and run.depth]
    peers = Counter(run.account for run in trainers)
    for run in trainers:
      run.share = self.budget.rates.get(run.account, 0) / peers[run.account]
    self.load, self.floor = Counter(), {}
    for rid, run in self.state.runs.items():
      if run.depth and (worker := self.state.procs.get(run.worker_id)):
        self.load[worker.node] += run.share
        self.floor[worker.node] = min(self.floor.get(worker.node, float("inf")), self.state.ready_lag(rid))
    self.keep_workers, self.replica_limit = set(), {}
    for spec, runs in self.samplers_by_spec.items():
      depths = [run.depth for run in runs if run.depth]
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
    loaded = (self.state.runs[r] for r in v.loaded if r in self.state.runs)
    ready = {run.model.id: run.heads[0].op for run in self.samplers_by_spec.get(w.spec, loaded) if run.heads}
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and v.loaded else 0
    if grace > 0:
      self.wake_delays.append(grace)
    if ready or grace > 0:
      quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and quantum > v.resident_s:
        self.wake_delays.append(quantum - v.resident_s)
        return v.current
      if any(rc.open_grad and (not ready or ready.get(r) == Op.OPTIM_STEP) for r, rc in v.loaded.items()):
        return v.current
    return ()

  def open_slot(self, node, run):
    return WorkerSlot(node, "p" + uuid.uuid4().hex, self.state.runs[run].spec)

  def workers_for(self, run):
    job = self.state.runs[run]
    return [
      w
      for w in self.workers_by_spec[job.spec]
      if job.spec.shareable or job.worker_id == w.id or run in w.observed.loaded
    ]

  def can_start_worker(self, run):
    spec = self.state.runs[run].spec
    existing = self.workers_by_spec[spec]
    if spec.role == Role.TRAINER or len(existing) < self.replica_limit[spec]:
      return True
    has_weights = any(self.state.runs[run].staged_head(self.cache[w.node]) for w in existing)
    return not spec.exclusive and not has_weights

  def placements(self, run):
    job = self.state.runs[run]
    spec = job.spec
    home = self.state.worker_for(run)
    owner = home if job.row.owner else None
    parent = self.state.worker_for(job.model.train_run)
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
        remaining_load = (self.load[owner.node] - job.share) / self.state.nodes[owner.node]
        difference = round(remaining_load - self.load[node] / capacity, 6)
        lag = self.state.ready_lag(run) - self.floor.get(node, float("inf"))
        if difference < 0 or (difference == 0 and lag <= REBALANCE_MS):
          continue
      needs_weights = job.staged_head(self.cache[node]) is None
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

  def claim_turn(self, run, placement):
    node, block = placement.node, placement.block
    worker = placement.worker or self.open_slot(node, run)
    if placement.worker is None and worker.id in self.state.procs:
      return  # The previous process must retire before this name can receive a new block.
    spec = worker.spec
    requests = self.state.runs[run].heads
    if spec.role == Role.SAMPLER:
      heads = [head for job in self.samplers_by_spec[spec] if (head := job.staged_head(self.cache[node]))]
      requests = admit_samples(
        heads,
        self.ledger.inbox.queued,
        self.state.account,
        self.budget,
        self.state.run_service,
        spec,
        worker.claims,
        QUANTUM_MS * spec.gpus,
      )
    owner = worker.id, node, self.ledger.nodes[node].boot_id
    batch = [claim for req in requests if (claim := self.ledger.reserve(req, owner, block))]
    if not batch:
      return
    if not worker.observed.spec and not worker.claims:
      self.ledger.record_event(Ev.PLACED, {"proc": worker.id, "node": node, "rule": "place.new"})
    if spec.role == Role.TRAINER and self.state.runs[run].worker_id != worker.id:
      self.ledger.record_event(Ev.ASSIGNED, {"run": run, "proc": worker.id})
    worker.claims.extend(batch)
    if worker not in self.workers:
      self.workers.append(worker)
      self.workers_by_spec[spec].append(worker)

  def turns(self, charged):
    """Each account's requests stay in run order. Only the account just served needs a new priority."""
    widest = max(self.state.nodes.values(), default=0)
    heads = [job.heads[0] for job in self.state.runs.values() if job.heads and job.spec.gpus <= widest]
    exclusive, shared = defaultdict(deque), defaultdict(deque)
    for position, head in enumerate(rank_runs(heads, self.state.run_service)):
      run = head.run
      accounts = exclusive if self.state.runs[run].spec.exclusive else shared
      accounts[self.state.account(run)].append((position, run))

    for accounts in (exclusive, shared):
      for account in account_turns(accounts, self.budget, charged):
        _, run = accounts[account].popleft()
        yield run

  def plan(self):
    charged = Counter()
    for run in self.turns(charged):
      if len(self.reserved_gpus) == self.capacity:
        break
      _, turn = min(self.placements(run), key=lambda pair: pair[0], default=(None, None))
      if turn is None:
        continue
      spec = self.state.runs[run].spec
      if turn.node == self.requesting_node and spec.role == Role.SAMPLER:
        self.versions_to_stage.update(c.version for job in self.samplers_by_spec[spec] for c in job.heads if c.version)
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
          self.claim_turn(run, turn)
    for w in self.workers:
      if w.node != self.requesting_node:
        continue
      if w.claims:
        owed = [c for c in w.claims if c.id not in w.observed.holding]
        if owed:
          work = tuple(self.ledger.inbox.work(c, None if c.sample else self.state.runs[c.run].model) for c in owed)
          self.response.grants.append(Grant(w.id, w.spec, w.gpus, work))
      elif invalid := w.observed.loaded.keys() - self.state.runs.keys():
        self.response.release[w.id] = DetachRun(min(invalid))
      elif w.observed.spec and not w.observed.loaded and w.id not in self.keep_workers:
        self.response.release[w.id] = Release.STOP
    return replace(
      self.response, stage=tuple(sorted(self.versions_to_stage)), wake_after=min(self.wake_delays, default=None)
    )


def schedule(db, node):
  return Allocator(db, node).plan()
