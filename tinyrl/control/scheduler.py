"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

import json
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import chain
from math import ceil
from operator import itemgetter

from tinyrl import types
from tinyrl.control.db import UNSETTLED, Record
from tinyrl.control.fairness import Budget, account_turns, admit_samples, entitlements
from tinyrl.control.samples import SamplingSession
from tinyrl.helpers import getenv
from tinyrl.types import MAX_SEQS, Ev, LocalWorker, Op, Release, WorkerSpec

REBALANCE_MS = getenv("REBALANCE_MS", 20_000)
QUANTUM_MS, MAX_QUANTUM_MS = getenv("QUANTUM_MS", 2000), getenv("MAX_QUANTUM_MS", 15000)
CYCLE_GRACE = getenv("CYCLE_GRACE_MS", 100) / 1000
SWITCH_BUDGET = max(0.01, getenv("SWITCH_BUDGET", 0.1))


@dataclass(eq=False)
class WorkerSlot:
  node: str
  id: str
  spec: WorkerSpec
  observed: LocalWorker = field(default_factory=LocalWorker)
  claims: list = field(default_factory=list)
  protected: bool = False  # Its current block is reserved until the operation or GPU turn ends.
  gpus: tuple = ()  # Physical placement for this pull, including projected grants on other nodes.

  def can_accept(self):
    if self.observed.busy or any(call.id not in self.observed.holding for call in self.claims):
      return False
    return not self.claims or (self.spec.elastic and len(self.claims) < types.MAX_SEQS)

  def reservation(self, account):
    """One physical quantum, split equally among the calls sharing this worker."""
    counts = Counter(account(c.run) for c in self.claims)
    return {a: QUANTUM_MS * self.spec.gpus * n / len(self.claims) for a, n in counts.items()}

  def describe(self):
    out = {"spec": asdict(self.spec), "node": self.node}
    if self.observed.pid:
      out["pid"] = self.observed.pid
    if self.observed.current:
      out["gpus"] = list(self.observed.current)
    return out


@dataclass(slots=True)
class ScheduledRun:
  id: str
  spec: WorkerSpec
  row: Record | SamplingSession
  account: str
  depth: int
  fair_ms: float | None
  share: float = 0
  worker: WorkerSlot | None = None
  heads: list = field(default_factory=list)

  def staged_head(self, versions):
    """A trainer reads its checkpoint on execution. A sampler needs these weights on its node first."""
    for head in self.heads:
      if not head.sample or head.version in versions:
        return head


class SchedulerState:
  """A request-scoped view of live models, observed processes, and the claims their nodes still owe."""

  def __init__(self, controller, heads=None):
    # Only diagnostics need exact depths. Scheduling skips idle trainers and queue tails.
    self.nodes = controller.available_gpus()
    self.widest = max(self.nodes.values(), default=0)
    inventory = {(wid, n): w for n, node in controller.nodes.items() for wid, w in node.status.workers.items()}
    records = {rid: s for rid, s in controller.samplers.items() if not s.deleted_at}
    claims = list(controller.queue.owned())
    if heads is not None:
      queued = {cmd.run for cmd in chain(heads, claims) if not cmd.sample}
      loaded = {rid for w in inventory.values() for rid in w.loaded}
      parents = {s.model.train_run for s in records.values() if s.model.train_run}
      rows = controller.db.sql(
        """SELECT r.*,0 AS sample FROM training_runs r WHERE status!='deleted' AND id IN (
          SELECT id FROM training_runs WHERE owner_wid IS NOT NULL UNION ALL SELECT value FROM json_each(?))""",
        (json.dumps(list(queued | loaded | parents)),),
      )
    else:
      rows = controller.db.sql("SELECT * FROM trainers WHERE status!='deleted' ORDER BY id")
    records.update((r.id, r) for r in rows)

    def lookup(rid):
      return records[rid].model if rid in records else None

    self.runs, self.procs = {}, {}
    samplers = defaultdict(list)
    for rid, row in records.items():
      spec = row.model.spec
      if spec.train_run and spec.train_run not in records:
        continue
      depth = row.depth if row.sample or heads is None else int(rid in queued)
      self.runs[rid] = ScheduledRun(rid, spec, row, row.model.billing_account(lookup), depth, row.fair_ms)
      if row.sample:
        samplers[spec].append(self.runs[rid])
    for head in heads or ():
      if run := self.runs.get(head.run):
        run.heads.append(head)
    self.pools = defaultdict(WorkerPool, {spec: WorkerPool(group) for spec, group in samplers.items()})
    account_filter = " WHERE " + UNSETTLED if heads is not None else ""
    self.accounts = list(controller.db.sql("SELECT * FROM accounts" + account_filter))

    def slot(wid, node, spec):
      if wid not in self.procs:
        observed = inventory.get((wid, node)) or LocalWorker()
        self.procs[wid] = WorkerSlot(node, wid, spec, observed, gpus=observed.current)
        self.pools[spec].workers.append(self.procs[wid])
      return self.procs[wid]

    # Observations identify warm copies. Durable ownership and pending deliveries take precedence.
    for (wid, node), obs in inventory.items():
      if obs.spec:
        slot(wid, node, obs.spec)
      for rid, receipt in obs.loaded.items():
        run = self.runs.get(rid)
        if run and (not run.row.snapshot or run.row.snapshot == receipt.snapshot):
          run.worker = slot(wid, node, run.spec)
    for run in self.runs.values():
      if run.row.owner:
        run.worker = slot(*run.row.owner[:2], run.spec)
    for call in claims:
      if run := self.runs.get(call.run):
        worker = slot(*call.owner[:2], run.spec)
        worker.gpus = call.block
        worker.claims.append(call)
        if not call.sample:
          run.worker = worker

  @property
  def home(self):
    return {rid: run.worker.id for rid, run in self.runs.items() if run.worker}

  def account(self, rid):
    return self.runs[rid].account

  def run_service(self, rid):
    return self.runs[rid].fair_ms

  def account_column(self, name, default=0):
    return {row.id: row[name] for row in self.accounts if row[name] != default}

  def describe(self, nodes):
    procs = {wid: w.describe() for wid, w in self.procs.items() if w.node in nodes}
    jobs = {rid: {"spec": asdict(run.spec), "backlog": run.depth} for rid, run in self.runs.items()}
    home = {r: w for r, w in self.home.items() if w in procs}
    accounts = {key: self.account_column(key) for key in ("lag", "seen", "service")}
    return dict(procs=procs, home=home, jobs=jobs, weights=self.account_column("weight", 1), **accounts)

  def procs_of(self, run_id):
    run = self.runs.get(run_id)
    if run and run.spec.sampler:
      return sorted(w.id for w in self.pools[run.spec].workers)
    return [run.worker.id] if run and run.worker else []


def service_budget(controller, state, workers):
  used = {r.id: r.service - r.seen for r in state.accounts if r.service > r.seen}
  weights, opening = state.account_column("weight", 1), state.account_column("lag")
  by_width = defaultdict(Counter)
  for job in state.runs.values():
    width, depth = job.spec.gpus, job.depth
    if depth and 0 < width <= state.widest:
      copies = ceil(depth / MAX_SEQS) if job.spec.elastic else 1
      by_width[width][job.account] += width * copies
  # Receipts can remove the last queued call from the same account whose service they report.
  for account in used:
    if all(account not in demand for demand in by_width.values()):
      by_width[1][account] = 1
  rates = entitlements(by_width, tuple(state.nodes.values()) or (1,), weights)
  measured = Budget(rates, opening).after(used, weights)
  credit = measured.credit
  changed = used.keys() | {a for a in opening.keys() | credit.keys() if opening.get(a, 0) != credit.get(a, 0)}
  controller.db.many(
    "INSERT INTO accounts(id,lag) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET lag=excluded.lag,seen=accounts.service",
    ((a, credit.get(a, 0)) for a in changed),
  )
  reserved = Counter()
  for worker in workers:
    reserved.update(worker.reservation(state.account))
  return measured.credit, measured.after(reserved, weights)


@dataclass
class Turn:
  node: str
  block: tuple[int, ...]
  worker: WorkerSlot | None
  source: WorkerSlot | None
  blockers: set[WorkerSlot]
  waiting: bool
  needs_weights: bool


class WorkerPool:
  """A worker can serve any sampler with the same engine configuration."""

  def __init__(self, samplers=()):
    self.samplers, self.workers = samplers, []
    # Capture staging demand before grants advance individual sessions.
    self.ready = {r.id: r.heads[0].op for r in samplers if r.heads}
    self.versions = {h.version for r in samplers for h in r.heads if h.version}
    self.replicas = int(bool(samplers))
    if samplers and (spec := samplers[0].spec).elastic:
      depths = [r.depth for r in samplers if r.depth]
      adapters = types.MAX_LORAS if spec.lora else 1
      self.replicas = max(1, ceil(sum(depths) / types.MAX_SEQS), ceil(len(depths) / adapters))


class Allocator:
  """Assign a cluster-wide sequence of GPU turns and issue only the next physical action for each turn."""

  def __init__(self, controller, node):
    self.controller, self.requesting_node = controller, node
    self.state = state = controller.state(active=True)
    self.release, self.stage, self.planned = {}, set(), set()
    self.cache = {n: set(controller.nodes[n].status.staged) | {None} for n in state.nodes}
    self.reserved, self.wake_delays = set(), []
    workers = [w for w in state.procs.values() if w.node in state.nodes]
    runs = state.runs.values()
    controller.start_demand(runs)
    self.measured_credit, self.budget = service_budget(controller, state, workers)
    self.occupants = {(w.node, g): w for w in workers for g in w.gpus}
    self.gang_devices = {(w.node, g) for w in workers if w.spec.gpus > 1 for g in w.observed.bound}
    for pool in state.pools.values():
      pool.workers = sorted((w for w in pool.workers if w.node in state.nodes), key=lambda w: (w.node, w.id))
      for w in pool.workers:
        w.protected = self.lease(w)
    self.pending = {r.id: r for r in runs if r.heads and r.spec.gpus <= state.widest}
    peers = Counter(r.account for r in runs if r.depth and not r.spec.sampler)
    self.load, self.floor = Counter(), defaultdict(lambda: float("inf"))
    for r in runs:
      if r.depth and r.worker:
        node = r.worker.node
        if not r.spec.sampler:
          r.share = self.budget.rates.get(r.account, 0) / peers[r.account]
        self.load[node] += r.share
        self.floor[node] = min(self.floor[node], self.measured_credit.get(r.account, 0))

  def lease(self, w):
    v = w.observed
    if w.claims or v.busy or w.spec.exclusive or not v.current:
      return bool(w.gpus)
    loaded = (self.state.runs[r] for r in v.loaded if r in self.state.runs)
    ready = self.state.pools[w.spec].ready if w.spec.sampler else {r.id: r.heads[0].op for r in loaded if r.heads}
    grace = CYCLE_GRACE - v.idle_s if v.idle_s is not None and v.loaded else 0
    if grace > 0:
      self.wake_delays.append(grace)
    if ready or grace > 0:
      quantum = min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, v.switch_s / SWITCH_BUDGET))
      if v.resident_s is not None and quantum > v.resident_s:
        self.wake_delays.append(quantum - v.resident_s)
        return True
      return any(rc.open_grad and (not ready or ready.get(r) == Op.OPTIM_STEP) for r, rc in v.loaded.items())
    return False

  def open_slot(self, node, run):
    return WorkerSlot(node, "p" + uuid.uuid4().hex, run.spec)

  def workers_for(self, run):
    spec, pool = run.spec, self.state.pools[run.spec]
    workers = [w for w in pool.workers if spec.shareable or w is run.worker or run.id in w.observed.loaded]
    full = spec.sampler and len(pool.workers) >= pool.replicas
    return workers, not full or (spec.elastic and not any(run.staged_head(self.cache[w.node]) for w in workers))

  def placements(self, run):
    spec, home, nodes = run.spec, run.worker, self.state.nodes
    owner = home if run.row.owner else None
    parent = self.state.runs.get(run.row.model.train_run) if spec.sampler else None
    workers, can_open = self.workers_for(run)

    def occupants(node, block):
      return {w for gpu in block if (w := self.occupants.get((node, gpu)))}

    can_stay = owner and any(
      all(w is owner or not w.spec.exclusive for w in occupants(owner.node, block))
      for block in types.blocks(nodes.get(owner.node, 0), spec.gpus)
    )
    for node, capacity in nodes.items():
      if can_stay and node != owner.node:
        remaining_load = (self.load[owner.node] - run.share) / nodes[owner.node]
        difference = round(remaining_load - self.load[node] / capacity, 6)
        lag = self.measured_credit.get(run.account, 0) - self.floor[node]
        if difference < 0 or (difference == 0 and lag <= REBALANCE_MS):
          continue
      needs_weights = run.staged_head(self.cache[node]) is None
      away_from_parent = bool(parent and parent.worker and node != parent.worker.node)
      small_host = not spec.sampler and not spec.lora and not home and capacity < 2 * spec.gpus
      for block in types.blocks(capacity, spec.gpus):
        if any((node, g) in self.reserved for g in block):
          continue
        resident = occupants(node, block)
        compatible = (
          w for w in workers if w.node == node and w.observed.bound in ((), block) and w.gpus in ((), block)
        )
        worker = min(compatible, key=lambda w: (w is not home, w not in resident, w.id), default=None)
        if worker is None and not can_open:
          continue
        blockers = resident - {worker}
        if any(w.spec.exclusive for w in blockers):
          continue
        source = owner if worker is not owner else None
        if source:
          if source.spec.exclusive or any(call.run == run.id for call in source.claims):
            continue
          overlap = blockers or set(source.gpus).intersection(block)
          rebind = source.observed.bound and source.observed.bound != block
          if node == source.node and overlap and not rebind:
            continue
        waiting = any(w.protected for w in blockers) or (worker is not None and not worker.can_accept())
        # Prefer a prepared block, then the least physical work, then locality.
        setup = source is not None, bool(blockers), worker is None, bool(worker and not worker.gpus)
        breaks_gang = spec.exclusive and any((node, g) in self.gang_devices for g in block)
        rank = needs_weights, waiting, setup, away_from_parent, small_host, breaks_gang, node, block
        yield rank, Turn(node, block, worker, source, blockers, waiting, needs_weights)

  def grant(self, run, turn, charged):
    """Project the same batch on every node. Only the polling node can acquire its commands."""
    node, state, spec = turn.node, self.state, run.spec
    worker = turn.worker or self.open_slot(node, run)
    if not turn.worker and worker.id in state.procs:
      return  # A named worker must retire before it can be rebound.
    requests = run.heads
    if spec.sampler:
      queued = partial(self.controller.queue.queued, planned=self.planned)
      heads = (head for job in state.pools[spec].samplers if (head := job.staged_head(self.cache[node])))
      cost = QUANTUM_MS * spec.gpus
      budget = self.budget.after(charged, {})
      requests = admit_samples(heads, queued, state.account, budget, state.run_service, spec, worker.claims, cost)
    local = node == self.requesting_node
    if local:
      owner = worker.id, node, self.controller.nodes[node].boot_id
      requests = [c for req in requests if (c := self.controller.reserve(req, owner, turn.block))]
    if not requests:
      return
    if local:
      if not worker.observed.spec and not worker.claims:
        self.controller.record_event(Ev.PLACED, {"proc": worker.id, "node": node, "rule": "place.new"})
      if not spec.sampler and run.worker is not worker:
        self.controller.record_event(Ev.ASSIGNED, {"run": run.id, "proc": worker.id})
      state.procs[worker.id] = worker
    elif spec.sampler:
      self.planned.update(c.id for c in requests)
    if not turn.worker:
      state.pools[spec].workers.append(worker)
    # Replace the old reservation when topping up an engine. Charge each account for its slots.
    charged.subtract(worker.reservation(state.account))
    worker.gpus = turn.block
    worker.claims.extend(requests)
    charged.update(worker.reservation(state.account))
    if spec.sampler:
      for rid in {run.id} | {c.run for c in requests}:
        job = state.runs[rid]
        job.heads = list(job.row.heads(self.planned))
        if job.heads:
          self.pending[rid] = job
        else:
          self.pending.pop(rid, None)

  def turns(self, charged):
    """Serve exclusive runs first, then share by account."""
    state = self.state
    for exclusive in (True, False):
      heads = (r.heads[0] for r in self.pending.values() if r.spec.exclusive == exclusive)
      for _, queue in account_turns(heads, state.account, state.run_service, self.budget, charged):
        _, head = queue.popleft()
        yield self.pending.pop(head.run)

  def allocate(self):
    """Choose one action per block. Cold engines ask for weights first."""
    charged, capacity = Counter(), sum(self.state.nodes.values())
    order = self.turns(charged)
    while len(self.reserved) < capacity and (run := next(order, None)):
      _, turn = min(self.placements(run), key=itemgetter(0), default=(None, None))
      if not turn:
        continue
      node, block = turn.node, turn.block
      local = node == self.requesting_node
      if local and run.spec.sampler:
        self.stage.add(run.spec)
      if turn.needs_weights:
        continue
      # A resident in its grace period may still use its own cards.
      for gpu in block:
        w = self.occupants.get((node, gpu))
        if not (turn.waiting and w and w.protected and not w.claims):
          self.reserved.add((node, gpu))
      if not turn.waiting and not turn.source and not turn.blockers:
        self.grant(run, turn, charged)
        if run.spec.sampler:
          order = self.turns(charged)  # One wave may advance several sessions.
        continue
      charged[run.account] += QUANTUM_MS * len(block)
      if turn.waiting:
        continue
      if source := turn.source:
        if source.node == self.requesting_node:
          rebind = local and source.observed.bound and source.observed.bound != block
          self.release[source.id] = Release.STOP if rebind else types.DetachRun(run.id)
      elif local:
        for other in sorted(turn.blockers, key=lambda w: w.id):
          self.release.setdefault(other.id, Release.PARK)

  def plan(self):
    self.allocate()
    grants = []
    queue, runs = self.controller.queue, self.state.runs
    for w in self.state.procs.values():
      if w.node != self.requesting_node:
        continue
      owed = (c for c in w.claims if c.id not in w.observed.holding)
      if work := tuple(queue.work(c, runs[c.run].row.model) for c in owed):
        grants.append(types.Grant(w.id, w.spec, w.gpus, work))
      elif not w.claims and (invalid := w.observed.loaded.keys() - runs.keys()):
        self.release[w.id] = types.DetachRun(min(invalid))
    for pool in self.state.pools.values():
      for w in pool.workers[pool.replicas :]:
        if w.node == self.requesting_node and w.observed.spec and not w.claims and not w.observed.loaded:
          self.release[w.id] = Release.STOP
    versions = {v for spec in self.stage for v in self.state.pools[spec].versions}
    return types.NodePlan(grants, self.release, tuple(sorted(versions)), wake_after=min(self.wake_delays, default=None))


def schedule(controller, node):
  return Allocator(controller, node).plan()
