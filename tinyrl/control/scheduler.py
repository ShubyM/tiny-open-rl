"""Place queued work using observed GPU blocks, accepted claims, and measured account service."""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from functools import cache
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

  entitlement: float = 0
  min_lag: float = float("inf")
  anchor: tuple = ()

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
  """Rank ready calls, then choose an observed physical block by entitlement and the work a move requires."""

  def __init__(self, db, node):
    self.db, self.here, self.s, self.out = db, node, State(db, planning=True), NodePlan()
    self.actors = [w for w in self.s.procs.values() if w.node in self.s.nodes]
    self.reserved = set()
    workers, self.by_spec = defaultdict(list), defaultdict(list)
    self.occupants = {(w.node, g): w for w in self.actors for g in w.occupied()}
    self.ready = db.inbox.ready(self.s.jobs)
    self.fair, self.wait, self.moving = db.run_priorities(self.s), [], False
    self.capacity = sum(self.s.nodes.values())
    self.want = demand(self.s, self.capacity)
    rates = waterfill(self.capacity, self.want, self.s.weights)
    trainers = [r for r, u in self.s.jobs.items() if u.role == Role.TRAINER and self.s.backlog[r]]
    account_count = Counter(map(self.s.account, trainers))
    self.share = {
      r: rates[self.s.account(r)] / account_count[self.s.account(r)] for r in trainers if self.s.account(r) in rates
    }
    self.pool, self.limit = defaultdict(list), {}
    paired = {u.train_run for u in self.s.jobs.values() if u.train_run}
    self.spare = Counter(self.s.nodes)
    self.cache = {n: set(db.nodes[n].status.staged) | {None} for n in self.s.nodes}
    for r, u in self.s.jobs.items():
      if u.role == Role.SAMPLER:
        self.pool[u.spec].append(r)
    for w in self.actors:
      workers[w.node].append(w)
      self.by_spec[w.spec].append(w)
      w.anchor = w.occupied() or w.view.bound or tuple(range(self.s.nodes[w.node]))
      self.spare[w.node] -= len(w.occupied())
      if w.view.loaded and not w.spec.lora and paired.isdisjoint(w.view.loaded):
        self.spare[w.node] -= w.spec.gpus
      w.block = self.lease(w)
      if w.node == node and any(c.id not in w.view.holding for c in w.claims):
        self.reserved.update(w.occupied())
    for r, share in self.share.items():
      if (w := self.s.procs.get(self.s.home.get(r))) and w.anchor:
        w.entitlement += share
        w.min_lag = min(w.min_lag, self.s.ready_lag(r))

    # Occupied and parked bindings carry the promised share of their backlogged runs.
    @cache
    def price(node, block):
      cards = set(block)
      tenants = [w for w in workers[node] if w.entitlement and not cards.isdisjoint(w.anchor)]
      rent = sum(w.entitlement * len(cards.intersection(w.anchor)) / len(w.anchor) for w in tenants) / len(block)
      return rent, min((w.min_lag for w in tenants), default=float("inf"))

    self.price = price
    self.keep, stage = set(), set()
    for spec, runs in self.pool.items():
      depths = [self.s.backlog[r] for r in runs if self.s.backlog[r]]
      count = (
        max(1, ceil(sum(depths) / types.MAX_SEQS), ceil(len(depths) / (types.MAX_LORAS if spec.lora else 1)))
        if spec.elastic
        else 1
      )
      existing = sorted(self.by_spec[spec], key=lambda w: (w.node, w.worker))
      self.limit[spec] = count
      self.keep.update(w.worker for w in existing[:count])
      preferred = {w.node for w in existing}
      parents = {
        w.node
        for r in runs
        if (w := self.s.procs.get(self.s.home.get(self.s.jobs[r].train_run))) and self.spare[w.node] >= spec.gpus
      }
      sites = sorted(
        (n for n, g in self.s.nodes.items() if g >= spec.gpus),
        key=lambda n: (n not in preferred, n not in parents, -self.spare[n], n),
      )
      if self.here in sites[:count]:
        stage.update(v for r in runs for v in self.ready.get(r, {}) if v)
    self.out = replace(self.out, stage=tuple(sorted(stage)))

  def lease(self, w):
    v = w.view
    if w.claims or v.busy or w.spec.exclusive:
      return w.occupied()
    if not v.current:
      return ()
    ready = self.ready.keys() & set(self.pool.get(w.spec, v.loaded))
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

  def bids(self, r):
    spec = self.s.jobs[r].spec
    src = self.s.procs.get(self.s.home.get(r))
    owner = self.s.records[r].owner
    share = self.share.get(r, 0)
    anchored = src and src.anchor
    workers = self.workers_for(r)
    copies = self.by_spec[spec]
    parent = self.s.procs.get(self.s.home.get(self.s.jobs[r].train_run))
    for n, capacity in self.s.nodes.items():
      if not any(v in self.cache[n] for v in self.ready[r]):
        continue
      for block in blocks(capacity, spec.gpus):
        cards = set(block)
        taken = n == self.here and not self.reserved.isdisjoint(cards)
        # A reservation in this response leaves the incumbent eligible to wait for its next turn.
        if taken and not (anchored and src.node == n and src.anchor == block):
          continue
        occupants = {w for g in block if (w := self.occupants.get((n, g)))}
        usable = [
          w
          for w in workers
          if w
          and w.node == n
          and (not w.view.busy or w is src)
          and (not w.view.bound or w.view.bound == block)
          and (not w.occupied() or w.occupied() == block)
        ]
        w = min(usable, key=lambda actor: (actor is not src, actor not in occupants, actor.worker), default=None)
        if not w and (
          None not in workers
          or spec.role == Role.SAMPLER
          and len(copies) >= self.limit[spec]
          and (spec.exclusive or any(not self.cache[c.node].isdisjoint(self.ready[r]) for c in copies))
        ):
          continue
        others = occupants - {w}
        if any(o.spec.exclusive for o in others) or owner and src.spec.exclusive and (n != src.node or w != src):
          continue
        waiting = (
          taken
          or bool(w and w.view.busy)
          or any(o.block for o in others)
          or bool(w and w.claims and (spec.role == Role.TRAINER or len(w.claims) >= types.MAX_SEQS))
        )
        if owner and w is not src:
          if self.moving and n != src.node or any(c.run == r for c in src.claims):
            continue
          rebind = n == src.node and src.view.bound and src.view.bound != block
          if n == src.node and not rebind and (not src.view.loaded or others or set(src.occupied()) & set(block)):
            continue
          actions = {src.worker: Release.STOP if rebind else DetachRun(r)}
        else:
          actions = {o.worker: Release.PARK for o in others}
        value, floor = self.price(n, block)
        if anchored and n == src.node:
          value -= share * len(cards.intersection(anchored)) / (len(anchored) * len(block))
        staying = src and n == src.node and (w is src or not src.occupied() and not src.view.bound)
        penalty = bool(anchored and not staying and self.s.ready_lag(r) - floor <= REBALANCE_MS)
        room = not anchored and share and not spec.lora and self.spare[n] < 2 * spec.gpus
        paired = parent and not copies and self.spare[parent.node] >= spec.gpus and n != parent.node
        snap = self.s.records[r].snapshot
        restored = not snap or w and getattr(w.view.loaded.get(r), "snapshot", None) == snap
        locality = bool(paired or room), round(value, 6) if share else 0, penalty, floor if anchored else 0
        setup = bool(actions), w is None, not restored, bool(w and w.occupied() != block)
        disruption = spec.exclusive and any(
          w.node == n and w.spec.gpus > 1 and set(block).intersection(w.view.bound) for w in self.actors
        )
        price = locality, waiting, setup, disruption, n != self.here, n, block
        yield price, n, block, w, actions, waiting

  def plan(self):
    capacity = self.s.nodes.get(self.here, 0)
    groups = defaultdict(deque)
    heads = [next(iter(q.values())) for q in self.ready.values()]
    for position, r in enumerate(rank_runs(heads, lambda _: 0, self.fair)):
      groups[self.s.jobs[r].exclusive, self.s.account(r)].append((position, r))
    lag = None

    def priority(group):
      position, run = groups[group][0]
      return not group[0], round(-lag(run), 3), position

    while groups and len(self.reserved) < capacity:
      if lag is None:
        lag = projected_lag(self.s, self.actors, self.capacity, self.want)

      group = min(groups, key=priority)
      _, r = groups[group].popleft()
      if not groups[group]:
        del groups[group]
      pick = min(self.bids(r), key=lambda x: x[0], default=None)
      if not pick:
        continue
      _, n, block, w, actions, wait = pick
      src = self.s.records[r].owner
      if src and src[1] == self.here and n != self.here and not self.moving:
        self.out.release[src[0]] = DetachRun(r)
        self.moving = True
      if n != self.here:
        continue
      protected = {g for w in self.actors if w.node == n and not w.claims for g in w.block} if wait else set()
      self.reserved.update(set(block) - protected)
      if wait:
        continue
      if actions:
        self.out.release.update(actions)
        continue
      w = w or self.open_slot(n, r)
      owner = w.worker, n, self.db.nodes[n].boot_id
      if w.spec.role == Role.TRAINER:
        requests = self.ready[r].values()
      else:
        heads = [
          c
          for k in self.pool[w.spec]
          if (c := next((c for v, c in self.ready.get(k, {}).items() if v in self.cache[n]), None))
        ]
        active = [c for actor in self.by_spec[w.spec] for c in actor.claims]
        requests = admit_samples(heads, self.db.inbox.queued, self.s.account, lag, self.fair, w.spec, w.claims, active)
      batch = [accepted for c in requests if (accepted := self.db.reserve(c, owner, block))]
      if batch:
        if not w.view.spec and not w.claims:
          self.db.record_event(Ev.PLACED, {"proc": w.worker, "node": n, "rule": "place.new"})
        if w.spec.role == Role.TRAINER and self.s.home.get(r) != w.worker:
          self.db.record_event(Ev.ASSIGNED, {"run": r, "proc": w.worker})
        w.claims.extend(batch)
        w.block = block
        if w not in self.by_spec[w.spec]:
          self.actors.append(w)
          self.by_spec[w.spec].append(w)
        self.occupants.update({(n, g): w for g in block})
        lag = None
    for w in self.actors:
      if w.node != self.here:
        continue
      if w.claims:
        owed = (c for c in w.claims if c.id not in w.view.holding)
        work = tuple(self.db.inbox.work(c, None if c.sample else self.s.jobs[c.run]) for c in owed)
        if work:
          self.out.grants.append(Grant(w.worker, w.spec, w.occupied(), work))
      elif invalid := w.view.loaded.keys() - self.s.jobs.keys():
        self.out.release[w.worker] = DetachRun(min(invalid))
      elif w.view.spec and not w.view.loaded and w.worker not in self.keep:
        self.out.release[w.worker] = Release.STOP
    return replace(self.out, wake_after=min(self.wait, default=None))


def schedule(db, node):
  return Match(db, node).plan()
