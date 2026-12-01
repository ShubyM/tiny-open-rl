"""Pure EEVDF fairness, waterfilling, sample admission, GPU block selection, and fleet placement (zero I/O)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import StrEnum

from tinyrl import types
from tinyrl.types import Role, WorkerSpec, entry_sort_key, getenv

QUANTUM_MS, MAX_QUANTUM_MS = getenv("QUANTUM_MS", 2000), getenv("MAX_QUANTUM_MS", 15000)
CYCLE_GRACE_S, REBALANCE_MS = getenv("CYCLE_GRACE_MS", 100) / 1000, getenv("REBALANCE_MS", 20_000)
SWITCH_BUDGET = max(0.01, float(getenv("SWITCH_BUDGET", 0.1)))
Demand = StrEnum("Demand", "IDLE READY FINISH_STEP")


@dataclass(frozen=True)
class Worker:
  gpus: int = 1
  exclusive: bool = False
  demand: Demand = Demand.READY
  current: tuple[int, ...] = ()
  bound: tuple[int, ...] = ()
  gang: bool = False
  hold_until: float = 0.0
  lag: float = 0.0
  gpu_ms: float = 0.0


@dataclass(frozen=True)
class Placed:
  node: str
  worker: str
  spec: WorkerSpec
  busy: bool = False
  lag: float = 0.0
  runs: int = 0


@dataclass(frozen=True)
class NodeStats:
  used: int
  exclusive: int
  spare: int
  load: float
  min_lag: float


def quantum_s(switch_s: float) -> float:
  return min(MAX_QUANTUM_MS / 1000, max(QUANTUM_MS / 1000, switch_s / SWITCH_BUDGET if switch_s else 0.0))


def waterfill(capacity: float, demand: dict[str, float], weights: dict[str, float] | None = None) -> dict[str, float]:
  """Weighted progressive max-min fair rates `r*[a] <= demand[a]` summing to `min(capacity, sum(demand))`."""
  rates, pending = {}, {a: float(d) for a, d in demand.items() if d > 0}
  weight = {a: max(1e-9, float((weights or {}).get(a, 1.0))) for a in pending}
  while pending:
    tw = sum(weight[a] for a in pending)
    level = min(pending[a] / weight[a] for a in pending)
    if level * tw >= capacity - 1e-9:
      return rates | {a: capacity * weight[a] / tw for a in pending}
    for a in [a for a in pending if pending[a] / weight[a] <= level + 1e-9]:
      rates[a] = pending.pop(a)
      capacity -= rates[a]
  return rates


def update_lag(lag, seen, service, capacity: float, demand, weights=None):
  """Advance each account's EEVDF lag from monotonic `service - seen` GPU-ms deltas."""
  next_lag, accts = dict(lag), lag.keys() | service.keys() | demand.keys()
  used = {a: max(0.0, service.get(a, 0.0) - seen.get(a, 0.0)) for a in accts}
  next_seen = seen | {a: max(seen.get(a, 0.0), tot) for a, tot in service.items()}
  rates = waterfill(max(capacity, 1.0), {a: max(demand.get(a, 0.0), float(used[a] > 0)) for a in accts}, weights)
  total_work, total_rate = sum(used.values()), sum(rates.values())
  if total_work > 0 and total_rate > 0:
    for a, r in rates.items():
      next_lag[a] = next_lag.get(a, 0.0) + total_work * (r / total_rate) - used[a]
    weight = {a: max(1e-9, float((weights or {}).get(a, 1.0))) for a in accts}
    aw = sum(weight[a] for a in rates)
    for a in next_lag.keys() - rates.keys():
      next_lag[a] = min(0.0, next_lag[a] + total_work * weight[a] / (aw + weight[a]))
  return {a: v for a, v in next_lag.items() if a in rates or v < -1e-9}, next_seen


def account_demand(runs, nodes: dict[str, int]) -> dict[str, float]:
  biggest, total, want = max(nodes.values(), default=0), sum(nodes.values()), {}
  for acct, spec, backlog in runs:
    if backlog <= 0 or spec.gpus > biggest:
      continue
    reps = min(total // spec.gpus, max(1, (backlog + types.MAX_SEQS - 1) // types.MAX_SEQS)) if spec.elastic else 1
    want[acct] = want.get(acct, 0.0) + reps * spec.gpus
  return want


def ready_lag(lag, seen, service, acct: str) -> float:
  return lag.get(acct, 0.0) - max(0.0, service.get(acct, 0.0) - seen.get(acct, 0.0))


def projected_lag(lag, seen, service, weights, runs, nodes, holds):
  if not holds:
    return lambda acct: ready_lag(lag, seen, service, acct)
  proj_svc = Counter(service)
  for acct, width in holds:
    proj_svc[acct] += width * QUANTUM_MS
  proj, _ = update_lag(lag, seen, proj_svc, float(sum(nodes.values())), account_demand(runs, nodes), weights)
  return lambda acct: proj.get(acct, 0.0)


def rank_runs(heads, lag_of, service) -> list[str]:
  earliest = {cmd.run: cmd for cmd in reversed(heads)}
  floor = min((service[r] for r in earliest if r in service), default=0.0)
  return [
    cmd.run
    for cmd in sorted(
      earliest.values(),
      key=lambda cmd: (round(-lag_of(cmd.run), 3), service.get(cmd.run, floor), entry_sort_key(cmd.entry_id)),
    )
  ]


def admit_samples(
  heads, queued, account, lag_of, service, version_of, slots, max_loras, in_flight=None, active_versions=()
):
  """Fill free sampler slots up to `max_loras`, equalizing in-flight slots across accounts."""
  if slots <= 0 or not heads:
    return []
  loaded, rings = {v for v in active_versions if v is not None}, {}
  for run in rank_runs(heads, lag_of, service):
    if pending := deque(queued(run, slots)):
      rings.setdefault(account(run), deque()).append((version_of(run), pending))

  def can_use(v):
    return v is None or v in loaded or len(loaded) < max_loras

  alloc, rank_idx, active = dict.fromkeys(rings, 0), {a: i for i, a in enumerate(rings)}, in_flight or {}
  out = {a: [] for a in rings}
  for _ in range(slots):
    if not (eligible := [a for a, ring in rings.items() if any(can_use(v) for v, _ in ring)]):
      break
    chosen = min(eligible, key=lambda a: (active.get(a, 0) + alloc[a], rank_idx[a]))
    ring = rings[chosen]
    while not can_use(ring[0][0]):
      ring.rotate(-1)
    ver, q = ring.popleft()
    if ver is not None:
      loaded.add(ver)
    out[chosen].append(q.popleft())
    alloc[chosen] += 1
    if q:
      ring.append((ver, q))
  return [cmd for cmds in out.values() for cmd in cmds]


def blocks(total: int, width: int) -> list[tuple[int, ...]]:
  if not 1 <= width <= total:
    return []
  step = width if total % width == 0 else 1
  return [tuple(range(s, s + width)) for s in range(0, total - width + 1, step)]


def plan_gpus(workers, total: int, now: float, occupied=frozenset(), locked=frozenset()):
  """Select non-overlapping GPU blocks on one node and the next contested quantum deadline."""
  held = occupied | locked | {g for w in workers.values() for g in w.current}
  gang_pinned = {g for w in workers.values() if w.gang for g in w.bound}
  excl_wait = any(w.exclusive and w.demand != Demand.IDLE and not w.current for w in workers.values())
  keep, deadlines = {}, []
  for name, w in workers.items():
    prot = bool(w.current) and w.demand != Demand.IDLE and not excl_wait
    if prot and w.hold_until > now:
      deadlines.append(w.hold_until)
    if w.current and (w.exclusive or (prot and (w.hold_until > now or w.demand == Demand.FINISH_STEP))):
      keep[name] = w.current
  taken = set(locked).union(*keep.values())
  excl_gpus = {g for n, b in keep.items() if workers[n].exclusive for g in b}
  reserved, waiting = set(), False

  def prio(n):
    w = workers[n]
    return (w.exclusive, round(w.lag, 3), round(-w.gpu_ms, 3), bool(w.current), n)

  pending = (n for n, w in workers.items() if n not in keep and w.demand != Demand.IDLE)
  for name in sorted(pending, key=prio, reverse=True):
    w = workers[name]
    opts = [w.bound] if w.bound else blocks(total, w.gpus)
    if free := [b for b in opts if taken.isdisjoint(b) and (b == w.current or reserved.isdisjoint(b))]:
      avoid = gang_pinned if w.exclusive else set()
      chosen = min(free, key=lambda b: (b != w.current, not avoid.isdisjoint(b), not held.isdisjoint(b)))
      keep[name] = chosen
      taken.update(chosen)
      if w.exclusive:
        excl_gpus.update(chosen)
    else:
      waiting = True
      if first := next((b for b in opts if excl_gpus.isdisjoint(b)), None):
        reserved.update(first)
  for name, w in workers.items():
    if w.current and taken.isdisjoint(w.current):
      keep[name] = w.current
  return keep, (min(deadlines, default=None) if waiting else None)


def sampler_replicas(spec: WorkerSpec, backlogs: list[int]) -> int:
  if spec.exclusive:
    return 1
  ready, cap = [c for c in backlogs if c > 0], types.MAX_LORAS if spec.lora else 1
  return max(1, (sum(ready) + types.MAX_SEQS - 1) // types.MAX_SEQS, (len(ready) + cap - 1) // cap)


def node_stats(node: str, total: int, placed: list[Placed], skip: str = "") -> NodeStats:
  on = [p for p in placed if p.node == node and p.worker != skip]
  used = sum(p.spec.gpus for p in on)
  excl = sum(p.spec.gpus for p in on if p.spec.exclusive)
  shared_busy = sum(p.spec.gpus for p in on if not p.spec.exclusive and p.busy)
  shared_cap = total - excl
  min_lag = min((p.lag for p in on if not p.spec.exclusive and p.busy), default=float("inf"))
  return NodeStats(used, excl, shared_cap - shared_busy, shared_busy / max(1, shared_cap), min_lag)


def can_host(
  node: str, nodes: dict[str, int], placed: list[Placed], spec: WorkerSpec, skip="", only_spare=False
) -> bool:
  if node not in nodes:
    return False
  st = node_stats(node, nodes[node], placed, skip=skip)
  return (st.used if only_spare else st.exclusive) + spec.gpus <= nodes[node]


def choose_node(spec, nodes, placed, *, near=frozenset(), owed_gpus=None, only_spare=False, prefer_cool=False):
  paired = spec.gpus * (2 if spec.role == Role.TRAINER and not spec.lora else 1)

  def rank(node: str) -> tuple:
    st = node_stats(node, nodes[node], placed)
    cool = (round(st.load, 6), round(st.min_lag, 3)) if prefer_cool else ()
    return (
      nodes[node] - st.used - (owed_gpus or {}).get(node, 0) < paired,
      node not in near,
      *cool,
      st.used / nodes[node],
      node,
    )

  cands = (n for n in sorted(nodes) if can_host(n, nodes, placed, spec, only_spare=only_spare))
  return min(cands, key=rank, default=None)


def rebalance_target(target: Placed, nodes: dict[str, int], placed: list[Placed]) -> str | None:
  if (
    target.spec.exclusive
    or not target.busy
    or target.node not in nodes
    or node_stats(target.node, nodes[target.node], placed).spare >= 0
  ):
    return None
  cands = {
    n: node_stats(n, nodes[n], placed)
    for n in sorted(nodes)
    if n != target.node and can_host(n, nodes, placed, target.spec)
  }
  if spare := [n for n, st in cands.items() if st.spare >= target.spec.gpus]:
    return min(spare, key=lambda n: (cands[n].used / nodes[n], n))
  without = node_stats(target.node, nodes[target.node], placed, skip=target.worker)
  cur_heat = (round(without.load, 6), round(without.min_lag, 3))
  cooler = [
    (round(st.load, 6), round(st.min_lag, 3), n)
    for n, st in cands.items()
    if target.lag - st.min_lag >= REBALANCE_MS - 1e-9 and (round(st.load, 6), round(st.min_lag, 3)) < cur_heat
  ]
  return min(cooler)[2] if cooler else None
