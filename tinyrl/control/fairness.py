"""Translate fleet GPU service into account shares, run order, and sampler admissions."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from heapq import heapify, heappop, heappush

from tinyrl import types
from tinyrl.types import Cmd, entry_sort_key


def waterfill(capacity: float, demand: dict[str, float], weights: dict[str, float] | None = None) -> dict[str, float]:
  """Weighted progressive max-min fair rates `r*[a] <= demand[a]` summing to `min(capacity, sum(demand))`."""
  rates = {}
  pending = {a: float(d) for a, d in demand.items() if d > 0}
  weight = {a: max(1e-9, float((weights or {}).get(a, 1.0))) for a in pending}
  while pending:
    total_weight = sum(weight[a] for a in pending)
    level = min(pending[a] / weight[a] for a in pending)
    if level * total_weight >= capacity - 1e-9:
      return rates | {a: capacity * weight[a] / total_weight for a in pending}
    for a in [a for a in pending if pending[a] / weight[a] <= level + 1e-9]:
      rates[a] = pending.pop(a)
      capacity -= rates[a]
  return rates


def update_lag(lag: dict, seen: dict, service: dict, cap: float, demand: dict, weights: dict | None = None):
  """Add each account's share of newly billed GPU-ms and subtract the GPU-ms it actually received."""
  lag = dict(lag)
  accounts = lag.keys() | service.keys() | demand.keys()
  used = {a: max(0.0, service.get(a, 0.0) - seen.get(a, 0.0)) for a in accounts}
  seen = seen | {a: max(seen.get(a, 0.0), v) for a, v in service.items()}
  rates = waterfill(max(cap, 1.0), {a: max(demand.get(a, 0), float(used[a] > 0)) for a in accounts}, weights)
  work, total_rate = sum(used.values()), sum(rates.values())
  if work > 0 and total_rate > 0:
    for a, rate in rates.items():
      lag[a] = lag.get(a, 0.0) + work * (rate / total_rate) - used[a]
    # Idle accounts repay negative debt as active peers run, without banking positive credit.
    weight = {a: max(1e-9, float((weights or {}).get(a, 1.0))) for a in accounts}
    active_weight = sum(weight[a] for a in rates)
    for a in lag.keys() - rates.keys():
      lag[a] = min(0.0, lag[a] + work * weight[a] / (active_weight + weight[a]))
  return {a: v for a, v in lag.items() if a in rates or v < -1e-9}, seen


def rank_runs(heads: list[Cmd], ready_lag, service: dict[str, float], exclusive=lambda r: False) -> list[str]:
  """Order ready runs by account EEVDF lag, least per-run service, then numeric arrival order."""
  ready = {cmd.run: cmd for cmd in reversed(heads)}
  floor = min((service[run] for run in ready if run in service), default=0.0)

  def key(cmd):
    return (
      not exclusive(cmd.run),
      round(-ready_lag(cmd.run), 3),
      service.get(cmd.run, floor),
      entry_sort_key(cmd.entry_id),
      cmd.run,
    )

  return [c.run for c in sorted(ready.values(), key=key)]


def admit_samples(heads, queued, account, ready_lag, service, spec, held, active):
  """Split this engine's available sequence slots across accounts and compatible immutable weights."""
  groups = defaultdict(deque)
  streams = {head.cmd.run: head for head in heads}
  for r in rank_runs([h.cmd for h in heads], ready_lag, service):
    groups[account(r)].append(iter(queued(streams[r])))
  versions = {c.version for c in held if c.version is not None or not spec.lora}
  counts = Counter(account(c.cmd.run) for c in active)
  slots = types.MAX_SEQS - len(held)
  priority = [(counts.get(a, 0), i, a) for i, a in enumerate(groups)]
  heapify(priority)
  admitted = {a: [] for a in groups}
  while slots > 0 and priority:
    count, order, a = heappop(priority)
    while ring := groups[a]:
      commands = ring.popleft()
      if (cmd := next(commands, None)) is None:
        continue
      if cmd.version is not None or not spec.lora:
        if cmd.version not in versions and len(versions) >= (types.MAX_LORAS if spec.lora else 1):
          continue
        versions.add(cmd.version)
      admitted[a].append(cmd)
      slots -= 1
      ring.append(commands)
      heappush(priority, (count + 1, order, a))
      break
  return [cmd for group in admitted.values() for cmd in group]
