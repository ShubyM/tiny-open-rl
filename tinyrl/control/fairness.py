"""Translate fleet GPU service into account shares, run order, and sampler admissions."""

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from tinyrl import types
from tinyrl.types import entry_sort_key


def saturation_level(caps, smaller, capacity, weights):
  """Find the weighted service level at which a GPU pool fills."""
  spans = [(weights[a], smaller[a], cap) for a, cap in caps.items() if cap > smaller[a]]

  def required(level):
    return sum(max(0, min(level * weight, cap) - local) for weight, local, cap in spans)

  # An account starts using the scarce pool after its smaller jobs saturate and stops at its total demand.
  # Between those endpoints the number of GPUs required grows linearly.
  levels = sorted({x / weight for weight, local, cap in spans for x in (local, cap)})
  above = bisect_right(levels, capacity, key=required)
  low, high = levels[above - 1] if above else 0, levels[above]
  return low + (high - low) * (capacity - required(low)) / (required(high) - required(low))


def entitlements(by_width, nodes, weights):
  """Grow unmet demand in proportion to weight until the fleet or a gang-capable pool fills."""
  caps = Counter()
  for accounts in by_width.values():
    caps.update(accounts)
  fleet = sum(nodes)
  pools = [(fleet, Counter())]
  if any(size % width for width in by_width for size in nodes):
    smaller = Counter(caps)
    # usable[n] is the most cards jobs at least this wide can occupy on an n-card host.
    usable = [0] * (max(nodes, default=0) + 1)
    for width, accounts in sorted(by_width.items(), reverse=True):
      smaller.subtract(accounts)
      for size in range(width, len(usable)):
        usable[size] = max(usable[size], usable[size - width] + width)
      capacity = sum(usable[n] for n in nodes)
      if capacity < fleet:
        pools.append((capacity, smaller.copy()))

  return divide(caps, pools, weights)


def divide(caps, pools, weights):
  """Freeze demand that needs the first saturated pool, then share the remaining capacity."""
  caps = caps.copy()
  weights = {a: max(1e-9, weights.get(a, 1)) for a in caps}
  while True:
    limits = [
      (saturation_level(caps, smaller, capacity, weights), smaller)
      for capacity, smaller in pools
      if sum(max(0, cap - smaller[a]) for a, cap in caps.items()) > capacity + 1e-9
    ]
    if not limits:
      return caps
    level, smaller = min(limits, key=lambda pair: pair[0])
    for a, cap in caps.items():
      caps[a] = min(cap, max(smaller[a], weights[a] * level))


@dataclass
class Budget:
  rates: dict
  credit: dict

  def __post_init__(self):
    self.capacity = sum(self.rates.values()) or 1

  def owed(self, account, work=0, committed=0):
    """GPU milliseconds still owed after sharing this much physical work."""
    return self.credit.get(account, 0) + work * self.rates.get(account, 0) / self.capacity - committed

  def after(self, used, weights):
    work = sum(used.values())
    active_weight = sum(max(1e-9, weights.get(a, 1)) for a in self.rates)
    current = {a: self.owed(a, work, used.get(a, 0)) for a in self.rates}
    for a in self.credit.keys() - self.rates.keys():
      weight = max(1e-9, weights.get(a, 1))
      if (debt := self.credit[a] + work * weight / (active_weight + weight)) < -1e-9:
        current[a] = debt
    return Budget(self.rates, current)


def account_turns(heads, account, service, budget, committed, work=0):
  """Yield the next account and its queue. Reprice it after the caller takes a worker or a sequence slot."""
  queues = defaultdict(deque)
  for rank, head in enumerate(rank_runs(heads, service)):
    queues[account(head.run)].append((rank, head))

  def priority(a):
    return round(-budget.owed(a, work, committed[a]), 3), queues[a][0][0], a

  eligible = [priority(a) for a in queues]
  heapify(eligible)
  while eligible:
    _, _, a = heappop(eligible)
    yield a, queues[a]
    if queues[a]:
      heappush(eligible, priority(a))


def rank_runs(heads, service):
  """Within a tenant, serve the least-used ready run, breaking ties by arrival."""
  return sorted(heads, key=lambda cmd: (service(cmd.run), entry_sort_key(cmd.entry_id), cmd.run))


def admit_samples(heads, queued, account, budget, service, spec, held, wave_ms):
  """Allocate sequence slots against the same GPU service budget as a whole worker turn."""
  versions = {c.version for c in held if c.version is not None or not spec.lora}
  counts = Counter(account(c.run) for c in held)
  slots = types.MAX_SEQS - len(held)
  per_slot = wave_ms / types.MAX_SEQS
  # The projection reserved the whole engine for held calls. Reprice them as part of the enlarged wave.
  refund = wave_ms / len(held) - per_slot if held else 0
  committed = Counter({a: -n * refund for a, n in counts.items()})
  extra_work = 0 if held else wave_ms
  # Open streams only for sessions that get a turn in this wave.
  admitted, streams = [], {}
  for a, ring in account_turns(heads, account, service, budget, committed, extra_work):
    if len(admitted) >= slots:
      break
    while ring:
      order, head = ring.popleft()
      if order not in streams:
        streams[order] = iter(queued(head))
      if (cmd := next(streams[order], None)) is None:
        continue
      if cmd.version is not None or not spec.lora:
        if cmd.version not in versions and len(versions) >= (types.MAX_LORAS if spec.lora else 1):
          continue
        versions.add(cmd.version)
      admitted.append(cmd)
      ring.append((order, head))
      committed[a] += per_slot
      break
  return admitted
