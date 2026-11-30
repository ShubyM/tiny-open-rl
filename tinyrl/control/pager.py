"""Default swappable fleet scheduler: emits level-triggered `NodePlan`s and claims train/sample work."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from tinyrl import types
from tinyrl.control import policy
from tinyrl.types import Op, RequestState, Role, RunState, RunStatus, WorkerGoal, WorkerSpec


@dataclass
class Timing:
  resumed_at: float = 0.0
  hold_until: float = 0.0
  idle_until: float = 0.0
  park_s: float = 0.0
  gpu_ms: float = 0.0


_TIMING: dict[tuple[str, str], Timing] = {}


def timing(node_id: str, wid: str) -> Timing:
  if (t := _TIMING.get(key := (node_id, wid))) is None:
    _TIMING[key] = t = Timing()
  return t


@dataclass
class FleetView:
  nodes: dict
  cap: dict[str, int]
  runs: dict[str, RunState]
  q_counts: dict[str, int]
  pending: dict[str, dict[str, RequestState]]
  active: dict[tuple[str, str], list]
  s_runs: dict[WorkerSpec, list[str]]
  placed: dict[tuple[str, str], policy.Worker]  # non-evicting workers and their assigned runs


def sample_heads(v: FleetView, spec: WorkerSpec, staged: set[str], active: list = ()) -> dict[str, RequestState]:
  versions = {it.version for it in active if it.version is not None}
  allowed = staged | {None}
  if not spec.lora and active:
    allowed &= {active[0].version}
  elif len(versions) >= types.MAX_LORAS:
    allowed &= versions | {None}
  return {
    rid: item
    for rid in v.s_runs.get(spec, ())
    if (item := next((it for it in v.pending.get(rid, {}).values() if it.version in allowed), None)) is not None
  }


def _worker(node, wid: str, spec: WorkerSpec, active: list) -> policy.Worker:
  w = node.workers.get(wid)
  block = active[0].gpus if active else ()
  return policy.Worker(
    spec,
    current=w.gpus if w and w.gpus else block,
    bound=w.bound if w and w.bound else (block if not spec.movable else ()),
  )


def _detaching(node, v: FleetView) -> set[tuple[str, str]]:
  return {
    (wid, rid)
    for (nid, wid), goal in v.placed.items()
    if nid == node.id and (w := node.workers.get(wid)) is not None
    for rid in w.loaded.keys() - set(goal.keep_runs)
    if (tr := v.runs.get(rid)) is not None and tr.status == RunStatus.LIVE and tr.owner == (wid, node.id, node.boot_id)
  }


def build_view(ctrl, nodes: dict, accounts: tuple) -> FleetView:
  service, lag, seen, _ = accounts
  cap = {nid: n.gpus for nid, n in nodes.items()}
  runs = ctrl.db.runs()
  q_counts = Counter(ctrl.db.queue_counts() | ctrl.db.queue_counts(sample=True))
  pending, claimed = ctrl.db.scheduling_requests()
  pending = {rid: queue for rid, queue in pending.items() if rid in runs}

  active: dict[tuple[str, str], list] = {}
  for tc in claimed:
    if tc.owner and (n := nodes.get(tc.owner[1])) is not None and n.boot_id == tc.owner[2]:
      active.setdefault((tc.owner[1], tc.owner[0]), []).append(tc)

  placed: dict[tuple[str, str], policy.Worker] = {}
  for nid, n in nodes.items():
    evicting = n.evicting
    for wid, w in itertools.chain(n.workers.items(), n.plan.workers.items()):
      if wid not in evicting:
        placed.setdefault((nid, wid), _worker(n, wid, w.spec, active.get((nid, wid), ())))
    for (tnid, wid), tcs in active.items():
      if tnid == nid and wid not in evicting and (tr := runs.get(tcs[0].cmd.run)):
        placed.setdefault((nid, wid), _worker(n, wid, tr.run.spec, tcs))

  s_runs: dict[WorkerSpec, list[str]] = {}
  for rid, ep in sorted(runs.items()):
    if ep.run.role == Role.SAMPLER and (not ep.run.spec.train_run or ep.run.spec.train_run in runs):
      s_runs.setdefault(ep.run.spec, []).append(rid)

  for rid, tr in sorted(runs.items()):
    if tr.owner:
      wid, nid, bid = tr.owner
      if (p := placed.get((nid, wid))) is not None and p.spec.role == Role.TRAINER and nodes[nid].boot_id == bid:
        goal = nodes[nid].plan.workers.get(wid)
        if goal is None or rid in goal.keep_runs:
          placed[nid, wid] = replace(p, keep_runs=p.keep_runs + (rid,))

  s_runs = {
    s: s_runs[s] for s in sorted(s_runs, key=lambda s: (s.base, s.lora, s.exclusive, s.train_run or "", s.gpus))
  }

  def rlag(rid: str) -> float:
    return policy.ready_lag(lag, seen, service, ctrl.account(rid, runs))

  for loc, p in placed.items():
    owned = s_runs.get(p.spec, ()) if p.spec.role == Role.SAMPLER else p.keep_runs
    ready = [r for r in owned if q_counts.get(r, 0) > 0]
    placed[loc] = replace(
      p, demand=policy.Demand.READY if ready else policy.Demand.IDLE, lag=max(map(rlag, ready), default=0.0)
    )

  return FleetView(nodes, cap, runs, q_counts, pending, active, s_runs, placed)


def evict_workers(v: FleetView) -> None:
  """Mark excess samplers and invalid, blocked, idle, or imbalanced trainers for eviction/detach."""

  def rank(loc: tuple[str, str]) -> tuple:
    nid, wid = loc
    busy = bool(v.active.get(loc))
    return (wid not in v.nodes[nid].workers, not busy, loc)

  keep = {
    loc
    for spec, runs in v.s_runs.items()
    for loc in sorted((k for k, p in v.placed.items() if p.spec == spec), key=rank)[
      : policy.sampler_replicas(spec, [v.q_counts[r] for r in runs])
    ]
  }
  saving = sum(len(n.evicting) + len(_detaching(n, v)) for n in v.nodes.values())

  for nid, node in v.nodes.items():
    excl = {g for (m, wid), p in v.placed.items() if m == nid and p.spec.exclusive for g in p.current}
    wids = sorted(wid for m, wid in v.placed if m == nid)
    for wid in wids:
      loc = (nid, wid)
      if v.active.get(loc):
        continue
      placed = v.placed[loc]
      sp = placed.spec
      reported = node.workers.get(wid)
      is_tr = sp.role == Role.TRAINER
      owned = placed.keep_runs if is_tr else v.s_runs.get(sp, ())
      ready = [r for r in owned if v.q_counts.get(r, 0) > 0]
      all_p = v.placed
      can_move = sp.gpus == 1 or any(policy.can_host(o, v.cap, all_p, sp) for o in v.cap if o != nid)
      squeezed = not policy.can_host(nid, v.cap, all_p, sp, skip=wid) and can_move
      gpus = reported.gpus if reported else ()
      bound = reported.bound if reported else ()
      can_rebind = not is_tr or (bool(ready) and any(excl.isdisjoint(b) for b in policy.blocks(node.gpus, sp.gpus)))
      blocked = not gpus and bool(bound) and not excl.isdisjoint(bound) and can_rebind
      drop = (
        sp.gpus > node.gpus
        or squeezed
        or blocked
        or ((not owned and reported is not None) if is_tr else (loc not in keep))
      )

      if not drop and is_tr and sp.shareable:
        st = policy.node_stats(nid, node.gpus, all_p)
        has_peer = any(p.spec == sp and o != loc for o, p in v.placed.items())
        no_spare = st.spare < 0 and not any(policy.node_stats(m, g, all_p).spare >= sp.gpus for m, g in v.cap.items())
        drop = has_peer and ((not ready and st.used > node.gpus) or no_spare)
        if not drop and len(ready) >= 2 and not saving:
          if policy.choose_node(sp, v.cap, all_p, only_spare=True):
            target = ready[-1]
            v.placed[loc] = replace(placed, keep_runs=tuple(r for r in owned if r != target))
            saving += 1
            continue

      if not drop and is_tr and not saving and policy.rebalance_target(loc, v.cap, all_p):
        drop, saving = True, saving + 1
      if drop:
        v.placed.pop(loc, None)


def place_workers(ctrl, v: FleetView, accounts: tuple) -> dict[str, tuple[str, ...]]:
  """Assign unowned ready runs, scale sampler pools, and return per-node desired checkpoint staging."""
  service, lag, seen, _ = accounts
  sampled = {ep.run.train_run for ep in v.runs.values() if ep.run.role == Role.SAMPLER and ep.run.train_run}
  spares = {
    loc
    for loc, p in v.placed.items()
    if p.spec.role == Role.TRAINER
    and not p.keep_runs
    and loc[1] not in v.nodes[loc[0]].workers
    and not v.active.get(loc)
  }

  def rlag(rid: str) -> float:
    return policy.ready_lag(lag, seen, service, ctrl.account(rid, v.runs))

  def pick(spec: WorkerSpec, **kw) -> str | None:
    owed: dict[str, int] = {}
    for (nid, _), p in v.placed.items():
      if p.spec.role == Role.TRAINER and not p.spec.lora and p.keep_runs and not (sampled & set(p.keep_runs)):
        owed[nid] = owed.get(nid, 0) + p.spec.gpus
    return policy.choose_node(
      spec, v.cap, {loc: p for loc, p in v.placed.items() if loc not in spares}, owed_gpus=owed, **kw
    )

  def add(nid: str, spec: WorkerSpec, busy: bool, lg: float = 0.0, runs: tuple[str, ...] = ()) -> str:
    wid = ctrl.alloc_worker_id(nid)
    v.placed[nid, wid] = policy.Worker(
      spec, policy.Demand.READY if busy else policy.Demand.IDLE, lag=lg, keep_runs=runs
    )
    return wid

  for rid, tr in sorted(v.runs.items()):
    if tr.run.role != Role.TRAINER or tr.owner is not None or not v.pending.get(rid):
      continue
    spec = tr.run.spec
    compat = [loc for loc in sorted(v.placed) if spec.shareable and loc not in spares and v.placed[loc].spec == spec]
    idle = [loc for loc in compat if not any(v.q_counts.get(r, 0) > 0 for r in v.placed[loc].keep_runs)]
    spare_n = pick(spec, only_spare=True) if spec.shareable else None
    if compat and (idle or not spare_n):
      chosen = min(idle or compat, key=lambda loc: (len(v.placed[loc].keep_runs), loc))
    elif target := (spare_n or pick(spec, prefer_cool=True)):
      if (
        reused := next((loc for loc in sorted(spares) if loc[0] == target and v.placed[loc].spec == spec), None)
      ) is not None:
        spares.remove(reused)
        chosen = reused
      else:
        add(target, spec, True, rlag(rid), (rid,))
        continue
    else:
      continue
    cur = v.placed[chosen]
    v.placed[chosen] = replace(
      cur, demand=policy.Demand.READY, lag=max(cur.lag, rlag(rid)), keep_runs=cur.keep_runs + (rid,)
    )

  for loc in spares:
    del v.placed[loc]

  stage: dict[str, set[str]] = {}
  for spec, runs in v.s_runs.items():
    parents = (v.runs.get(v.runs[r].run.train_run or "") for r in runs)
    near = {p.owner[1] for p in parents if p and p.owner and p.owner[1] in v.cap}
    pool = sorted(loc for loc, p in v.placed.items() if p.spec == spec)
    if not pool and (target := pick(spec, near=near)):
      pool.append((target, add(target, spec, any(v.q_counts[r] for r in runs))))
    want = policy.sampler_replicas(spec, [v.q_counts[r] for r in runs])
    while len(pool) < want and (target := pick(spec, near=near, only_spare=True)):
      pool.append((target, add(target, spec, True)))
    vers = {it.version for r in runs for it in v.pending.get(r, {}).values() if it.version}
    for nid, _ in pool:
      stage.setdefault(nid, set()).update(vers - v.nodes[nid].staged)
  return {nid: tuple(sorted(vers)) for nid, vers in stage.items()}


def plan_node(v: FleetView, nid: str, node, lag_of: Callable, now: float):
  inputs = {wid: w for (m, wid), w in v.placed.items() if m == nid}
  occupied = {g for wid, w in node.workers.items() if wid not in inputs for g in w.gpus}
  detaching, dl = {wid for wid, _ in _detaching(node, v)}, []
  for wid, w in inputs.items():
    sp, active, wt = w.spec, v.active.get((nid, wid), ()), timing(nid, wid)
    if active or wid in detaching:
      demand, ready = policy.Demand.RUNNING, set()
      if sp.role == Role.SAMPLER and active and len(active) < types.MAX_SEQS:
        ready = set(sample_heads(v, sp, node.staged, active))
    elif sp.role == Role.TRAINER:
      heads = {r: next(iter(v.pending[r].values())) for r in w.keep_runs if v.pending.get(r)}
      in_grace = bool(w.current and wt.idle_until > now)
      if in_grace:
        dl.append(wt.idle_until)
      loaded = node.workers[wid].loaded if wid in node.workers else {}
      fin = any(
        og and ((r in heads and heads[r].cmd.op == Op.OPTIM_STEP) or (not heads and in_grace))
        for r, og in loaded.items()
      )
      demand = policy.Demand.FINISH_STEP if fin else (policy.Demand.READY if heads or in_grace else policy.Demand.IDLE)
      ready = set(heads)
    else:
      ready = set(sample_heads(v, sp, node.staged))
      demand = policy.Demand.READY if ready else policy.Demand.IDLE
    inputs[wid] = v.placed[nid, wid] = replace(
      w,
      demand=demand,
      ready=frozenset(ready),
      lag=max(map(lag_of, ready), default=-wt.gpu_ms),
      hold_until=wt.hold_until,
      gpu_ms=wt.gpu_ms,
    )

  keep, wake_at = policy.plan_gpus(inputs, node.gpus, now, occupied)
  if wake_at is not None:
    dl.append(wake_at)
  contended = any(w.demand != policy.Demand.IDLE and wid not in keep for wid, w in inputs.items())
  cands = []
  for wid, block in keep.items():
    w = inputs[wid]
    if (
      not block
      or not w.ready
      or (w.demand == policy.Demand.RUNNING and contended)
      or (w.current and w.current != block)
    ):
      continue
    if any(not set(o.gpus).isdisjoint(block) for oid, o in node.workers.items() if oid != wid):
      continue
    cands.append(((*policy.priority(w), nid, wid), (nid, wid), block))
  return keep, dl, cands


def grant_worker(ctrl, v: FleetView, loc: tuple[str, str], block: tuple[int, ...], fair, lag_of, now) -> bool:
  nid, wid = loc
  node, w = v.nodes[nid], v.placed[loc]
  sp = w.spec

  if sp.role == Role.TRAINER:
    heads = [next(iter(v.pending[r].values())).cmd for r in w.keep_runs if v.pending.get(r)]
    if not heads:
      return False
    chosen = policy.rank_runs(heads, lag_of, fair)[0]
    tc = next(iter(v.pending[chosen].values()))
    if not ctrl.claim_train(node, wid, block, v.runs[chosen], tc):
      return False
    v.runs[chosen] = replace(v.runs[chosen], owner=(wid, node.id, node.boot_id))
    claimed = [tc._replace(owner=(wid, node.id, node.boot_id), gpus=block)]
  else:
    asp = v.active.get(loc, [])
    first = sample_heads(v, sp, node.staged, asp)
    ver_of = {r: it.version for r, it in first.items()}

    def queued(rid: str, limit: int):
      return itertools.islice((it.cmd for it in v.pending[rid].values() if it.version == ver_of[rid]), limit)

    fly: dict[str, int] = {}
    for items in v.active.values():
      if v.runs[items[0].cmd.run].run.spec == sp:
        for it in items:
          a = ctrl.account(it.cmd.run, v.runs)
          fly[a] = fly.get(a, 0) + 1
    batch = policy.admit_samples(
      [it.cmd for it in first.values()],
      queued,
      lambda r: ctrl.account(r, v.runs),
      lag_of,
      fair,
      ver_of.get,
      types.MAX_SEQS - len(asp),
      types.MAX_LORAS if sp.lora else 1,
      fly,
      {it.version for it in asp if it.version is not None},
    )
    claimed = ctrl.claim_samples(node, wid, block, [v.pending[c.run][c.request_id] for c in batch])
  if not claimed:
    return False
  if block and w.current != block:
    wt = timing(node.id, wid)
    wt.resumed_at, wt.hold_until = now, now + policy.QUANTUM_MS / 1000
  v.placed[loc] = replace(w, current=block, bound=w.bound or (block if not sp.movable else ()))
  v.active.setdefault(loc, []).extend(claimed)
  for item in claimed:
    del v.pending[item.cmd.run][item.cmd.request_id]
  return True


def worker_holds(ctrl, v: FleetView, loc: tuple[str, str]) -> list[tuple[str, float]]:
  if (placed := v.placed.get(loc)) is None or not (active := v.active.get(loc)):
    return []
  width = len(active[0].gpus) or placed.spec.gpus
  counts = Counter(ctrl.account(it.cmd.run, v.runs) for it in active)
  return [(a, width * c / len(active)) for a, c in counts.items()]


def on_done(node_id: str, wid: str, *, is_train: bool, gpu_ms: float, duration_s: float, now: float) -> None:
  wt = timing(node_id, wid)
  wt.gpu_ms += gpu_ms
  if duration_s > 0 and wt.park_s > 0:
    wt.hold_until = max(wt.hold_until, wt.resumed_at + policy.quantum_s(wt.park_s + duration_s))
  if is_train:
    wt.idle_until = now + policy.CYCLE_GRACE_S


def on_park(node_id: str, wid: str, duration_s: float) -> None:
  wt = timing(node_id, wid)
  wt.park_s, wt.hold_until, wt.idle_until = duration_s, 0.0, 0.0


def schedule(ctrl, now: float) -> tuple[dict[str, dict[str, WorkerGoal]], dict[str, tuple[str, ...]], list[float]]:
  """Compute level-triggered `WorkerGoal`s + staging for healthy nodes and claim ready work."""
  if now >= ctrl.lag_due:
    ctrl.lag_due = now + ctrl.tick_s
    ctrl.advance_lag()
  accounts = ctrl.db.load_accounts()
  service, lag, seen, weights = accounts
  nodes = ctrl.healthy_nodes()
  v = build_view(ctrl, nodes, accounts)
  evict_workers(v)
  stage_map = place_workers(ctrl, v, accounts)

  fair = {r: ctrl.fair_ms.get(r, 0.0) for r, count in v.q_counts.items() if count}
  demand = ctrl.demand_runs(v.runs, v.q_counts)
  holds = {loc: sh for loc in v.placed if (sh := worker_holds(ctrl, v, loc))}

  keeps, final_dl = {}, []
  while True:
    flat = [sh for shares in holds.values() for sh in shares]
    lag_acct = policy.projected_lag(lag, seen, service, weights, demand, v.cap, flat)

    def lag_of(rid: str, fn=lag_acct) -> float:
      return fn(ctrl.account(rid, v.runs))

    cands, keeps, final_dl = [], {}, []
    for nid, node in nodes.items():
      keeps[nid], dl, nc = plan_node(v, nid, node, lag_of, now)
      final_dl.extend(dl)
      cands.extend(nc)

    cands.sort(key=lambda e: e[0], reverse=True)
    for _, loc, block in cands:
      if grant_worker(ctrl, v, loc, block, fair, lag_of, now):
        holds[loc] = worker_holds(ctrl, v, loc)
        break
    else:
      break

  goals: dict[str, dict[str, WorkerGoal]] = {nid: {} for nid in nodes}
  for (nid, wid), p in sorted(v.placed.items()):
    want_gpus = keeps.get(nid, {}).get(wid, ())
    goals[nid][wid] = WorkerGoal(p.spec, want_gpus, tuple(sorted(p.keep_runs)))

  live_keys = set(v.placed) | {(nid, wid) for nid, n in ctrl.nodes.items() for wid in n.workers}
  for key in [k for k in _TIMING if k not in live_keys]:
    _TIMING.pop(key, None)

  return goals, stage_map, final_dl


schedule.on_done = on_done
schedule.on_park = on_park
