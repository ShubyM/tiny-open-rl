"""Default swappable fleet scheduler: emits level-triggered `NodePlan`s and claims train/sample work."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, replace

from tinyrl import types
from tinyrl.control import policy
from tinyrl.types import Op, Role, RunStatus, TrainCmd, TrainingRun, WorkerGoal, WorkerSpec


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
  tr_map: dict[str, TrainingRun]
  q_counts: dict[str, int]
  tr_heads: dict[str, TrainCmd]
  active: dict[tuple[str, str], list]
  s_runs: dict[WorkerSpec, list[str]]
  placed: dict[tuple[str, str], policy.Placed]  # non-evicting workers and their assigned runs


def eligible_stage(spec: WorkerSpec, active: list, staged: set[str]) -> tuple[set[str], bool]:
  if spec.lora:
    vers = {it.version for it in active if it.version is not None}
    return (staged if len(vers) < types.MAX_LORAS else (staged & vers)), True
  if not active:
    return staged, True
  v = active[0].version
  return ({v} & staged if v is not None else set()), v is None


def _worker_gpus(node, wid: str, active: list) -> tuple[int, ...]:
  if (w := node.workers.get(wid)) is not None and w.gpus:
    return w.gpus
  return active[0].gpus if active else ()


def _worker_bound(node, wid: str, spec: WorkerSpec, active: list) -> tuple[int, ...]:
  if (w := node.workers.get(wid)) is not None and w.bound:
    return w.bound
  return active[0].gpus if active and not spec.movable else ()


def _detaching(node, tr_map: dict[str, TrainingRun]) -> set[tuple[str, str]]:
  return {
    (wid, rid)
    for wid, goal in node.plan.workers.items()
    if (w := node.workers.get(wid)) is not None
    for rid in w.loaded.keys() - set(goal.keep_runs)
    if (tr := tr_map.get(rid)) is not None and tr.status == RunStatus.LIVE and tr.owner == (wid, node.id, node.boot_id)
  }


def build_view(ctrl, nodes: dict, accounts: tuple) -> FleetView:
  service, lag, seen, _ = accounts
  cap = {nid: n.gpus for nid, n in nodes.items()}
  tr_list = ctrl.db.list_runs(live_only=True)
  tr_map = {tr.run.id: tr for tr in tr_list}
  q_counts = ctrl.db.queue_counts()
  tr_heads: dict[str, TrainCmd] = {}
  for rid, cnt in q_counts.items():
    if cnt > 0 and rid in tr_map and (h := ctrl.db.head_command(rid)) is not None and h.owner is None:
      tr_heads[rid] = h

  active: dict[tuple[str, str], list] = {}
  for tc in ctrl.db.claimed_commands():
    if tc.owner and (n := nodes.get(tc.owner[1])) is not None and n.boot_id == tc.owner[2]:
      active.setdefault((tc.owner[1], tc.owner[0]), []).append(tc)

  for nid, n in nodes.items():
    for _, it in ctrl.samples.active_for_node(nid, n.boot_id):
      active.setdefault((nid, it.owner[0]), []).append(it)

  placed: dict[tuple[str, str], policy.Placed] = {}
  for nid, n in nodes.items():
    evicting = n.evicting
    for wid, w in itertools.chain(n.workers.items(), n.plan.workers.items()):
      if wid not in evicting:
        placed.setdefault((nid, wid), policy.Placed(nid, wid, w.spec))
    for (tnid, wid), tcs in active.items():
      if tnid == nid and wid not in evicting and (tr := tr_map.get(tcs[0].cmd.run)):
        placed.setdefault((nid, wid), policy.Placed(nid, wid, tr.run.spec))

  s_runs: dict[WorkerSpec, list[str]] = {}
  for rid, ep in sorted(ctrl.samples.endpoints.items()):
    if ep.live and (not ep.run.spec.train_run or ep.run.spec.train_run in tr_map):
      s_runs.setdefault(ep.run.spec, []).append(rid)

  for rid, tr in sorted(tr_map.items()):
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
    return policy.ready_lag(lag, seen, service, ctrl.account(rid, tr_map))

  for loc, p in placed.items():
    if p.spec.role == Role.SAMPLER:
      owned = s_runs.get(p.spec, ())
      ready = [r for r in owned if ctrl.samples.endpoints[r].queue]
    else:
      ready = [r for r in p.keep_runs if q_counts.get(r, 0) > 0]
    placed[loc] = replace(p, busy=bool(ready), lag=max(map(rlag, ready), default=0.0))

  return FleetView(nodes, cap, tr_map, q_counts, tr_heads, active, s_runs, placed)


def evict_workers(ctrl, v: FleetView) -> None:
  """Mark excess samplers and invalid, blocked, idle, or imbalanced trainers for eviction/detach."""

  def rank(loc: tuple[str, str]) -> tuple:
    nid, wid = loc
    busy = bool(v.active.get(loc))
    return (wid not in v.nodes[nid].workers, not busy, loc)

  keep = {
    loc
    for spec, runs in v.s_runs.items()
    for loc in sorted((k for k, p in v.placed.items() if p.spec == spec), key=rank)[
      : policy.sampler_replicas(spec, [len(ctrl.samples.endpoints[r].queue) for r in runs])
    ]
  }
  saving = sum(len(n.evicting) + len(_detaching(n, v.tr_map)) for n in v.nodes.values())

  for nid, node in v.nodes.items():
    excl = {
      g
      for (m, wid), p in v.placed.items()
      if m == nid and p.spec.exclusive
      for g in _worker_gpus(node, wid, v.active.get((nid, wid), ()))
    }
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
      ready = [r for r in owned if (v.q_counts.get(r, 0) > 0 if is_tr else bool(ctrl.samples.endpoints[r].queue))]
      all_p = list(v.placed.values())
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
            ctrl.detach_run(node, wid, target, v.tr_map[target])
            v.placed[loc] = replace(placed, keep_runs=tuple(r for r in owned if r != target))
            saving += 1
            continue

      if not drop and is_tr and not saving and policy.rebalance_target(v.placed[loc], v.cap, all_p):
        drop, saving = True, saving + 1
      if drop:
        v.placed.pop(loc, None)
        ctrl.evict_worker(node, wid)


def place_workers(ctrl, v: FleetView, accounts: tuple) -> dict[str, tuple[str, ...]]:
  """Assign unowned ready runs, scale sampler pools, and return per-node desired checkpoint staging."""
  service, lag, seen, _ = accounts
  sampled = {ep.run.train_run for ep in ctrl.samples.endpoints.values() if ep.live and ep.run.train_run}
  spares = {
    loc
    for loc, p in v.placed.items()
    if p.spec.role == Role.TRAINER
    and not p.keep_runs
    and loc[1] not in v.nodes[loc[0]].workers
    and not v.active.get(loc)
  }

  def rlag(rid: str) -> float:
    return policy.ready_lag(lag, seen, service, ctrl.account(rid, v.tr_map))

  def pick(spec: WorkerSpec, **kw) -> str | None:
    owed: dict[str, int] = {}
    for p in v.placed.values():
      if p.spec.role == Role.TRAINER and not p.spec.lora and p.keep_runs and not (sampled & set(p.keep_runs)):
        owed[p.node] = owed.get(p.node, 0) + p.spec.gpus
    return policy.choose_node(
      spec, v.cap, [p for loc, p in v.placed.items() if loc not in spares], owed_gpus=owed, **kw
    )

  def add(nid: str, spec: WorkerSpec, busy: bool, lg: float = 0.0, runs: tuple[str, ...] = ()) -> str:
    wid = ctrl.alloc_worker_id(nid)
    v.placed[nid, wid] = policy.Placed(nid, wid, spec, busy, lg, runs)
    return wid

  for rid, tr in sorted(v.tr_map.items()):
    if tr.owner is not None or rid not in v.tr_heads:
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
    v.placed[chosen] = replace(cur, busy=True, lag=max(cur.lag, rlag(rid)), keep_runs=cur.keep_runs + (rid,))

  for loc in spares:
    del v.placed[loc]

  stage: dict[str, set[str]] = {}
  for spec, runs in v.s_runs.items():
    parents = (v.tr_map.get(ctrl.samples.endpoints[r].run.train_run or "") for r in runs)
    near = {p.owner[1] for p in parents if p and p.owner and p.owner[1] in v.cap}
    pool = sorted(loc for loc, p in v.placed.items() if p.spec == spec)
    if not pool and (target := pick(spec, near=near)):
      pool.append((target, add(target, spec, any(ctrl.samples.endpoints[r].queue for r in runs))))
    want = policy.sampler_replicas(spec, [len(ctrl.samples.endpoints[r].queue) for r in runs])
    while len(pool) < want and (target := pick(spec, near=near, only_spare=True)):
      pool.append((target, add(target, spec, True)))
    vers = {it.version for r in runs for it in ctrl.samples.endpoints[r].queue.values() if not it.owner and it.version}
    for nid, _ in pool:
      stage.setdefault(nid, set()).update(vers - v.nodes[nid].staged)
  return {nid: tuple(sorted(vers)) for nid, vers in stage.items()}


def plan_node(ctrl, v: FleetView, nid: str, node, lag_of: Callable, now: float):
  fixed, occupied, inputs, ready_map, dl = {}, set(), {}, {}, []
  detaching = {wid for wid, _ in _detaching(node, v.tr_map)}
  for wid in node.evicting:
    if (w := node.workers.get(wid)) is not None:
      occupied.update(w.gpus)

  for (_, wid), placed in ((k, p) for k, p in v.placed.items() if k[0] == nid):
    loc = (nid, wid)
    sp, active = placed.spec, v.active.get(loc, ())
    cur_gpus = _worker_gpus(node, wid, active)
    bound = _worker_bound(node, wid, sp, active)
    w = node.workers.get(wid)

    if active or wid in detaching:
      occupied.update(cur_gpus)
      fixed[wid] = cur_gpus
      if sp.role == Role.SAMPLER and active and len(active) < types.MAX_SEQS:
        elig, allow_base = eligible_stage(sp, active, node.staged)
        ready_map[wid] = set(ctrl.samples.heads(sp, elig, allow_base))
      continue

    wt = timing(nid, wid)
    if sp.role == Role.TRAINER:
      heads = {r: v.tr_heads[r] for r in placed.keep_runs if r in v.tr_heads}
      in_grace = bool(cur_gpus and wt.idle_until > now)
      if in_grace:
        dl.append(wt.idle_until)
      loaded = w.loaded if w else {}
      fin = any(
        og and ((r in heads and heads[r].cmd.op == Op.OPTIM_STEP) or (not heads and in_grace))
        for r, og in loaded.items()
      )
      demand = (
        policy.Demand.FINISH_STEP if fin else (policy.Demand.READY if (heads or in_grace) else policy.Demand.IDLE)
      )
      ready_runs, gang = set(heads), sp.gpus > 1
    else:
      ready_runs = set(ctrl.samples.heads(sp, node.staged))
      demand, gang = (policy.Demand.READY if ready_runs else policy.Demand.IDLE), False

    ready_map[wid] = ready_runs
    lag = max(map(lag_of, ready_runs), default=-wt.gpu_ms)
    inputs[wid] = policy.Worker(sp.gpus, sp.exclusive, demand, cur_gpus, bound, gang, wt.hold_until, lag, wt.gpu_ms)

  chosen, wake_at = policy.plan_gpus(inputs, node.gpus, now, occupied, {g for b in fixed.values() for g in b})
  if wake_at is not None:
    dl.append(wake_at)
  keep = fixed | chosen
  contended = any(pw.demand != policy.Demand.IDLE and wid not in keep for wid, pw in inputs.items())

  cands = []
  for wid, block in keep.items():
    loc = (nid, wid)
    sp, rr = v.placed[loc].spec, ready_map.get(wid)
    cur_gpus = _worker_gpus(node, wid, v.active.get(loc, ()))
    if not block or not rr or (wid in fixed and contended) or (cur_gpus and cur_gpus != block):
      continue
    if any(not set(o.gpus).isdisjoint(block) for oid, o in node.workers.items() if oid != wid):
      continue
    if any(not set(b).isdisjoint(block) for oid, b in fixed.items() if oid != wid):
      continue
    wt = timing(nid, wid)
    prio = (sp.exclusive, round(max(map(lag_of, rr)), 3), round(-wt.gpu_ms, 3), bool(cur_gpus), nid, wid)
    cands.append((prio, node, wid, sp, cur_gpus, block))
  return keep, dl, cands


def grant_worker(
  ctrl,
  v: FleetView,
  node,
  wid: str,
  sp: WorkerSpec,
  cur_gpus: tuple[int, ...],
  block: tuple[int, ...],
  fair: dict,
  lag_of: Callable,
  now: float,
) -> bool:
  loc = (node.id, wid)

  def arm() -> None:
    if block and cur_gpus != block:
      wt = timing(node.id, wid)
      wt.resumed_at, wt.hold_until = now, now + policy.QUANTUM_MS / 1000

  if sp.role == Role.TRAINER:
    heads = [v.tr_heads[r].cmd for r in v.placed[loc].keep_runs if r in v.tr_heads]
    if not heads:
      return False
    chosen = policy.rank_runs(heads, lag_of, fair)[0]
    tc = v.tr_heads[chosen]
    if not ctrl.claim_train(node, wid, block, v.tr_map[chosen], tc):
      return False
    arm()
    v.tr_heads.pop(chosen, None)
    v.tr_map[chosen] = replace(v.tr_map[chosen], owner=(wid, node.id, node.boot_id))
    v.active.setdefault(loc, []).append(replace(tc, owner=(wid, node.id, node.boot_id), gpus=block))
    return True

  asp = v.active.get(loc, [])
  elig, allow_base = eligible_stage(sp, asp, node.staged)
  first = ctrl.samples.heads(sp, elig, allow_base)
  ver_of = {r: it.version for r, it in first.items()}

  def queued(rid: str, limit: int):
    tv = ver_of[rid]
    return itertools.islice(
      (it.cmd for it in ctrl.samples.endpoints[rid].queue.values() if not it.owner and it.version == tv), limit
    )

  fly: dict[str, int] = {}
  for ep in ctrl.samples.endpoints.values():
    if ep.live and ep.run.spec == sp:
      for it in ep.queue.values():
        if it.owner and it.owner[1] in v.nodes and v.nodes[it.owner[1]].boot_id == it.owner[2]:
          a = ctrl.account(ep.run.id, v.tr_map)
          fly[a] = fly.get(a, 0) + 1
  batch = policy.admit_samples(
    [it.cmd for it in first.values()],
    queued,
    lambda r: ctrl.account(r, v.tr_map),
    lag_of,
    fair,
    ver_of.get,
    types.MAX_SEQS - len(asp),
    types.MAX_LORAS if sp.lora else 1,
    fly,
    {it.version for it in asp if it.version is not None},
  )
  if not batch:
    return False
  arm()
  ctrl.claim_samples(node, wid, block, batch, now)
  v.active[loc] = [it for _, it in ctrl.samples.worker_items((wid, node.id, node.boot_id))]
  return True


def worker_holds(ctrl, v: FleetView, loc: tuple[str, str]) -> list[tuple[str, float]]:
  if (placed := v.placed.get(loc)) is None or not (active := v.active.get(loc)):
    return []
  width, counts = len(active[0].gpus) or placed.spec.gpus, {}
  if placed.spec.role == Role.TRAINER:
    return [(ctrl.account(active[0].cmd.run, v.tr_map), float(width))]
  for it in active:
    a = ctrl.account(it.cmd.run, v.tr_map)
    counts[a] = counts.get(a, 0) + 1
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
  evict_workers(ctrl, v)
  stage_map = place_workers(ctrl, v, accounts)

  fair = {r: ctrl.fair_ms.get(r, 0.0) for r in v.tr_map if v.q_counts.get(r, 0) > 0} | {
    r: ep.fair_ms or 0.0 for r, ep in ctrl.samples.endpoints.items() if ep.live and ep.queue
  }
  demand = ctrl.demand_runs(v.tr_map, v.q_counts)
  holds = {loc: sh for loc in v.placed if (sh := worker_holds(ctrl, v, loc))}

  keeps, final_dl = {}, []
  while True:
    flat = [sh for shares in holds.values() for sh in shares]
    lag_acct = policy.projected_lag(lag, seen, service, weights, demand, v.cap, flat)

    def lag_of(rid: str, fn=lag_acct) -> float:
      return fn(ctrl.account(rid, v.tr_map))

    cands, keeps, final_dl = [], {}, []
    for nid, node in nodes.items():
      keeps[nid], dl, nc = plan_node(ctrl, v, nid, node, lag_of, now)
      final_dl.extend(dl)
      cands.extend(nc)

    cands.sort(key=lambda e: e[0], reverse=True)
    for _, node, wid, sp, cur_gpus, block in cands:
      if grant_worker(ctrl, v, node, wid, sp, cur_gpus, block, fair, lag_of, now):
        holds[node.id, wid] = worker_holds(ctrl, v, (node.id, wid))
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
