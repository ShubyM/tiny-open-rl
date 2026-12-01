"""Swappable fleet pager: owns private `(node_id, wid)` EEVDF timers, emits `WorkerGoal`s, and claims work."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, replace

from tinyrl import policy
from tinyrl import types as T


@dataclass
class Timing:
  resumed_at: float = 0.0
  hold_until: float = 0.0
  idle_until: float = 0.0
  park_s: float = 0.0
  gpu_ms: float = 0.0


_TIMING: dict[tuple[str, str], Timing] = {}


def timing(node_id: str, wid: str) -> Timing:
  return _TIMING.setdefault((node_id, wid), Timing())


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


def eligible_stage(spec: T.WorkerSpec, active: list, staged: set[str]) -> tuple[set[str], bool]:
  if spec.lora:
    vers = {it.version for it in active if it.version is not None}
    return (staged if len(vers) < T.MAX_LORAS else (staged & vers)), True
  if not active:
    return staged, True
  v = active[0].version
  return ({v} & staged if v is not None else set()), v is None


def _gpus(node, wid: str, atr, asp) -> tuple[int, ...]:
  if (w := node.workers.get(wid)) is not None and w.gpus:
    return w.gpus
  return (atr[0].gpus if atr else asp[0].gpus if asp else ()) or ()


def _bound(node, wid: str, spec: T.WorkerSpec, atr, asp) -> tuple[int, ...]:
  if (w := node.workers.get(wid)) is not None and w.bound:
    return w.bound
  return () if spec.movable else ((atr[0].gpus if atr else asp[0].gpus if asp else ()) or ())


def schedule(ctrl, now: float):
  if now >= ctrl.lag_due:
    ctrl.lag_due = now + ctrl.tick_s
    ctrl.advance_lag()
  service, lag, seen, weights = ctrl.db.load_accounts()
  nodes = ctrl.healthy_nodes()
  cap = {nid: n.gpus for nid, n in nodes.items()}
  tr_map = {tr.run.id: tr for tr in ctrl.db.list_runs(live_only=True)}
  q_counts = ctrl.db.queue_counts()
  tr_heads = {r: h for r, h in ctrl.db.train_heads().items() if r in tr_map}
  eps = ctrl.samples.endpoints

  active_tr: dict[tuple[str, str], list] = {}
  for tc in ctrl.db.claimed_commands():
    if tc.owner and (n := nodes.get(tc.owner[1])) is not None and n.boot_id == tc.owner[2]:
      active_tr.setdefault((tc.owner[1], tc.owner[0]), []).append(tc)

  active_sp: dict[tuple[str, str], list] = {}
  for nid, n in nodes.items():
    for _, it in ctrl.samples.active_for_node(nid, n.boot_id):
      active_sp.setdefault((nid, it.owner[0]), []).append(it)

  specs: dict[tuple[str, str], T.WorkerSpec] = {}
  for nid, n in nodes.items():
    for wid, w in n.workers.items():
      if wid not in n.evicting:
        specs[nid, wid] = w.spec
    for wid, g in n.plan.workers.items():
      if wid not in n.evicting:
        specs.setdefault((nid, wid), g.spec)
    for (tnid, wid), tcs in active_tr.items():
      if tnid == nid and wid not in n.evicting and (tr := tr_map.get(tcs[0].cmd.run)):
        specs.setdefault((nid, wid), tr.run.spec)

  s_runs: dict[T.WorkerSpec, list[str]] = {}
  for rid, ep in sorted(eps.items()):
    if ep.live and (not ep.run.spec.train_run or ep.run.spec.train_run in tr_map):
      s_runs.setdefault(ep.run.spec, []).append(rid)

  t_runs = {loc: [] for loc, sp in specs.items() if sp.role == T.Role.TRAINER}
  for rid, tr in sorted(tr_map.items()):
    if tr.owner and (loc := (tr.owner[1], tr.owner[0])) in t_runs:
      n = nodes[tr.owner[1]]
      if n.boot_id == tr.owner[2] and (tr.owner[0], rid) not in n.detaching:
        t_runs[loc].append(rid)

  def rlag(r: str) -> float:
    return policy.ready_lag(lag, seen, service, ctrl.account(r, tr_map))

  def owned_ready(loc, sp):
    owned = s_runs.get(sp, ()) if sp.role == T.Role.SAMPLER else t_runs[loc]
    ready = [r for r in owned if (eps[r].queue if sp.role == T.Role.SAMPLER else q_counts.get(r, 0) > 0)]
    return owned, ready

  s_specs = sorted(s_runs, key=lambda s: (s.base, s.lora, s.exclusive, s.train_run or "", s.gpus))
  s_want = {s: policy.sampler_replicas(s, [len(eps[r].queue) for r in s_runs[s]]) for s in s_specs}
  placed = {}
  for loc, sp in specs.items():
    owned, ready = owned_ready(loc, sp)
    placed[loc] = policy.Placed(loc[0], loc[1], sp, bool(ready), max(map(rlag, ready), default=0.0), len(owned))

  # 1. Evict excess/blocked/imbalanced workers and split busy shared trainers onto spare nodes.
  def keep_key(k):
    return (k[1] not in nodes[k[0]].workers, not (active_tr.get(k) or active_sp.get(k)), k)

  keep_s = {
    loc for sp in s_specs for loc in sorted((k for k, p in placed.items() if p.spec == sp), key=keep_key)[: s_want[sp]]
  }
  saving = sum(len(n.evicting) + len(n.detaching) for n in nodes.values())
  for nid, node in nodes.items():
    excl = set()
    for (m, w), s in specs.items():
      if m == nid and s.exclusive:
        excl.update(_gpus(node, w, active_tr.get((m, w), ()), active_sp.get((m, w), ())))
    for wid in sorted(w for m, w in list(specs) if m == nid):
      loc = (nid, wid)
      if active_tr.get(loc) or active_sp.get(loc):
        continue
      sp, rep = specs[loc], node.workers.get(wid)
      is_tr = sp.role == T.Role.TRAINER
      owned, ready = owned_ready(loc, sp)
      all_p = list(placed.values())
      can_move = sp.gpus == 1 or any(policy.can_host(o, cap, all_p, sp) for o in cap if o != nid)
      squeezed = not policy.can_host(nid, cap, all_p, sp, skip=wid) and can_move
      can_rebind = not is_tr or (bool(ready) and any(excl.isdisjoint(b) for b in policy.blocks(node.gpus, sp.gpus)))
      blocked = rep is not None and not rep.gpus and bool(rep.bound) and not excl.isdisjoint(rep.bound) and can_rebind
      stale = (not owned and rep is not None) if is_tr else (loc not in keep_s)
      drop = sp.gpus > node.gpus or squeezed or blocked or stale
      if not drop and is_tr and sp.shareable:
        st = policy.node_stats(nid, node.gpus, all_p)
        has_peer = any(p.spec == sp and o != loc for o, p in placed.items())
        no_spare = st.spare < 0 and not any(policy.node_stats(m, g, all_p).spare >= sp.gpus for m, g in cap.items())
        drop = has_peer and ((not ready and st.used > node.gpus) or no_spare)
        if not drop and len(ready) >= 2 and not saving and policy.choose_node(sp, cap, all_p, only_spare=True):
          ctrl.detach_run(node, wid, target := ready[-1], tr_map[target])
          t_runs[loc].remove(target)
          saving += 1
          continue
      if not drop and is_tr and not saving and policy.rebalance_target(placed[loc], cap, all_p):
        drop, saving = True, saving + 1
      if drop:
        placed.pop(loc, None)
        t_runs.pop(loc, None)
        specs.pop(loc, None)
        ctrl.evict_worker(node, wid)

  # 2. Place unowned ready training runs, scale sampler pools, and gather desired staging.
  sampled = {ep.run.train_run for ep in eps.values() if ep.live and ep.run.train_run}
  spares = {k for k, rs in t_runs.items() if not rs and k[1] not in nodes[k[0]].workers and not active_tr.get(k)}

  def pick(sp, **kw):
    owed = Counter()
    for loc, p in placed.items():
      if p.spec.role == T.Role.TRAINER and not p.spec.lora and (rs := t_runs.get(loc)) and not (sampled & set(rs)):
        owed[p.node] += p.spec.gpus
    active_p = [p for loc, p in placed.items() if loc not in spares]
    return policy.choose_node(sp, cap, active_p, owed_gpus=owed, **kw)

  def add(nid, sp, busy, lg=0.0, runs=0):
    wid = ctrl.alloc_worker_id(nid)
    specs[nid, wid], placed[nid, wid] = sp, policy.Placed(nid, wid, sp, busy, lg, runs)
    return wid

  for rid, tr in sorted(tr_map.items()):
    if tr.owner is not None or rid not in tr_heads:
      continue
    sp = tr.run.spec
    compat = [loc for loc in sorted(t_runs) if sp.shareable and loc not in spares and placed[loc].spec == sp]
    idle = [loc for loc in compat if not any(q_counts.get(r, 0) > 0 for r in t_runs[loc])]
    spare_n = pick(sp, only_spare=True) if sp.shareable else None
    if compat and (idle or not spare_n):
      chosen = min(idle or compat, key=lambda loc: (len(t_runs[loc]), loc))
    elif target := (spare_n or pick(sp, prefer_cool=True)):
      if reused := next((loc for loc in sorted(spares) if loc[0] == target and placed[loc].spec == sp), None):
        spares.remove(reused)
        chosen = reused
      else:
        t_runs[target, add(target, sp, True, rlag(rid), 1)] = [rid]
        continue
    else:
      continue
    t_runs[chosen].append(rid)
    cur = placed[chosen]
    placed[chosen] = replace(cur, busy=True, lag=max(cur.lag, rlag(rid)), runs=len(t_runs[chosen]))
  for loc in spares:
    del t_runs[loc], placed[loc], specs[loc]

  stage: dict[str, set[str]] = {}
  for sp in s_specs:
    parents = [tr_map.get(eps[r].run.train_run or "") for r in s_runs[sp]]
    near = {p.owner[1] for p in parents if p and p.owner and p.owner[1] in cap}
    pool = sorted(loc for loc, p in placed.items() if p.spec == sp)
    if not pool and (target := pick(sp, near=near)):
      pool.append((target, add(target, sp, any(eps[r].queue for r in s_runs[sp]))))
    while len(pool) < s_want[sp] and (target := pick(sp, near=near, only_spare=True)):
      pool.append((target, add(target, sp, True)))
    vers = {it.version for r in s_runs[sp] for it in eps[r].queue.values() if not it.owner and it.version}
    for nid, _ in pool:
      stage.setdefault(nid, set()).update(vers - nodes[nid].staged)

  # 3. Iteratively plan GPUs and grant highest-priority ready work under projected EEVDF lag.
  def holds_of(loc):
    if (sp := specs.get(loc)) is None:
      return []
    if atr := active_tr.get(loc):
      return [(ctrl.account(atr[0].cmd.run, tr_map), float(len(atr[0].gpus) or sp.gpus))]
    if asp := active_sp.get(loc):
      w, counts = len(asp[0].gpus) or sp.gpus, Counter(ctrl.account(it.cmd.run, tr_map) for it in asp)
      return [(a, w * c / len(asp)) for a, c in counts.items()]
    return []

  fair = {r: ctrl.fair_ms.get(r, 0.0) for r in tr_map if q_counts.get(r, 0) > 0}
  fair |= {r: ep.fair_ms or 0.0 for r, ep in eps.items() if ep.live and ep.queue}
  demand = ctrl.demand_runs(tr_map, q_counts)
  holds = {loc: sh for loc in specs if (sh := holds_of(loc))}
  keeps, final_dl = {}, []

  while True:
    flat_h = [sh for s in holds.values() for sh in s]
    lag_acct = policy.projected_lag(lag, seen, service, weights, demand, cap, flat_h)

    def lag_of(r: str, fn=lag_acct) -> float:
      return fn(ctrl.account(r, tr_map))

    cands, keeps, final_dl = [], {}, []
    for nid, node in nodes.items():
      fixed, inputs, ready_map = {}, {}, {}
      occupied = {g for w in node.evicting if (wv := node.workers.get(w)) for g in wv.gpus}
      for (_, wid), sp in ((k, s) for k, s in specs.items() if k[0] == nid):
        loc = (nid, wid)
        atr, asp, wv = active_tr.get(loc, ()), active_sp.get(loc, ()), node.workers.get(wid)
        cur_g = _gpus(node, wid, atr, asp)
        if atr or asp or any(dw == wid for dw, _ in node.detaching):
          occupied.update(cur_g)
          fixed[wid] = cur_g
          if sp.role == T.Role.SAMPLER and asp and len(asp) < T.MAX_SEQS:
            ready_map[wid] = set(ctrl.samples.heads(sp, *eligible_stage(sp, asp, node.staged)))
          continue
        wt = timing(nid, wid)
        if sp.role == T.Role.TRAINER:
          heads = {r: tr_heads[r] for r in t_runs.get(loc, ()) if r in tr_heads}
          in_grace = bool(cur_g and wt.idle_until > now)
          if in_grace:
            final_dl.append(wt.idle_until)
          loaded = (wv.loaded if wv else {}).items()
          fin = any(
            og and ((r in heads and heads[r].cmd.op == T.Op.OPTIM_STEP) or (not heads and in_grace)) for r, og in loaded
          )
          dem = (
            policy.Demand.FINISH_STEP if fin else (policy.Demand.READY if (heads or in_grace) else policy.Demand.IDLE)
          )
          rr, gang = set(heads), sp.gpus > 1
        else:
          rr = set(ctrl.samples.heads(sp, node.staged))
          dem, gang = (policy.Demand.READY if rr else policy.Demand.IDLE), False
        ready_map[wid] = rr
        bnd, wlag = _bound(node, wid, sp, atr, asp), max(map(lag_of, rr), default=-wt.gpu_ms)
        inputs[wid] = policy.Worker(sp.gpus, sp.exclusive, dem, cur_g, bnd, gang, wt.hold_until, wlag, wt.gpu_ms)
      chosen, wake = policy.plan_gpus(inputs, node.gpus, now, occupied, {g for b in fixed.values() for g in b})
      if wake is not None:
        final_dl.append(wake)
      keeps[nid] = keep = fixed | chosen
      contended = any(pw.demand != policy.Demand.IDLE and wid not in keep for wid, pw in inputs.items())
      for wid, blk in keep.items():
        loc = (nid, wid)
        sp, rr = specs[loc], ready_map.get(wid)
        cur_g = _gpus(node, wid, active_tr.get(loc, ()), active_sp.get(loc, ()))
        if not blk or not rr or (wid in fixed and contended) or (cur_g and cur_g != blk):
          continue
        other_w = {g for oid, o in node.workers.items() if oid != wid for g in o.gpus}
        if not (other_w | {g for oid, b in fixed.items() if oid != wid for g in b}).isdisjoint(blk):
          continue
        prio = (sp.exclusive, round(max(map(lag_of, rr)), 3), round(-timing(nid, wid).gpu_ms, 3), bool(cur_g), nid, wid)
        cands.append((prio, node, wid, sp, cur_g, blk))

    for _, node, wid, sp, cur_g, blk in sorted(cands, key=lambda e: e[0], reverse=True):
      loc = (node.id, wid)
      if sp.role == T.Role.TRAINER:
        if not (heads := [tr_heads[r].cmd for r in t_runs.get(loc, ()) if r in tr_heads]):
          continue
        r_id = policy.rank_runs(heads, lag_of, fair)[0]
        if not ctrl.claim_train(node, wid, blk, tr_map[r_id], tc := tr_heads[r_id]):
          continue
        tr_heads.pop(r_id, None)
        ow = (wid, node.id, node.boot_id)
        tr_map[r_id] = replace(tr_map[r_id], owner=ow)
        active_tr.setdefault(loc, []).append(replace(tc, owner=ow, gpus=blk))
      else:
        asp = active_sp.get(loc, [])
        first = ctrl.samples.heads(sp, *eligible_stage(sp, asp, node.staged))
        ver_of = {r: it.version for r, it in first.items()}
        fly = Counter()
        for ep in eps.values():
          if ep.live and ep.run.spec == sp:
            for it in ep.queue.values():
              if it.owner and it.owner[1] in nodes and nodes[it.owner[1]].boot_id == it.owner[2]:
                fly[ctrl.account(ep.run.id, tr_map)] += 1

        def q_fn(r, lim, vo=ver_of):
          return itertools.islice((it.cmd for it in eps[r].queue.values() if not it.owner and it.version == vo[r]), lim)

        s_heads, a_vers = [it.cmd for it in first.values()], {it.version for it in asp if it.version is not None}
        args = (s_heads, q_fn, lambda r: ctrl.account(r, tr_map), lag_of, fair, ver_of.get)
        batch = policy.admit_samples(*args, T.MAX_SEQS - len(asp), T.MAX_LORAS if sp.lora else 1, fly, a_vers)
        if not batch:
          continue
        ctrl.claim_samples(node, wid, blk, batch, now)
        active_sp[loc] = [it for _, it in ctrl.samples.worker_items((wid, node.id, node.boot_id))]
      if blk and cur_g != blk:
        wt = timing(node.id, wid)
        wt.resumed_at, wt.hold_until = now, now + policy.QUANTUM_MS / 1000
      holds[loc] = holds_of(loc)
      break
    else:
      break

  goals: dict[str, dict[str, T.WorkerGoal]] = {nid: {} for nid in nodes}
  for (nid, wid), sp in sorted(specs.items()):
    keep_runs = tuple(sorted(t_runs.get((nid, wid), ()))) if sp.role == T.Role.TRAINER else ()
    goals[nid][wid] = T.WorkerGoal(sp, keeps.get(nid, {}).get(wid, ()), keep_runs)
  live_keys = set(specs) | {(nid, wid) for nid, n in ctrl.nodes.items() for wid in n.workers}
  for key in [k for k in _TIMING if k not in live_keys]:
    _TIMING.pop(key, None)
  return goals, {nid: tuple(sorted(v)) for nid, v in stage.items()}, final_dl


schedule.on_done = on_done
schedule.on_park = on_park
