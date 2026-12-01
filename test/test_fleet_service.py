import unittest
from dataclasses import replace
from unittest.mock import patch

from tinyrl.control.ledger import Ledger
from tinyrl.types import Charge, DetachRun, LocalWorker, NodeStatus, Op, Release, Reply, Residency, Run


async def exercise(accounts, weights, gpus=(1, 1), widths=None, steps=300, owners=()):
  db = Ledger(":memory:")
  nodes = [{} for _ in gpus]
  for n, width in enumerate(gpus):
    await db.take(str(n), "b", NodeStatus(width))
  for i, a in enumerate(accounts):
    rid = f"r{i}"
    db.create_run(Run(rid, f"base{i}", 4, account=a, gpus=widths[i] if widths else 1))
    for _ in range(2):
      db.submit_command(rid, Op.FORWARD_BACKWARD, b"x")
  with db.db:
    db.db.many("INSERT INTO accounts(id,weight) VALUES(?,?)", weights.items())
  restores = 0
  last = {}
  for i, node in enumerate(owners):
    run, worker = f"r{i}", f"existing-{i}"
    owner = (worker, str(node), "b")
    work = db.claim(db.inbox.head(run), owner, (0,))
    req = work.request_id
    assert db.finish(str(node), "b", worker, req, Reply(True, "json", b"{}"), revision=req)
    nodes[node][worker] = LocalWorker(spec=db.model(run).spec, loaded={run: Residency(revision=req)})
    db.submit_command(run, Op.FORWARD_BACKWARD, b"x")
    last[run] = node
  for n, view in enumerate(nodes):
    db.nodes[str(n)].status = NodeStatus(gpus[n], workers=view.copy())
  full = 0
  for t in range(steps):
    for obs in nodes:
      for wid, w in tuple(obs.items()):
        if w.current:
          obs[wid] = replace(w, resident_s=(w.resident_s or 0) + 0.5)
    running = {}
    settled = set()
    for _ in range(6):
      progress = False
      for n, obs in enumerate(nodes):
        plan = await db.take(str(n), "b", NodeStatus(gpus[n], workers=obs.copy()))
        for wid, act in plan.release.items():
          if wid not in obs or (n, wid) in running:
            continue
          if isinstance(act, DetachRun):
            run = act.run
            versions = obs[wid].loaded.copy()
            if run in versions and db.detach(str(n), "b", wid, run, f"v{t}", revision=obs[wid].loaded[run].revision):
              del versions[run]
              obs[wid] = replace(obs[wid], loaded=versions)
              progress = True
          elif act == Release.PARK:
            if obs[wid].current:
              progress = True
            obs[wid] = replace(obs[wid], current=(), resident_s=None)
          elif act == Release.STOP:
            del obs[wid]
            progress = True
        for grant in plan.grants:
          if not grant.work:
            for wid, physical in tuple(obs.items()):
              if wid != grant.worker and set(grant.gpus).intersection(physical.current):
                assert (n, wid) not in running and not physical.spec.exclusive
                obs[wid] = replace(physical, current=(), resident_s=None)
                progress = True
          for item in grant.work:
            if item.request_id in settled:
              continue
            settled.add(item.request_id)
            assert (n, grant.worker) not in running
            r = item.run
            worker = obs.get(grant.worker, LocalWorker(spec=grant.spec))
            assert all(not set(grant.gpus).intersection(w.current) for k, w in obs.items() if k != grant.worker)
            if last.get(r, n) != n:
              restores += 1
            last[r] = n
            running[(n, grant.worker)] = (grant, item)
            obs[grant.worker] = replace(
              worker,
              current=grant.gpus,
              loaded=worker.loaded | {r: Residency(revision=item.request_id)},
              resident_s=worker.resident_s or 0,
              holding=(item.request_id,),
            )
            progress = True
      if not progress:
        break
    for (n, wid), (g, i) in running.items():
      assert db.finish(
        str(n),
        "b",
        wid,
        i.request_id,
        Reply(True, "x", b""),
        Charge(gpu_ms=500 * len(g.gpus)),
        revision=i.request_id,
      )
      db.submit_command(i.run, Op.FORWARD_BACKWARD, b"x")
      full += len(g.gpus)
      w = nodes[n][wid]
      nodes[n][wid] = replace(w, holding=())
  result = dict(db.service), restores, full / (steps * sum(gpus))
  await db.aclose()
  return result


class TestFleetService(unittest.IsolatedAsyncioTestCase):
  async def test_weighted_accounts_and_gang_turns_on_actual_node_pulls(self):
    for accounts, weights, gpus, widths, expected in (
      (["a", "b", "c"], {}, (1, 1), None, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}),
      (["a", "b", "c"], {"a": 1, "b": 1, "c": 2}, (1, 1), None, {"a": 0.25, "b": 0.25, "c": 0.5}),
      (["a", "b", "c", "d"], {}, (1, 1), None, dict.fromkeys("abcd", 0.25)),
      (["a", "a", "a", "b"], {}, (1, 1), None, {"a": 0.5, "b": 0.5}),
      (["a", "b", "c"], {}, (2,), (2, 1, 1), dict.fromkeys("abc", 1 / 3)),
    ):
      with (
        self.subTest(accounts=accounts, weights=weights, gpus=gpus),
        patch("tinyrl.control.scheduler.REBALANCE_MS", 5000),
      ):
        service, moves, util = await exercise(accounts, weights, gpus, widths)
        self.assertGreater(util, 0.98)
        fractions = {a: ms / sum(service.values()) for a, ms in service.items()}
        for a, rate in expected.items():
          self.assertAlmostEqual(fractions[a], rate, delta=0.04)
        self.assertLessEqual(moves, 30)
        if len(accounts) == 3 and not weights and len(gpus) == 2:
          self.assertGreaterEqual(moves, 4)
        elif weights or len(set(accounts)) == 2:
          self.assertEqual(moves, 0)

  async def test_weighted_gangs_share_the_only_capable_host(self):
    service, moves, util = await exercise(list("aabcc"), {"a": 9}, (2, 1, 1), (2, 2, 2, 1, 1), 160)
    wide = service["a"] + service["b"]
    self.assertEqual((wide, service["c"], moves, util), (160_000, 160_000, 0, 1))
    self.assertAlmostEqual(service["b"] / wide, 0.1, delta=0.025)

  async def test_a_skewed_live_layout_rehomes_only_what_is_needed(self):
    with patch("tinyrl.control.scheduler.REBALANCE_MS", 5000):
      service, moves, util = await exercise(list("abcd"), {}, owners=(0, 0, 0, 1))
      self.assertGreater(util, 0.98)
      for value in service.values():
        self.assertAlmostEqual(value / sum(service.values()), 0.25, delta=0.04)
      self.assertEqual(moves, 1)
      service, moves, util = await exercise(list("abc"), {"a": 1, "b": 1, "c": 2}, owners=(0, 0, 1))
      self.assertEqual(moves, 0)
      self.assertGreater(util, 0.98)
      self.assertAlmostEqual(service["c"] / sum(service.values()), 0.5, delta=0.03)

  async def test_heavy_accounts_initially_share_one_gpu_while_light_accounts_share_the_other(self):
    with patch("tinyrl.control.scheduler.REBALANCE_MS", 5000):
      service, moves, util = await exercise(list("abcdefg"), {"a": 9, "b": 9}, owners=(0, 0, 1, 1, 1, 1, 1))
    self.assertGreater(util, 0.98)
    for account, billed in service.items():
      self.assertAlmostEqual(billed / sum(service.values()), (9 if account in "ab" else 1) / 23, delta=0.025)
    self.assertLessEqual(moves, 8)
