import unittest
from collections import Counter
from dataclasses import replace

from tinyrl.control.inbox import Sample
from tinyrl.control.ledger import Ledger, Node
from tinyrl.control.scheduler import QUANTUM_MS, WorkerSlot, service_budget
from tinyrl.types import MAX_SEQS, LocalWorker, NodeStatus, Op, Role, Run, WorkerSpec


def inventory(test, *, accounts=None, specs=None, backlogs=None, nodes=None):
  db = Ledger(":memory:")
  test.addCleanup(db.db.close)
  for n, width in (nodes or {}).items():
    db.nodes[n] = Node("boot", float("inf"), NodeStatus(width))
  for r in (accounts or {}).keys() | (specs or {}).keys():
    spec = (specs or {}).get(r, WorkerSpec())
    db.create_run(Run(r, spec.base, int(spec.lora), role=spec.role, account=(accounts or {}).get(r, "")))
    for _ in range((backlogs or {}).get(r, 0)):
      db.submit_command(r, Op.SAMPLE if spec.role == Role.SAMPLER else Op.OPTIM_STEP, b"{}")
  return db


def project(ledger, claims):
  state = ledger.state()
  slots = []
  for (wid, node, _), wave in claims.items():
    spec = state.runs[wave[0][0]].spec
    calls = [Sample(run, "0-0", b"", 1, None, 0, block=block) for run, block in wave]
    slots.append(WorkerSlot(node, wid, spec, claims=calls))
  return service_budget(ledger, state, slots)[1].owed


class TestFleetGrants(unittest.TestCase):
  def test_one_sample_wave_reserves_the_same_gpu_time_as_one_trainer_turn(self):
    trainer = WorkerSpec(Role.TRAINER)
    sampler = WorkerSpec(Role.SAMPLER)
    state = inventory(
      self, nodes={"east": 1, "west": 1}, specs={"a": sampler, "b": trainer}, backlogs={"a": 512, "b": 1}
    )
    wave = {("sampler", "east", "1"): [("a", (0,))] * 12}
    east = project(state, wave)
    self.assertEqual((east("a"), east("b")), (-QUANTUM_MS / 2, QUANTUM_MS / 2))
    both = project(state, wave | {("trainer", "west", "1"): [("b", (0,))]})
    self.assertEqual((both("a"), both("b")), (0, 0))
    self.assertEqual(project(state, {})("a"), 0)
    observed = state.state().describe(state.nodes)
    self.assertEqual((observed["service"], observed["lag"], observed["seen"]), ({}, {}, {}))

  def test_mixed_account_wave_projects_only_one_quantum_for_its_physical_slot(self):
    spec = WorkerSpec(Role.SAMPLER)
    state = inventory(self, nodes={"east": 1}, specs={r: spec for r in ("a", "b")}, backlogs={"a": 10, "b": 10})
    east = project(state, {("w", "east", "1"): [("a", (0,))] * 3 + [("b", (0,))]})
    self.assertEqual((east("a"), east("b")), (-QUANTUM_MS / 4, QUANTUM_MS / 4))


class TestNodePull(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    from tinyrl.control.ledger import Ledger

    self.ledger = Ledger(":memory:")
    self.addAsyncCleanup(self.ledger.aclose)

  async def test_second_node_sees_the_first_sample_wave_before_any_finish(self):
    status = NodeStatus(1)
    for node in ("east", "west"):
      await self.ledger.take(node, "boot", status)
    for run, backlog in (("a", MAX_SEQS * 2), ("b", MAX_SEQS)):
      self.ledger.create_run(Run(run, "base", 8, role=Role.SAMPLER))
      for _ in range(backlog):
        self.ledger.submit_command(run, Op.SAMPLE, b"{}")
      if run == "a":
        east = await self.ledger.take("east", "boot", status)
    west = await self.ledger.take("west", "boot", status)
    for plan, run in ((east, "a"), (west, "b")):
      [grant] = [g for g in plan.grants if g.work]
      self.assertEqual(grant.gpus, (0,))
      self.assertEqual([w.run for w in grant.work], [run] * MAX_SEQS)
    replay = await self.ledger.take("east", "boot", status)
    [retried] = [g for g in replay.grants if g.work]
    [original] = [g for g in east.grants if g.work]
    self.assertEqual((retried.worker, retried.gpus, retried.work), (original.worker, original.gpus, original.work))

  async def test_a_partly_full_engine_reprices_held_sequences_as_the_wave_grows(self):
    for account in ("a", "b"):
      self.ledger.create_run(Run(account, "base", 4, role=Role.SAMPLER, account=account))
    for _ in range(MAX_SEQS // 4):
      self.ledger.submit_command("a", Op.SAMPLE, {})
    [initial] = (await self.ledger.take("node", "boot", NodeStatus(1))).grants
    for account in ("a", "b"):
      for _ in range(MAX_SEQS):
        self.ledger.submit_command(account, Op.SAMPLE, {})
    holding = {cmd.request_id: cmd.attempt for cmd in initial.work}
    busy = LocalWorker(spec=initial.spec, current=initial.gpus, holding=holding)
    [refill] = (await self.ledger.take("node", "boot", NodeStatus(1, workers={initial.worker: busy}))).grants
    self.assertEqual(refill.worker, initial.worker)
    self.assertEqual(
      Counter(cmd.run for cmd in (*initial.work, *refill.work)), {"a": MAX_SEQS // 2, "b": MAX_SEQS // 2}
    )

  async def test_one_engine_shares_measured_service_by_weight_even_when_sample_costs_differ(self):
    from tinyrl.types import Charge, Completion, Reply

    for account, weight in (("a", 2), ("b", 1)):
      self.ledger.create_run(Run(account, "base", 4, role=Role.SAMPLER, account=account))
      self.ledger.sql("INSERT INTO accounts(id,weight) VALUES(?,?)", (account, weight))
      for _ in range(MAX_SEQS):
        self.ledger.submit_command(account, Op.SAMPLE, {})
    for _ in range(20):
      [grant] = (await self.ledger.take("node", "boot", NodeStatus(1))).grants
      self.assertEqual(len(grant.work), MAX_SEQS)
      for cmd in grant.work:
        cost = 24 if cmd.run == "a" else 8
        receipt = Completion(Reply(True, "json", b"{}"), Charge(gpu_ms=cost))
        self.assertTrue(self.ledger.settle(cmd.request_id, (grant.worker, "node", "boot"), receipt))
        self.ledger.submit_command(cmd.run, Op.SAMPLE, {})
    service = self.ledger.service
    self.assertAlmostEqual(service["a"] / sum(service.values()), 2 / 3, delta=0.025)

  async def test_cold_start_while_peers_are_idle_does_not_delay_the_next_burst(self):
    from tinyrl.types import Charge, Reply

    for run in ("cold", "warm"):
      self.ledger.create_run(Run(run, "base", 8, account="team"))
    status = NodeStatus(1)
    ok = Reply(True, "application/json", b"{}")

    async def serve(ms):
      plan = await self.ledger.take("node", "boot", status)
      [grant] = [g for g in plan.grants if g.work]
      [work] = grant.work
      self.assertTrue(self.ledger.finish("node", "boot", grant.worker, work.request_id, ok, Charge(gpu_ms=ms)))
      return work.run

    self.ledger.submit_command("cold", Op.CREATE_MODEL, b"{}")
    await serve(60_000)
    for run in ("cold", "warm"):
      for _ in range(5):
        self.ledger.submit_command(run, Op.OPTIM_STEP, b"{}")
    self.assertEqual([await serve(1) for _ in range(4)], ["cold", "warm", "cold", "warm"])
    self.assertEqual(self.ledger.service["team"], 60_004)

  async def test_two_gpu_node_reconsiders_account_priority_after_its_first_grant(self):
    self.ledger.create_run(Run("first", "model1", 0, account="B"))
    self.ledger.create_run(Run("second", "model2", 0, account="A"))
    self.ledger.create_run(Run("third", "model3", 0, account="A"))
    for run in ("first", "second", "third"):
      self.ledger.submit_command(run, Op.CREATE_MODEL, b"{}")
    plan = await self.ledger.take("node", "boot", NodeStatus(2))
    grants = [g for g in plan.grants if g.work]
    self.assertEqual({g.gpus for g in grants}, {(0,), (1,)})
    self.assertEqual({self.ledger.state().account(w.run) for g in grants for w in g.work}, {"A", "B"})

  async def test_busy_sampler_tops_up_for_its_account_and_drains_for_a_waiting_trainer(self):
    self.ledger.create_run(Run("rollout", "base", 8, account="A", role=Role.SAMPLER))
    first = self.ledger.submit_command("rollout", Op.SAMPLE, b"{}")
    [sampler] = (await self.ledger.take("node", "boot", NodeStatus(1))).grants
    second = self.ledger.submit_command("rollout", Op.SAMPLE, b"{}")
    observed = LocalWorker(current=sampler.gpus, holding=(first,))
    status = NodeStatus(1, workers={sampler.worker: observed})
    [topup] = (await self.ledger.take("node", "boot", status)).grants
    self.assertEqual([w.request_id for w in topup.work], [second])
    self.ledger.create_run(Run("train", "base", 8, account="B"))
    self.ledger.submit_command("train", Op.OPTIM_STEP, b"{}")
    self.ledger.submit_command("rollout", Op.SAMPLE, b"{}")
    status = replace(status, workers={sampler.worker: replace(observed, holding=(first, second))})
    plan = await self.ledger.take("node", "boot", status)
    self.assertFalse(any(g.work for g in plan.grants))
