import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from tinyrl.control.controller import Controller, Node
from tinyrl.control.fairness import Budget, admit_samples, rank_runs
from tinyrl.control.queue import Sample
from tinyrl.control.scheduler import QUANTUM_MS, Allocator, WorkerSlot, service_budget
from tinyrl.types import MAX_SEQS, Cmd, LocalWorker, NodeStatus, Op, Role, Run, WorkerSpec


def inventory(test, *, accounts=None, specs=None, backlogs=None, nodes=None):
  controller = Controller(":memory:")
  test.addCleanup(controller.db.close)
  for n, width in (nodes or {}).items():
    controller.nodes[n] = Node("boot", float("inf"), NodeStatus(width))
  for r in (accounts or {}).keys() | (specs or {}).keys():
    spec = (specs or {}).get(r, WorkerSpec())
    controller.create_run(Run(r, spec.base, int(spec.lora), role=spec.role, account=(accounts or {}).get(r, "")))
    for _ in range((backlogs or {}).get(r, 0)):
      controller.submit_command(r, Op.SAMPLE if spec.role == Role.SAMPLER else Op.OPTIM_STEP, b"{}")
  return controller


def project(controller, claims):
  state = controller.state()
  slots = []
  for (wid, node, _), wave in claims.items():
    spec = state.runs[wave[0][0]].spec
    calls = [Sample(run, "0-0", b"", 1, None, 0, block=block) for run, block in wave]
    slots.append(WorkerSlot(node, wid, spec, claims=calls))
  return service_budget(controller, state, slots)[1].owed


class TestFleetGrants(unittest.TestCase):
  def test_one_sample_wave_reserves_the_same_gpu_time_as_one_trainer_turn(self):
    trainer = WorkerSpec(Role.TRAINER)
    sampler = WorkerSpec(Role.SAMPLER)
    controller = inventory(
      self, nodes={"east": 1, "west": 1}, specs={"a": sampler, "b": trainer}, backlogs={"a": 512, "b": 1}
    )
    wave = {("sampler", "east", "1"): [("a", (0,))] * 12}
    east = project(controller, wave)
    self.assertEqual((east("a"), east("b")), (-QUANTUM_MS / 2, QUANTUM_MS / 2))
    both = project(controller, wave | {("trainer", "west", "1"): [("b", (0,))]})
    self.assertEqual((both("a"), both("b")), (0, 0))
    self.assertEqual(project(controller, {})("a"), 0)
    observed = controller.state().describe(controller.nodes)
    self.assertEqual((observed["service"], observed["lag"], observed["seen"]), ({}, {}, {}))

  def test_mixed_account_wave_projects_only_one_quantum_for_its_physical_slot(self):
    spec = WorkerSpec(Role.SAMPLER)
    controller = inventory(self, nodes={"east": 1}, specs={r: spec for r in ("a", "b")}, backlogs={"a": 10, "b": 10})
    east = project(controller, {("w", "east", "1"): [("a", (0,))] * 3 + [("b", (0,))]})
    self.assertEqual((east("a"), east("b")), (-QUANTUM_MS / 4, QUANTUM_MS / 4))


class TestNodePull(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.controller = Controller(":memory:")
    self.addAsyncCleanup(self.controller.aclose)

  async def test_one_session_fills_two_gpus_on_the_first_pull_and_replays_both_waves(self):
    run = Run("large", "base", 4, role=Role.SAMPLER)
    requests = [self.controller.submit_command(run, Op.SAMPLE, {}) for _ in range(2 * MAX_SEQS)]
    first = await self.controller.take("node", "boot", NodeStatus(2))
    self.assertEqual([g.gpus for g in first.grants], [(0,), (1,)])
    self.assertEqual([len(g.work) for g in first.grants], [MAX_SEQS, MAX_SEQS])
    self.assertEqual([cmd.request_id for g in first.grants for cmd in g.work], requests)
    retry = await self.controller.take("node", "boot", NodeStatus(2))
    self.assertEqual(retry.grants, first.grants)

  async def test_another_nodes_projected_batch_does_not_claim_its_requests(self):
    for node in ("east", "west"):
      await self.controller.take(node, "boot", NodeStatus(1))
    run = Run("large", "base", 4, role=Role.SAMPLER)
    requests = [self.controller.submit_command(run, Op.SAMPLE, {}) for _ in range(2 * MAX_SEQS)]
    [west] = (await self.controller.take("west", "boot", NodeStatus(1))).grants
    self.assertEqual(len(list(self.controller.queue.owned())), MAX_SEQS)
    [east] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.assertCountEqual([cmd.request_id for g in (west, east) for cmd in g.work], requests)

  async def test_a_shared_batch_counts_toward_both_accounts_on_the_same_pull(self):
    for account in ("A", "B"):
      session = Run("s" + account, "base", 4, role=Role.SAMPLER, account=account)
      self.controller.submit_command(session, Op.SAMPLE, {})
    for account in ("A", "B", "C"):
      self.controller.submit_command(Run(account, "train", 0, account=account), Op.CREATE_MODEL, {})
    plan = await self.controller.take("node", "boot", NodeStatus(2))
    self.assertCountEqual([{cmd.run for cmd in g.work} for g in plan.grants], [{"sA", "sB"}, {"C"}])

  async def test_second_node_sees_the_first_sample_wave_before_any_finish(self):
    status = NodeStatus(1)
    for node in ("east", "west"):
      await self.controller.take(node, "boot", status)
    for run, backlog in (("a", MAX_SEQS * 2), ("b", MAX_SEQS)):
      self.controller.create_run(Run(run, "base", 8, role=Role.SAMPLER))
      for _ in range(backlog):
        self.controller.submit_command(run, Op.SAMPLE, b"{}")
      if run == "a":
        east = await self.controller.take("east", "boot", status)
    west = await self.controller.take("west", "boot", status)
    for plan, run in ((east, "a"), (west, "b")):
      [grant] = [g for g in plan.grants if g.work]
      self.assertEqual(grant.gpus, (0,))
      self.assertEqual([w.run for w in grant.work], [run] * MAX_SEQS)
    replay = await self.controller.take("east", "boot", status)
    [retried] = [g for g in replay.grants if g.work]
    [original] = [g for g in east.grants if g.work]
    self.assertEqual((retried.worker, retried.gpus, retried.work), (original.worker, original.gpus, original.work))

  async def test_a_partly_full_engine_reprices_held_sequences_as_the_wave_grows(self):
    for account in ("a", "b"):
      self.controller.create_run(Run(account, "base", 4, role=Role.SAMPLER, account=account))
    for _ in range(MAX_SEQS // 4):
      self.controller.submit_command("a", Op.SAMPLE, {})
    [initial] = (await self.controller.take("node", "boot", NodeStatus(1))).grants
    for account in ("a", "b"):
      for _ in range(MAX_SEQS):
        self.controller.submit_command(account, Op.SAMPLE, {})
    holding = {cmd.request_id: cmd.attempt for cmd in initial.work}
    busy = LocalWorker(spec=initial.spec, current=initial.gpus, holding=holding)
    [refill] = (await self.controller.take("node", "boot", NodeStatus(1, workers={initial.worker: busy}))).grants
    self.assertEqual(refill.worker, initial.worker)
    self.assertEqual(
      Counter(cmd.run for cmd in (*initial.work, *refill.work)), {"a": MAX_SEQS // 2, "b": MAX_SEQS // 2}
    )

  async def test_one_engine_shares_measured_service_by_weight_even_when_sample_costs_differ(self):
    from tinyrl.types import Charge, Completion, Reply

    for account, weight in (("a", 2), ("b", 1)):
      self.controller.create_run(Run(account, "base", 4, role=Role.SAMPLER, account=account))
      self.controller.db.sql("INSERT INTO accounts(id,weight) VALUES(?,?)", (account, weight))
      for _ in range(MAX_SEQS):
        self.controller.submit_command(account, Op.SAMPLE, {})
    for _ in range(20):
      [grant] = (await self.controller.take("node", "boot", NodeStatus(1))).grants
      self.assertEqual(len(grant.work), MAX_SEQS)
      for cmd in grant.work:
        cost = 24 if cmd.run == "a" else 8
        receipt = Completion(Reply(True, "json", b"{}"), Charge(gpu_ms=cost))
        self.assertTrue(self.controller.complete_command(cmd.request_id, (grant.worker, "node", "boot"), receipt))
        self.controller.submit_command(cmd.run, Op.SAMPLE, {})
    service = self.controller.service
    self.assertAlmostEqual(service["a"] / sum(service.values()), 2 / 3, delta=0.025)

  async def test_cold_start_while_peers_are_idle_does_not_delay_the_next_burst(self):
    from tinyrl.types import Charge, Reply

    for run in ("cold", "warm"):
      self.controller.create_run(Run(run, "base", 8, account="team"))
    status = NodeStatus(1)
    ok = Reply(True, "application/json", b"{}")

    async def serve(ms):
      plan = await self.controller.take("node", "boot", status)
      [grant] = [g for g in plan.grants if g.work]
      [work] = grant.work
      self.assertTrue(self.controller.finish("node", "boot", grant.worker, work.request_id, ok, Charge(gpu_ms=ms)))
      return work.run

    self.controller.submit_command("cold", Op.CREATE_MODEL, b"{}")
    await serve(60_000)
    for run in ("cold", "warm"):
      for _ in range(5):
        self.controller.submit_command(run, Op.OPTIM_STEP, b"{}")
    self.assertEqual([await serve(1) for _ in range(4)], ["cold", "warm", "cold", "warm"])
    self.assertEqual(self.controller.service["team"], 60_004)

  async def test_two_gpu_node_reconsiders_account_priority_after_its_first_grant(self):
    self.controller.create_run(Run("first", "model1", 0, account="B"))
    self.controller.create_run(Run("second", "model2", 0, account="A"))
    self.controller.create_run(Run("third", "model3", 0, account="A"))
    for run in ("first", "second", "third"):
      self.controller.submit_command(run, Op.CREATE_MODEL, b"{}")
    plan = await self.controller.take("node", "boot", NodeStatus(2))
    grants = [g for g in plan.grants if g.work]
    self.assertEqual({g.gpus for g in grants}, {(0,), (1,)})
    self.assertEqual({self.controller.state().account(w.run) for g in grants for w in g.work}, {"A", "B"})

  async def test_busy_sampler_tops_up_for_its_account_and_drains_for_a_waiting_trainer(self):
    self.controller.create_run(Run("rollout", "base", 8, account="A", role=Role.SAMPLER))
    first = self.controller.submit_command("rollout", Op.SAMPLE, b"{}")
    [sampler] = (await self.controller.take("node", "boot", NodeStatus(1))).grants
    second = self.controller.submit_command("rollout", Op.SAMPLE, b"{}")
    observed = LocalWorker(current=sampler.gpus, holding=(first,))
    status = NodeStatus(1, workers={sampler.worker: observed})
    [topup] = (await self.controller.take("node", "boot", status)).grants
    self.assertEqual([w.request_id for w in topup.work], [second])
    self.controller.create_run(Run("train", "base", 8, account="B"))
    self.controller.submit_command("train", Op.OPTIM_STEP, b"{}")
    self.controller.submit_command("rollout", Op.SAMPLE, b"{}")
    status = replace(status, workers={sampler.worker: replace(observed, holding=(first, second))})
    plan = await self.controller.take("node", "boot", status)
    self.assertFalse(any(g.work for g in plan.grants))


class TestLocalQuantum(unittest.TestCase):
  def test_ready_runs_share_service_even_when_commands_have_different_costs(self):
    heads = [Cmd(run, "1-0", Op.FORWARD_BACKWARD, b"") for run in ("slow", "fast")]
    service = {"slow": 0.0, "fast": 0.0}
    for _ in range(11):
      run = rank_runs(heads, service.__getitem__)[0].run
      service[run] += 10 if run == "slow" else 1
    self.assertEqual(service, {"slow": 10.0, "fast": 10.0})

  def test_equal_service_uses_numeric_stream_arrival_order(self):
    heads = [
      Cmd("later", "10-0", Op.OPTIM_STEP, b""),
      Cmd("same_ms_later", "9-10", Op.OPTIM_STEP, b""),
      Cmd("first", "9-2", Op.OPTIM_STEP, b""),
    ]
    self.assertEqual([c.run for c in rank_runs(heads, lambda _: 0)], ["first", "same_ms_later", "later"])

  def test_account_lag_precedes_run_service_and_arrival(self):
    controller = inventory(self, nodes={"node": 1}, accounts={"current": "alice", "save": "alice", "waiting": "bob"})
    for run in ("current", "save", "waiting"):
      controller.submit_command(run, Op.OPTIM_STEP, {})
    controller.db.sql("UPDATE training_runs SET fair_ms=1000 WHERE id='waiting'")
    controller.db.sql("INSERT INTO accounts(id,service,seen,lag) VALUES('alice',110,100,10),('bob',0,0,5)")
    allocator = Allocator(controller, "node")
    self.assertEqual(next(allocator.turns(Counter())).id, "waiting")
    self.assertEqual(controller.state().describe(controller.nodes)["lag"], {"alice": 5, "bob": 10})
    # Drift smaller than the scheduler's precision still breaks ties by run service and numeric arrival.
    controller.db.sql("UPDATE accounts SET lag=CASE WHEN id='bob' THEN 1e-12 ELSE 0 END")
    self.assertEqual(next(Allocator(controller, "node").turns(Counter())).id, "current")

  def test_continuous_sampler_saves_share_a_trainer_with_training_work(self):
    heads = [Cmd("saving", "1-0", Op.SAVE_WEIGHTS_FOR_SAMPLER, b""), Cmd("training", "2-0", Op.OPTIM_STEP, b"")]
    service = {"saving": 0, "training": 0}
    for _ in range(12):
      run = rank_runs(heads, service.__getitem__)[0].run
      service[run] += 3 if run == "saving" else 1
    self.assertEqual(service, {"saving": 9, "training": 9})

  def test_sampler_wave_obeys_account_and_version_limits_and_rotates_within_them(self):
    queues = {
      run: [Cmd(run, f"{i}-{j}", Op.SAMPLE, b"{}") for j in range(3)] for i, run in enumerate(("a1", "a2", "a3", "b1"))
    }
    versions = {"a1": "v1", "a2": "v1", "a3": "v2", "b1": "v1"}
    rows = {r: [Sample(r, cmd.entry_id, cmd.body, cmd.cost, versions[r], 0) for cmd in q] for r, q in queues.items()}
    heads = [q[0] for q in rows.values()]

    def admit(n, credit=None):
      with mock.patch("tinyrl.types.MAX_SEQS", n), mock.patch("tinyrl.types.MAX_LORAS", 1):
        items = admit_samples(
          heads,
          lambda h: rows[h.run],
          lambda r: r[0],
          Budget({"a": 1, "b": 1}, credit or {}),
          lambda _: 0,
          WorkerSpec(Role.SAMPLER, lora=True),
          [],
          n,
        )
      return [c.run for c in items]

    self.assertEqual(admit(4), ["a1", "b1", "a2", "b1"])
    self.assertEqual(admit(3, {"a": -2}), ["b1", "b1", "a1"])
