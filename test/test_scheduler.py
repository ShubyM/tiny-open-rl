import asyncio
import json
import tempfile
import time
import unittest
from collections import Counter
from unittest import mock

import torch

from test.execution import InlineProcess, TestNode
from test.helpers import ControllerTest, FakeEngine, new_id, tiny
from test.test_api import proto_body
from test.test_grants import inventory
from test.test_sampler import JOB
from test.test_trainer import LORA, counting
from tinyrl.control.fairness import Budget, admit_samples, divide, entitlements, rank_runs
from tinyrl.control.scheduler import QUANTUM_MS
from tinyrl.proto import tinker_public_pb2 as pb
from tinyrl.storage.store import Store
from tinyrl.types import Cmd, Op, Role, Run
from tinyrl.workers.model import Model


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
    from tinyrl.control.scheduler import Allocator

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
    from tinyrl.control.queue import Sample
    from tinyrl.types import WorkerSpec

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


def plain_fleet(capacity, demand, weights=None):
  return divide(demand, [(capacity, Counter())], weights or {})


class TestMultiNodeFairness(unittest.TestCase):
  def test_waterfill_equal_capped_and_weighted(self):
    self.assertEqual(plain_fleet(2, {"a": 1, "b": 1, "c": 1}), {"a": 2 / 3, "b": 2 / 3, "c": 2 / 3})
    self.assertEqual(plain_fleet(4, {"a": 1, "b": 4, "c": 4}), {"a": 1.0, "b": 1.5, "c": 1.5})
    self.assertEqual(plain_fleet(4, {"a": 4, "b": 4}, {"a": 3.0, "b": 1.0}), {"a": 3.0, "b": 1.0})
    self.assertEqual(plain_fleet(8, {"a": 1, "b": 2}), {"a": 1.0, "b": 2.0})

  def test_capped_accounts_leave_their_unused_capacity_to_the_weighted_tail(self):
    # Once the heavy account reaches its cap, even a tiny remaining weight must still receive the rest.
    self.assertEqual(plain_fleet(3, {"heavy": 1, "small": 6}, {"heavy": 1e20, "small": 1}), {"heavy": 1, "small": 2})
    demand = {str(n): 1 + n % 131 for n in range(1200)}
    weight = {a: 1 + int(a) % 17 for a in demand}
    capacity = sum(demand.values()) / 3
    rates = plain_fleet(capacity, demand, weight)
    self.assertAlmostEqual(sum(rates.values()), capacity)
    unit = max(rates[a] / weight[a] for a in rates)
    for a in demand:
      self.assertAlmostEqual(rates[a], min(demand[a], weight[a] * unit))

  def test_small_jobs_can_satisfy_an_accounts_share_without_using_the_only_wide_block(self):
    demand = {2: {"mixed": 2, "wide": 2}, 1: {"mixed": 2}}
    self.assertEqual(entitlements(demand, (2, 1, 1), {}), {"mixed": 2, "wide": 2})
    self.assertEqual(entitlements({2: {"wide": 10}}, (3, 3), {}), {"wide": 4})

  def test_a_mixed_account_can_fill_its_small_jobs_after_the_gang_pool_is_full(self):
    nodes = (4, 3, 2, 1)
    demand = {3: {"a": 6, "b": 12, "c": 12}, 1: {"c": 3}}
    weights = {"a": 9, "b": 2, "c": 3}
    rates = entitlements(demand, nodes, weights)
    self.assertEqual(rates["c"], 3)
    self.assertAlmostEqual(rates["a"] + rates["b"], 6)
    self.assertAlmostEqual(rates["a"] / rates["b"], 9 / 2)

  def test_update_lag_conserves_service_blocks_flicker_and_handles_async_deltas(self):
    equal = {"a": 1, "b": 1}

    def settle(opening, used, rates):
      budget = Budget(rates, opening)
      return budget.after(used, {}).credit

    self.assertEqual(settle({}, {"a": 300}, equal), {"a": -150, "b": 150})
    start = settle({}, {"a": 200}, equal)
    self.assertEqual(start, {"a": -100, "b": 100})
    for _ in range(5):
      start = settle(start, {}, equal)
      start = settle(start, {}, {"b": 1})
    self.assertEqual(start["a"], -100)
    self.assertNotIn("b", settle(start, {}, {}))
    self.assertNotIn("a", settle(start, {"b": 200}, {"b": 1}))
    start = settle({}, {"a": 100}, equal)
    start = settle(start, {"a": 150, "b": 50}, equal)
    self.assertEqual(start, {"a": -100, "b": 100})
    self.assertEqual(settle(start, {"b": 30}, equal), {"a": -85, "b": 85})


class TestMultiNodeExecution(ControllerTest):
  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.bucket = f"file://{tempfile.mkdtemp()}"
    self.nodes: list[TestNode] = []
    self.tasks: list[asyncio.Task] = []

  async def asyncTearDown(self):
    for task in self.tasks:
      task.cancel()
    await asyncio.gather(*self.tasks, return_exceptions=True)
    for node in self.nodes:
      await node.aclose()
    await super().asyncTearDown()

  async def add_node(self, name: str, gpus: int = 1, engine=FakeEngine) -> TestNode:
    store = Store(self.bucket, cache=tempfile.mkdtemp())
    node = TestNode(self.controller, store=store, gpus=gpus, node=name, engine=engine)
    self.nodes.append(node)
    await node.tick()

    async def loop():
      while True:
        await node.tick()
        await asyncio.sleep(0.01)

    self.tasks.append(asyncio.create_task(loop()))
    return node

  def start_scheduler(self) -> None:
    self.start_maintenance(0.01)

  async def submit(self, run: str, op: Op, body: bytes = b"", cost: int = 100) -> str:
    req = self.controller.submit_command(run, op, body, cost=cost)
    assert req is not None
    return req

  async def run_cmd(self, run: str, op: Op, body: bytes = b"", cost: int = 100) -> bytes:
    reply = await self.controller.wait_for_reply(await self.submit(run, op, body, cost), 10)
    self.assertTrue(reply.ok, reply.body)
    return reply.body

  async def create(self, run: str, rank: int = 0, lora: dict | None = None, **kw) -> None:
    cfg = {} if lora is None else lora
    self.controller.create_run(Run(run, "tiny", rank, lora=cfg, **kw))
    await self.submit(run, Op.CREATE_MODEL, json.dumps({"base_model": "tiny", "rank": rank, "lora": cfg}).encode())

  async def until(self, pred, timeout: float = 10.0) -> None:
    async with asyncio.timeout(timeout):
      while not await pred():
        await asyncio.sleep(0.01)

  def live_params(self, run: str) -> dict[str, torch.Tensor]:
    for node in self.nodes:
      for proc, h in node.workers.items():
        if run in h.loaded and proc in node.processes:
          return node.processes[proc].trainer.model.runs[run].params
    raise AssertionError(f"no live owner found for {run}")

  async def test_the_plan_is_written_only_when_it_changes(self):
    from tinyrl.types import NodeStatus

    await self.controller.take("n", "bn", NodeStatus(1))
    self.controller.create_run(Run("r", "tiny", 4, lora=LORA, account="acct"))
    writes = []
    self.controller.db.set_trace_callback(
      lambda stmt: writes.append(stmt) if "INSERT INTO accounts(id,lag)" in stmt else None
    )
    try:
      self.controller.maintain()
      self.controller.maintain()
      self.assertFalse(writes)
      for expected in (1, 2):
        self.controller.db.sql(
          "INSERT INTO accounts(id,service) VALUES('acct',5) ON CONFLICT(id) DO UPDATE SET service=service+5"
        )
        self.controller.maintain()
        self.assertEqual(len(writes), expected)
        self.controller.maintain()
      self.controller.create_run(Run("r2", "tiny", 4, lora=LORA, account="acct"))
      self.controller.maintain()
      self.controller.nodes.pop("n", None)
      await self.controller.take("m", "bm", NodeStatus(1))
      self.assertEqual(len(writes), 2)
    finally:
      self.controller.db.set_trace_callback(None)
    self.assertTrue(
      {"home", "procs", "made"}.isdisjoint(r.name for r in self.controller.db.sql("PRAGMA table_info(accounts)"))
    )

  async def test_new_node_rebalances_mid_accumulation_with_exact_model_parameters(self):
    opt = json.dumps({"adam_params": {"learning_rate": 1e-2}}).encode()
    await self.add_node("node-a", gpus=1)
    self.start_scheduler()
    r1, r2, ctrl = new_id(), new_id(), new_id()
    for r in (r1, r2):
      await self.create(r)
      await self.run_cmd(r, Op.FORWARD_BACKWARD, proto_body(r, 10))
      await self.run_cmd(r, Op.OPTIM_STEP, opt)
      await self.run_cmd(r, Op.FORWARD_BACKWARD, proto_body(r, 10))

    await self.add_node("node-b", gpus=1)
    reqs = [
      (await self.submit(r, Op.FORWARD_BACKWARD, proto_body(r, 8)), await self.submit(r, Op.OPTIM_STEP, opt))
      for r in (r1, r2)
    ]
    for a, b in reqs:
      self.assertTrue((await self.controller.wait_for_reply(a, 10)).ok)
      self.assertTrue((await self.controller.wait_for_reply(b, 10)).ok)

    state = self.controller.state()
    self.assertEqual({state.procs[state.home[r]].node for r in (r1, r2)}, {"node-a", "node-b"})

    ref = Model(tiny)
    ref.create_run(ctrl, "tiny", 0, {})
    for n, step_after in ((10, True), (10, False), (8, True)):
      ref.forward_backward(ctrl, [counting(n, 0), counting(n, 40)], "cross_entropy", {}, False)
      if step_after:
        ref.optim_step(ctrl, {"learning_rate": 1e-2})
    expected, _ = ref.state_dict(ctrl)
    for r in (r1, r2):
      uri = f"tinker://{r}/weights/after-rebalance"
      await self.run_cmd(r, Op.SAVE_WEIGHTS, json.dumps({"uri": uri}).encode())
      version = self.controller.db.get_checkpoint(uri).version
      actual, _ = await asyncio.to_thread(self.nodes[0].store.get, version)
      torch.testing.assert_close(actual, expected)

  async def test_ready_trainer_runs_while_sampler_stays_backlogged_on_one_gpu(self):
    sampling, release = asyncio.Event(), asyncio.Event()

    class BusySampler(FakeEngine):
      async def sample(self, job, name):
        sampling.set()
        await release.wait()
        await asyncio.sleep(0.01)
        return await super().sample(job, name)

    with (
      mock.patch("tinyrl.control.scheduler.QUANTUM_MS", 15),
      mock.patch("tinyrl.types.MAX_SEQS", 2),
    ):
      await self.add_node("shared", gpus=1, engine=BusySampler)
      self.start_scheduler()
      await self.create("train", account="team")
      await self.run_cmd("train", Op.FORWARD_BACKWARD, proto_body("train", 6))
      self.controller.create_run(Run("sample", "tiny", 4, role=Role.SAMPLER, account="team"))
      for _ in range(64):
        await self.submit("sample", Op.SAMPLE, json.dumps(JOB).encode())
      try:
        await asyncio.wait_for(sampling.wait(), 5)
        requests = [await self.submit("train", Op.OPTIM_STEP, b'{"adam_params":{}}') for _ in range(3)]
      finally:
        release.set()
      for request in requests:
        self.assertTrue((await self.controller.wait_for_reply(request, 5)).ok)
      self.assertGreater((self.controller.queued_and_in_flight("sample"))["queued"], 0)

  async def test_shared_trainer_splits_gpu_time_by_account_not_run_count(self):
    node = await self.add_node("single-gpu")
    accounts = {new_id(): account for account in ("alice", "alice", "alice", "bob")}
    observed = {account: 0.0 for account in accounts.values()}
    completed = []
    original = InlineProcess.call

    async def timed_call(process, method, *args):
      if method != "execute" or args[0].op != Op.OPTIM_STEP:
        return await original(process, method, *args)
      run = args[0].run
      start = time.monotonic()
      await asyncio.sleep(0.012 if accounts[run] == "alice" else 0.004)
      result = await original(process, method, *args)
      observed[accounts[run]] += time.monotonic() - start
      completed.append(run)
      return result

    self.start_scheduler()
    for run, account in accounts.items():
      self.controller.create_run(Run(run, "tiny", 4, lora=LORA, account=account))
      await self.run_cmd(run, Op.CREATE_MODEL, json.dumps({"base_model": "tiny", "rank": 4, "lora": LORA}).encode())
    with mock.patch.object(InlineProcess, "call", timed_call):
      for run in accounts:
        for _ in range(100):
          self.controller.submit_command(run, Op.OPTIM_STEP, b'{"adam_params":{}}')
      async with asyncio.timeout(30):
        while len(completed) < 80:
          await asyncio.sleep(0.005)

    self.assertEqual(len(node.processes), 1)
    self.assertEqual(set(completed), set(accounts))
    self.assertAlmostEqual(observed["alice"] / sum(observed.values()), 0.5, delta=0.2)

  async def test_second_gpu_on_an_existing_node_splits_two_active_adapters_without_losing_gradients(self):
    node = await self.add_node("node", gpus=1)
    self.start_scheduler()
    runs = [new_id(), new_id()]
    for rid in runs:
      await self.create(rid, rank=4, lora=LORA)
      await self.run_cmd(rid, Op.FORWARD_BACKWARD, proto_body(rid, 10))
    self.assertEqual(len(set(self.controller.state().home.values())), 1)
    node.gpus = 2
    adam = {"learning_rate": 1e-2}
    requests = []
    for rid in runs:
      requests.append(await self.submit(rid, Op.FORWARD_BACKWARD, proto_body(rid, 9)))
      requests.append(await self.submit(rid, Op.OPTIM_STEP, json.dumps({"adam_params": adam}).encode()))
    for req in requests:
      reply = await self.controller.wait_for_reply(req, 10)
      self.assertTrue(reply.ok, reply.body)
    placed = self.controller.state().home
    self.assertNotEqual(placed[runs[0]], placed[runs[1]])
    self.assertEqual({node.workers[placed[r]].resident for r in runs}, {(0,), (1,)})
    ref = Model(tiny)
    for rid in runs:
      ref.create_run(rid, "tiny", 4, LORA)
      for n in (10, 9):
        ref.forward_backward(rid, [counting(n, 0), counting(n, 40)], "cross_entropy", {}, False)
      ref.optim_step(rid, adam)
      torch.testing.assert_close(self.live_params(rid), ref.runs[rid].params, rtol=0, atol=0)

  async def test_lora_runs_split_onto_new_node_and_merge_back_with_exact_weights(self):
    opt = json.dumps({"adam_params": {"learning_rate": 1e-2}}).encode()
    await self.add_node("node-a", gpus=1)
    self.start_scheduler()
    r1, r2 = new_id(), new_id()
    for r in (r1, r2):
      await self.create(r, rank=4, lora=LORA)
      await self.run_cmd(r, Op.FORWARD_BACKWARD, proto_body(r, 10))
      await self.run_cmd(r, Op.OPTIM_STEP, opt)
    s0 = self.controller.state()
    self.assertEqual(s0.home[r1], s0.home[r2])

    await self.add_node("node-b", gpus=1)
    futs = [
      (await self.submit(r, Op.FORWARD_BACKWARD, proto_body(r, 9)), await self.submit(r, Op.OPTIM_STEP, opt))
      for r in (r1, r2)
    ]
    for a, b in futs:
      self.assertTrue((await self.controller.wait_for_reply(a, 10)).ok)
      self.assertTrue((await self.controller.wait_for_reply(b, 10)).ok)
    s1 = self.controller.state()
    self.assertNotEqual(s1.home[r1], s1.home[r2])
    self.assertEqual({s1.procs[s1.home[r]].node for r in (r1, r2)}, {"node-a", "node-b"})

    excl = new_id()
    await self.create(excl, exclusive=True)
    await self.run_cmd(excl, Op.FORWARD_BACKWARD, proto_body(excl, 6))

    async def merged() -> bool:
      st = self.controller.state()
      return st.home.get(r1) == st.home.get(r2)

    for r in (r1, r2):
      await self.run_cmd(r, Op.FORWARD_BACKWARD, proto_body(r, 11))
      await self.run_cmd(r, Op.OPTIM_STEP, opt)

    await self.until(merged)
    ref = Model(tiny)
    for r in (r1, r2):
      ref.create_run(r, "tiny", 4, LORA)
      for n in (10, 9, 11):
        ref.forward_backward(r, [counting(n, 0), counting(n, 40)], "cross_entropy", {}, False)
        ref.optim_step(r, {"learning_rate": 1e-2})
      torch.testing.assert_close(self.live_params(r), ref.runs[r].params)

  async def test_stateless_sampler_scales_out_across_nodes_recovers_crash_and_scales_in(self):
    served_by: list[int] = []

    class SlowEngine(FakeEngine):
      async def sample(self, job: dict, name: str | None):
        served_by.append(id(self))
        await asyncio.sleep(0.05)
        return await super().sample(job, name)

    await self.add_node("node-a", gpus=1, engine=SlowEngine)
    await self.add_node("node-b", gpus=1, engine=SlowEngine)
    self.start_scheduler()

    sid = new_id()
    self.controller.create_run(Run(sid, "tiny", 4, role=Role.SAMPLER, account="team-s"))
    total_cmds = 12
    payload = json.dumps(JOB).encode()
    with mock.patch("tinyrl.types.MAX_SEQS", 2), mock.patch("tinyrl.control.scheduler.MAX_SEQS", 4):
      reqs = [await self.submit(sid, Op.SAMPLE, payload, cost=50) for _ in range(total_cmds)]

      async def scaled_out() -> bool:
        st = self.controller.state()
        return len(st.procs_of(sid)) >= 2 and len(set(served_by)) >= 2

      await self.until(scaled_out)
      for req in reqs:
        reply = await self.controller.wait_for_reply(req, 10)
        self.assertTrue(reply.ok)
        self.assertEqual(len(pb.SampleResponse.FromString(reply.body).sequences), 1)

    self.assertEqual((self.controller.get_run(sid))["tokens"], total_cmds * 50)
    svc_before = self.controller.service["team-s"]
    self.assertGreaterEqual(svc_before, total_cmds * 20.0)

    async def scaled_in() -> bool:
      return len(self.controller.state().procs_of(sid)) == 1

    await self.until(scaled_in)

    # Simulate the active sampler's node dying mid-sample -> surviving node reclaims and answers.
    st = self.controller.state()
    active_node = st.procs[st.procs_of(sid)[0]].node
    req = self.controller.submit_command(sid, Op.SAMPLE, payload, cost=50)
    self.controller.nodes[active_node].until = 0.0
    self.assertTrue((await self.controller.wait_for_reply(req, 5)).ok)
    self.assertEqual((self.controller.get_run(sid))["tokens"], (total_cmds + 1) * 50)
    self.assertGreater(self.controller.service["team-s"], svc_before)

  async def test_controller_enforces_gpu_exclusivity_oversized_rejection_and_single_writer(self):
    node_a = await self.add_node("node-a", gpus=1)
    node_b = await self.add_node("node-b", gpus=1)
    self.start_scheduler()
    r1, r2, gang = new_id(), new_id(), new_id()
    await self.create(r1)
    await self.create(r2)
    await self.create(gang, gpus=2)

    fb, opt = proto_body(r1, 10), json.dumps({"adam_params": {"learning_rate": 1e-2}}).encode()
    futs = []
    for _ in range(3):
      futs.append(await self.submit(r1, Op.FORWARD_BACKWARD, fb))
      futs.append(await self.submit(r1, Op.OPTIM_STEP, opt))

    for req in futs:
      async with asyncio.timeout(10):
        while (await self.controller.wait_for_reply(req, 0)) is None:
          for node in (node_a, node_b):
            flat = [g for h in node.workers.values() for g in h.resident]
            self.assertEqual(len(flat), len(set(flat)))  # GpuExclusive
            self.assertTrue(all(h.spec.gpus <= node.gpus for h in node.workers.values()))  # oversized gang rejected
          holders = [f"{n.id}:{p}" for n in (node_a, node_b) for p, h in n.workers.items() if r1 in h.loaded]
          self.assertLessEqual(len(holders), 1)  # SingleWriter
          await asyncio.sleep(0.005)
      self.assertTrue((await self.controller.wait_for_reply(req, 5)).ok)

    ref, ctrl = Model(tiny), new_id()
    ref.create_run(ctrl, "tiny", 0, {})
    for _ in range(3):
      ref.forward_backward(ctrl, [counting(10, 0), counting(10, 40)], "cross_entropy", {}, False)
      ref.optim_step(ctrl, {"learning_rate": 1e-2})
    torch.testing.assert_close(self.live_params(r1), ref.runs[ctrl].params)

  async def test_local_quantum_shares_one_gpu_and_overtime_hands_off_immediately(self):
    await self.add_node("node-a", gpus=1)
    self.start_scheduler()
    a, b = new_id(), new_id()
    before = time.monotonic()
    await self.create(a, account="alice")
    await self.run_cmd(a, Op.FORWARD_BACKWARD, proto_body(a, 6))
    pa = self.controller.state().home[a]
    w_a = self.nodes[0].workers[pa]
    # Push `a` past its minimum quantum (into OVERTIME) without touching `b` yet.
    self.assertGreaterEqual(w_a.resumed_at, before)
    w_a.resumed_at = expired = time.monotonic() - QUANTUM_MS / 1000 - 1.0
    # Running alone after the deadline keeps the original turn.
    await self.run_cmd(a, Op.FORWARD_BACKWARD, proto_body(a, 6))
    self.assertEqual(w_a.resumed_at, expired)
    # Late-joiner `b` arrives while `a` is busy in OVERTIME -> preempts without waiting a full 2s quantum.
    await self.create(b, account="bob")
    t0 = time.monotonic()
    fa = [await self.submit(a, Op.FORWARD_BACKWARD, proto_body(a, 6)) for _ in range(2)]
    fb = await self.submit(b, Op.FORWARD_BACKWARD, proto_body(b, 6))
    self.assertTrue((await self.controller.wait_for_reply(fb, 5)).ok)
    self.assertLess(time.monotonic() - t0, 1.5)
    for req in fa:
      self.assertTrue((await self.controller.wait_for_reply(req, 5)).ok)
    svc = self.controller.service
    self.assertGreater(svc["alice"], 0.0)
    self.assertGreater(svc["bob"], 0.0)


if __name__ == "__main__":
  unittest.main()
