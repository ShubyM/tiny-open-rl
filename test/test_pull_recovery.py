import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tinyrl.control.ledger import Ledger
from tinyrl.node import NodeDaemon, WorkerHandle
from tinyrl.types import (
  Charge,
  Cmd,
  FencedError,
  Grant,
  LocalWorker,
  NodePlan,
  NodeStatus,
  Op,
  Release,
  Reply,
  Residency,
  Role,
  Run,
  RunStatus,
  Work,
  WorkerSpec,
)
from tinyrl.wire import Out, Seq
from tinyrl.workers.sampler import Sampler


class TestPullRecovery(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.control = SimpleNamespace(finish=AsyncMock(return_value=True), detach=AsyncMock(return_value=True))
    self.node = NodeDaemon(self.control, gpus=2, gpu_mib=0, store=Mock())
    self.addAsyncCleanup(self.node.close)

  def grant(self, worker, block, spec=WorkerSpec(), version=None):
    cmd = Cmd(worker, "1-1", Op.SAMPLE if spec.role == Role.SAMPLER else Op.CREATE_MODEL, b"{}")
    return Grant(worker, spec, block, (Work(cmd, version=version),))

  async def test_blocked_pull_cannot_extend_local_lease_or_keep_child_alive(self):

    async def blocked(*args, **kwargs):
      await asyncio.Event().wait()

    self.control.take = AsyncMock(side_effect=blocked)
    old = self.node.boot_id
    process = SimpleNamespace(close=AsyncMock(), proc=None)
    self.node.workers["old"] = WorkerHandle("old", WorkerSpec(), process, resident=(0,))
    with patch("tinyrl.node.LEASE_MS", 50):
      self.assertFalse(await asyncio.wait_for(self.node.step_once(), 1))
    self.assertNotEqual(old, self.node.boot_id)
    self.assertFalse(self.node.workers)
    process.close.assert_awaited_once()

  async def test_races_and_stale_grants_never_admit_overlapping_physical_work(self):
    first = self.grant("first", (0,))
    other = self.grant("other", (0,))
    parked = asyncio.Event()
    first_model = SimpleNamespace(park=AsyncMock(side_effect=parked.wait), close=AsyncMock(), proc=None)
    worker = self.node.workers["first"] = WorkerHandle("first", first.spec, first_model, resident=(0,))
    self.node.spawn = Mock(side_effect=AssertionError("overlapping process opened"))
    self.node.apply(NodePlan([other], {"first": Release.PARK}))
    await asyncio.sleep(0)
    self.node.apply(NodePlan([other]))
    self.node.spawn.assert_not_called()
    parked.set()
    await worker.op_task
    self.assertFalse(worker.resident)
    startup = asyncio.Event()
    self.node.spawn.side_effect = lambda w, s, g: WorkerHandle(
      w, s, SimpleNamespace(resume=AsyncMock(side_effect=startup.wait), close=AsyncMock(), proc=None)
    )
    self.node.apply(NodePlan([other, self.grant("third", (0,)), self.grant("bad", (1, 2))]))
    self.assertEqual(set(self.node.workers), {"first", "other"})
    self.assertEqual(self.node.workers["other"].observe(0).current, (0,))

  async def test_failed_spawn_terminates_the_claim_with_its_original_error(self):
    self.node.spawn = Mock(side_effect=OSError("launcher failed"))
    turn = self.grant("trainer", (1,))
    self.node.apply(NodePlan([turn]))
    await asyncio.gather(*self.node.workers["trainer"].running.values())
    args, kw = self.control.finish.await_args
    self.assertEqual(args[3], turn.work[0].cmd.request_id)
    self.assertFalse(args[4].ok)
    self.assertIn(b"launcher failed", args[4].body)
    self.assertTrue(kw["dead"])

  async def test_failed_resume_reserves_its_gpu_until_the_device_process_exits(self):
    close_started, release = asyncio.Event(), asyncio.Event()

    async def close():
      close_started.set()
      await release.wait()

    def spawn(wid, spec, gpus):
      model = SimpleNamespace(resume=AsyncMock(side_effect=RuntimeError("CUDA init failed")), close=close, proc=None)
      return WorkerHandle(wid, spec, model)

    self.node.spawn = Mock(side_effect=spawn)
    bad, other = self.grant("bad", (0,)), self.grant("other", (0,))
    self.node.apply(NodePlan([bad]))
    worker = self.node.workers["bad"]
    await asyncio.gather(*worker.running.values())
    self.node.apply(NodePlan([other]))
    await close_started.wait()
    try:
      self.assertEqual(worker.observe(0).current, (0,))
      self.node.apply(NodePlan([other]))
      self.assertNotIn("other", self.node.workers)
    finally:
      release.set()
      await worker.op_task
    self.node.apply(NodePlan([other]))
    self.assertIn("other", self.node.workers)

  async def test_evicted_staged_version_is_released_before_any_gpu_is_occupied(self):
    sample = self.grant("s", (0,), WorkerSpec(Role.SAMPLER), "version-a")
    with tempfile.TemporaryDirectory() as root:
      folder = Path(root, "version-a")
      folder.mkdir()
      self.node.staged = {"version-a": str(folder)}
      folder.rmdir()
      self.node.spawn = Mock()
      self.node.apply(NodePlan([sample]))
      self.node.spawn.assert_not_called()
      self.control.take = AsyncMock(return_value=NodePlan())
      await self.node.step_once()
      self.assertFalse(self.control.take.await_args.args[2].staged)

  async def test_detach_during_a_claim_preserves_resident_revision_for_replay(self):
    model = SimpleNamespace(call=AsyncMock(return_value="snap"), close=AsyncMock(), proc=None)
    local = self.node.workers["w"] = WorkerHandle("w", WorkerSpec(), model, resident=(0,))
    local.loaded["a"] = Residency(revision="a/1")
    self.control.detach.return_value = None
    await self.node.detach_run(local, "a", drop=True)
    model.call.assert_awaited_once()
    self.assertEqual(local.loaded["a"].revision, "a/1")
    self.assertEqual(self.control.detach.await_args.kwargs, {"revision": "a/1"})

  async def test_cancelled_adapter_waiter_leaves_the_single_gpu_load_for_its_sibling(self):
    started, release = asyncio.Event(), asyncio.Event()

    async def load(ckpt):
      started.set()
      await release.wait()

    model = SimpleNamespace(load=AsyncMock(side_effect=load), close=AsyncMock())
    worker = WorkerHandle("s", WorkerSpec(Role.SAMPLER), model)
    ref = ("/tmp/checkpoint", "version")
    first, second = [asyncio.create_task(worker.load_shared(ref, Charge())) for _ in range(2)]
    await started.wait()
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    self.assertEqual(worker.wave.active, 1)
    third = asyncio.create_task(worker.load_shared(ref, Charge()))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(second, third)
    model.load.assert_awaited_once()
    self.assertEqual((worker.wave.active, worker.loads), (0, {}))
    release.clear()
    started.clear()
    last = asyncio.create_task(worker.load_shared(ref, Charge()))
    await started.wait()
    last.cancel()
    await asyncio.gather(last, return_exceptions=True)
    self.assertEqual((worker.wave.active, worker.loads), (0, {}))

  async def test_gpu_charge_ends_before_durable_stability_upload(self):
    stages = []

    async def sample(job, name):
      stages.append(("gpu", worker.wave.active))
      return Out([Seq([7], [-0.5], [{7: -0.5}], True)], [])

    def write_blob(data, *, durable):
      stages.append(("blob", worker.wave.active))
      return "version"

    sampler = Sampler("base", True, engine=Mock(), store=SimpleNamespace(put_blob=write_blob))
    sampler.running = SimpleNamespace(sample=sample)
    worker = WorkerHandle("s", WorkerSpec(Role.SAMPLER, lora=True), sampler, resident=(0,))
    cmd = Cmd("s", "1-1", Op.SAMPLE, b'{"prompt":[1],"record_stability_info":true}')
    result = await worker.sample(Work(cmd), sampler.store, None, Charge())
    self.assertTrue(result.ok, result.body)
    self.assertEqual(stages, [("gpu", 1), ("blob", 0)])


class TestEpochFencing(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.path = str(Path(directory.name, "state.db"))
    self.bus = Ledger(self.path)

  async def asyncTearDown(self):
    await self.bus.aclose()

  async def test_lost_mutated_worker_fails_its_next_command_without_a_grant(self):
    self.bus.create_run(Run("r", "tiny", 8))
    first = self.bus.submit_command("r", Op.OPTIM_STEP, b"{}")
    [grant] = (await self.bus.take("east", "boot", NodeStatus(1))).grants
    self.assertTrue(
      self.bus.finish("east", "boot", grant.worker, first, Reply(True, "application/json", b"{}"), revision=first)
    )
    second = self.bus.submit_command("r", Op.OPTIM_STEP, b"{}")
    plan = await self.bus.take("east", "boot", NodeStatus(1))
    self.assertFalse(plan.grants)
    self.assertFalse((await self.bus.wait_for_reply(second, 0)).ok)
    self.assertEqual(self.bus.runs["r"].status, RunStatus.LOST)

  async def test_unseen_grant_for_dirty_state_is_failed_after_its_process_disappears(self):
    self.bus.create_run(Run("r", "tiny", 8))
    first = self.bus.submit_command("r", Op.OPTIM_STEP, b"{}")
    [g] = (await self.bus.take("east", "boot", NodeStatus(1))).grants
    self.bus.finish("east", "boot", g.worker, first, Reply(True, "application/json", b"{}"), revision=first)
    second = self.bus.submit_command("r", Op.OPTIM_STEP, b"{}")
    live = NodeStatus(1, workers={g.worker: LocalWorker(current=(0,), loaded={"r": Residency(False)})})
    [next_g] = (await self.bus.take("east", "boot", live)).grants
    self.assertEqual(next_g.work[0].cmd.request_id, second)
    # The second grant response was lost. The worker then exits before acknowledging anything.
    plan = await self.bus.take("east", "boot", NodeStatus(1))
    self.assertFalse(plan.grants)
    self.assertFalse((await self.bus.wait_for_reply(second, 0)).ok)
    self.assertEqual(self.bus.runs["r"].status, RunStatus.LOST)

  async def test_equal_boot_strings_on_different_hosts_survive_replacement_and_restart(self):
    for host in ("east", "west"):
      await self.bus.take(host, "same", NodeStatus(1))
    await self.bus.take("east", "next", NodeStatus(1))
    self.assertEqual(self.bus.live_nodes(), {"east": 1, "west": 1})
    await self.bus.aclose()
    self.bus = Ledger(self.path)
    self.assertFalse(self.bus.live_nodes())
    await self.bus.take("west", "same", NodeStatus(1))
    with self.assertRaises(FencedError):
      await self.bus.take("east", "same", NodeStatus(1))
    # A boot without a single request still expires across the controller restart.
    self.bus.nodes["east"].until = 0
    self.bus.maintain()
    with self.assertRaises(FencedError):
      await self.bus.take("east", "next", NodeStatus(1))
    self.assertEqual(self.bus.live_nodes(), {"west": 1})

  async def test_fence_and_trainer_cleanup_rollback_together(self):
    self.bus.create_run(Run("r", "tiny", 8))
    req = self.bus.submit_command("r", Op.OPTIM_STEP, b"{}")
    [grant] = (await self.bus.take("east", "boot", NodeStatus(1))).grants
    self.bus.db.conn.execute("""CREATE TRIGGER fail_release BEFORE DELETE ON kv WHEN old.ns='cmds'
      BEGIN SELECT RAISE(ABORT, 'write failed'); END""")
    with self.assertRaises(sqlite3.IntegrityError):
      self.bus.expire_node("east", "boot")
    self.assertIn("east", self.bus.nodes)
    self.assertEqual(self.bus.meta["live_boots"], {"east": "boot"})
    self.assertFalse(self.bus.meta.get("expired_boots"))
    self.assertIsNone(self.bus.inbox.read_reply(req, False, 1))
    self.assertEqual(self.bus.inbox.pending[req].owner, (grant.worker, "east", "boot"))
    self.bus.db.conn.execute("DROP TRIGGER fail_release")
    self.bus.expire_node("east", "boot")
    self.assertFalse((await self.bus.wait_for_reply(req, 0)).ok)
