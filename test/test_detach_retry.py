import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tinyrl.control.ledger import Ledger
from tinyrl.node import NodeDaemon, WorkerHandle
from tinyrl.types import NodePlan, Release, Residency, Run, WorkerSpec


class TestDetachRetry(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.control = SimpleNamespace(take=AsyncMock(return_value=NodePlan()))
    self.node = NodeDaemon(self.control, node="n", gpu_mib=0, store=Mock())
    self.node.swept = float("inf")
    self.addAsyncCleanup(self.node.close)
    self.model = SimpleNamespace(call=AsyncMock(), close=AsyncMock())
    self.worker = self.node.workers["w"] = WorkerHandle("w", WorkerSpec(lora=True), self.model)
    self.worker.loaded = {r: Residency(revision=f"{r}/1") for r in ("a", "b")}

  async def finish_release(self, task):
    async with asyncio.timeout(1):
      while not task.done():
        await self.node.step_once()
        await asyncio.sleep(0)
    await task

  async def test_stop_saves_other_runs_and_retries_only_the_failed_snapshot(self):
    self.model.call.side_effect = [OSError("storage unavailable"), "snapshot-b", "snapshot-a"]
    with patch("tinyrl.node.TICK", 0):
      await self.finish_release(asyncio.create_task(self.node.release(self.worker, "stop")))
    self.assertIs(self.node.workers["w"], self.worker)
    self.assertEqual(self.worker.loaded, {"a": Residency(revision="a/1")})
    self.model.close.assert_not_awaited()
    await self.finish_release(asyncio.create_task(self.node.release(self.worker, "stop")))
    physical = [
      (w, rid, image) for call in self.control.take.await_args_list for w, rid, image in call.args[2].detaching
    ]
    self.assertEqual(
      physical, [("w", "b", Residency(False, "b/1", "snapshot-b")), ("w", "a", Residency(False, "a/1", "snapshot-a"))]
    )
    self.assertEqual([call.args[:2] for call in self.model.call.await_args_list], [("save_run", r) for r in "aba"])
    self.assertEqual(self.node.workers, {})
    self.model.close.assert_awaited_once()

  async def test_lost_acknowledgement_replays_the_same_snapshot_before_dropping_its_source(self):
    ledger = Ledger(":memory:")
    self.addAsyncCleanup(ledger.aclose)
    del self.worker.loaded["b"]
    ledger.create_run(Run("a", "base", 4))
    owner = "w", self.node.id, self.node.boot_id
    with ledger.db:
      ledger.sql(
        "UPDATE training_runs SET status='live',owner_wid=?,owner_node=?,owner_boot=?,revision='a/1' WHERE id='a'",
        owner,
      )
    self.model.call.return_value = "snapshot-a"
    reports = []

    async def take(node, boot, state, wait_ms):
      plan = await ledger.take(node, boot, state, wait_ms)
      reports.append(state.detaching)
      if len(reports) == 1:
        raise ConnectionResetError("reply lost after commit")
      return plan

    self.control.take = take
    task = asyncio.create_task(self.node.detach_run(self.worker, "a", drop=True))
    async with asyncio.timeout(1):
      while not self.node.detaching:
        await asyncio.sleep(0)
    self.assertFalse(await self.node.step_once())
    self.assertEqual((ledger.record("a").status, ledger.record("a").snapshot), ("saved", "snapshot-a"))
    self.assertIn("a", self.worker.loaded)
    self.assertTrue(await self.node.step_once())
    await task
    self.assertEqual(reports[0], reports[1])
    self.assertEqual(
      [call.args[:2] for call in self.model.call.await_args_list], [("save_run", "a"), ("drop_run", "a")]
    )
    self.assertNotIn("a", self.worker.loaded)

  async def test_permanent_save_error_never_publishes_a_snapshot_during_forced_drain(self):
    self.model.call.side_effect = OSError("storage unavailable")
    self.control.take.return_value = NodePlan(release={"w": Release.STOP})
    self.node.begin_drain()
    with patch("tinyrl.node.TICK", 0.01), patch("tinyrl.node.DRAIN_S", 0.08):
      await asyncio.wait_for(self.node.serve(), 2)
    self.assertGreater(self.model.call.await_count, 2)
    self.assertFalse(any(call.args[2].detaching for call in self.control.take.await_args_list))
    self.model.close.assert_awaited_once()
