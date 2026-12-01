import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tinyrl.control.ledger import Ledger
from tinyrl.node import NodeDaemon, WorkerHandle
from tinyrl.types import DetachRun, NodePlan, Release, Residency, Run, WorkerSpec


class TestDetachRetry(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.control = SimpleNamespace(take=AsyncMock(return_value=NodePlan()))
    self.node = NodeDaemon(self.control, node="n", gpu_mib=0, store=Mock())
    self.node.swept = float("inf")
    self.addAsyncCleanup(self.node.close)
    self.model = SimpleNamespace(call=AsyncMock(), close=AsyncMock())
    self.worker = self.node.workers["w"] = WorkerHandle("w", WorkerSpec(lora=True), self.model)
    self.worker.loaded = {r: Residency(revision=f"{r}/1") for r in ("a", "b")}

  async def test_stop_saves_other_runs_and_retries_only_the_failed_snapshot(self):
    saves = iter([OSError("storage unavailable"), "snapshot-b", "snapshot-a"])

    def physical(method, run, *args):
      if method == "save_run":
        result = next(saves)
        if isinstance(result, Exception):
          raise result
        return result

    self.model.call.side_effect = physical
    self.control.take.return_value = NodePlan(release={"w": Release.STOP})
    with patch("tinyrl.node.TICK", 0):
      async with asyncio.timeout(1):
        while "b" in self.worker.loaded:
          await self.node.step_once()
          await asyncio.sleep(0)
        self.assertEqual(self.worker.loaded, {"a": Residency(revision="a/1")})
        self.model.close.assert_not_awaited()
        while self.node.workers:
          await self.node.step_once()
          await asyncio.sleep(0)
    physical = [
      (w, rid, image) for call in self.control.take.await_args_list for w, rid, image in call.args[2].detaching
    ]
    self.assertEqual(
      physical, [("w", "b", Residency(False, "b/1", "snapshot-b")), ("w", "a", Residency(False, "a/1", "snapshot-a"))]
    )
    self.assertEqual(
      [call.args[1] for call in self.model.call.await_args_list if call.args[0] == "save_run"], list("aba")
    )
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
    self.node.apply(NodePlan(release={"w": DetachRun("a")}))
    await self.worker.tasks[None]
    self.assertFalse(await self.node.step_once())
    self.assertEqual((ledger.record("a").status, ledger.record("a").snapshot), ("saved", "snapshot-a"))
    self.assertIn("a", self.worker.loaded)
    self.assertTrue(await self.node.step_once())
    await self.worker.tasks[None]
    self.assertEqual(reports[0], reports[1])
    self.assertEqual(
      [call.args[:2] for call in self.model.call.await_args_list], [("save_run", "a"), ("drop_run", "a")]
    )
    self.assertNotIn("a", self.worker.loaded)

  async def test_transient_drop_failure_reuses_the_committed_snapshot_and_keeps_its_sibling(self):
    self.model.call.side_effect = ["image", OSError("model drop unavailable"), None]
    self.control.take.return_value = NodePlan(release={"w": DetachRun("a")})
    with patch("tinyrl.node.TICK", 0):
      async with asyncio.timeout(1):
        while "a" in self.worker.loaded:
          await self.node.step_once()
          await asyncio.sleep(0)
    reports = [c.args[2].detaching for c in self.control.take.await_args_list if c.args[2].detaching]
    self.assertEqual(reports, [(("w", "a", Residency(False, "a/1", "image")),)] * 2)
    self.assertEqual(self.worker.loaded, {"b": Residency(revision="b/1")})
    self.assertEqual([c.args[0] for c in self.model.call.await_args_list], ["save_run", "drop_run", "drop_run"])
    self.model.close.assert_not_awaited()

  async def test_permanent_save_error_never_publishes_a_snapshot_during_forced_drain(self):
    self.model.call.side_effect = OSError("storage unavailable")
    self.control.take.return_value = NodePlan(release={"w": Release.STOP})
    self.node.begin_drain()
    with patch("tinyrl.node.TICK", 0.01), patch("tinyrl.node.DRAIN_S", 0.08):
      await asyncio.wait_for(self.node.serve(), 2)
    self.assertGreater(self.model.call.await_count, 2)
    self.assertFalse(any(call.args[2].detaching for call in self.control.take.await_args_list))
    self.model.close.assert_awaited_once()
