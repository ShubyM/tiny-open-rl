import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tinyrl.control.controller import Controller
from tinyrl.node import NodeDaemon, Worker
from tinyrl.types import DetachRun, NodePlan, Release, Residency, Run, WorkerSpec


def offers(status):
  return tuple((wid, w.offering, w.loaded[w.offering]) for wid, w in status.workers.items() if w.offering)


def acknowledge(action):
  def take(node, boot, status, wait_ms):
    worker = status.workers.get("w")
    release = (
      DetachRun(worker.offering, discard=worker.loaded[worker.offering]) if worker and worker.offering else action
    )
    return NodePlan(release={"w": release})

  return take


class TestDetachRetry(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.control = SimpleNamespace(take=AsyncMock(return_value=NodePlan()))
    self.node = NodeDaemon(self.control, node="n", gpu_mib=0, store=Mock())
    self.node.swept = float("inf")
    self.addAsyncCleanup(self.node.close)
    self.model = SimpleNamespace(call=AsyncMock(), close=AsyncMock())
    self.worker = self.node.workers["w"] = Worker("w", WorkerSpec(lora=True), self.model)
    self.worker.loaded = {r: Residency(revision=f"{r}/1") for r in ("a", "b")}

  async def test_closed_pipe_marks_worker_broken_without_retrying_detach(self):
    self.model.conn = SimpleNamespace(closed=False)
    self.model.proc = SimpleNamespace(poll=lambda: None)

    def disconnect(*args):
      self.model.conn.closed = True
      raise EOFError("pipe closed")

    self.model.call.side_effect = disconnect
    await self.node.transition(self.worker, DetachRun("a"))
    self.assertTrue(self.worker.broken)
    self.assertEqual(self.model.call.await_count, 1)

  async def test_stop_saves_other_runs_and_retries_only_the_failed_snapshot(self):
    saves = iter([OSError("storage unavailable"), "snapshot-b", "snapshot-a"])

    def physical(method, run, *args):
      if method == "save_run":
        result = next(saves)
        if isinstance(result, Exception):
          raise result
        return result

    self.model.call.side_effect = physical
    self.control.take.side_effect = acknowledge(Release.STOP)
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
    physical = [(w, rid, image) for call in self.control.take.await_args_list for w, rid, image in offers(call.args[2])]
    self.assertEqual(
      physical, [("w", "b", Residency(False, "b/1", "snapshot-b")), ("w", "a", Residency(False, "a/1", "snapshot-a"))]
    )
    self.assertEqual(
      [call.args[1] for call in self.model.call.await_args_list if call.args[0] == "save_run"], list("aba")
    )
    self.model.close.assert_awaited_once()

  async def test_lost_acknowledgement_replays_the_same_snapshot_before_dropping_its_source(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    del self.worker.loaded["b"]
    controller.create_run(Run("a", "base", 4))
    owner = "w", self.node.id, self.node.boot_id
    with controller.db:
      controller.db.sql(
        "UPDATE training_runs SET status='live',owner_wid=?,owner_node=?,owner_boot=?,revision='a/1' WHERE id='a'",
        owner,
      )
    self.model.call.return_value = "snapshot-a"
    reports = []

    async def take(node, boot, state, wait_ms):
      plan = await controller.take(node, boot, state, wait_ms)
      reports.append(offers(state))
      if len(reports) == 1:
        raise ConnectionResetError("reply lost after commit")
      return plan

    self.control.take = take
    self.node.apply(NodePlan(release={"w": DetachRun("a")}))
    await self.worker.maintenance
    self.assertFalse(await self.node.step_once())
    self.assertEqual((controller.record("a").status, controller.record("a").snapshot), ("saved", "snapshot-a"))
    self.assertIn("a", self.worker.loaded)
    self.assertTrue(await self.node.step_once())
    await self.worker.maintenance
    self.assertEqual(reports[0], reports[1])
    self.assertEqual(
      [call.args[:2] for call in self.model.call.await_args_list], [("save_run", "a"), ("drop_run", "a")]
    )
    self.assertNotIn("a", self.worker.loaded)

  async def test_transient_drop_failure_reuses_the_committed_snapshot_and_keeps_its_sibling(self):
    self.model.call.side_effect = ["image", OSError("model drop unavailable"), None]
    self.control.take.side_effect = acknowledge(DetachRun("a"))
    with patch("tinyrl.node.TICK", 0):
      async with asyncio.timeout(1):
        while "a" in self.worker.loaded:
          await self.node.step_once()
          await asyncio.sleep(0)
    reports = [offers(c.args[2]) for c in self.control.take.await_args_list if offers(c.args[2])]
    self.assertEqual(reports, [(("w", "a", Residency(False, "a/1", "image")),)] * 2)
    self.assertEqual(self.worker.loaded, {"b": Residency(revision="b/1")})
    self.assertEqual([c.args[0] for c in self.model.call.await_args_list], ["save_run", "drop_run", "drop_run"])
    self.model.close.assert_not_awaited()

  async def test_an_old_drop_authorization_cannot_release_a_newer_offered_image(self):
    self.model.call.return_value = "latest"
    self.node.apply(NodePlan(release={"w": DetachRun("a")}))
    await self.worker.maintenance
    old = Residency(False, "a/0", "older")
    self.node.apply(NodePlan(release={"w": DetachRun("a", discard=old)}))
    await self.worker.maintenance
    self.assertEqual(self.worker.loaded["a"], Residency(False, "a/1", "latest"))
    self.assertEqual(self.worker.offering, "a")
    self.model.call.assert_awaited_once()

  async def test_read_only_work_during_handoff_keeps_the_saved_revision(self):
    import tempfile

    from test.execution import TestNode
    from test.test_api import proto_body
    from tinyrl import wire
    from tinyrl.storage.store import Store
    from tinyrl.types import Op

    folder = self.enterContext(tempfile.TemporaryDirectory())
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    node = TestNode(controller, store=Store(folder), node="physical", gpus=1)
    self.addAsyncCleanup(node.aclose)
    run = Run("run", "tiny", 4)
    revision = controller.submit_command(run, Op.CREATE_MODEL, {})
    worker = await node.drain(run.id)
    self.assertEqual(worker.loaded[run.id].revision, revision)

    read = wire.parse(proto_body(run.id))
    read.forward_only = True
    req = controller.submit_command(run.id, Op.FORWARD_BACKWARD, read.SerializeToString())
    controller.claim(controller.queue.head(run.id), (worker.id, node.id, node.boot_id), (0,))
    node.apply(NodePlan(release={worker.id: DetachRun(run.id)}))
    await worker.maintenance
    image = worker.loaded[run.id].snapshot
    await node.drain(run.id)
    self.assertTrue((await controller.wait_for_reply(req, 0)).ok)
    self.assertEqual(worker.loaded[run.id], Residency(False, revision, image))

    node.apply(NodePlan(release={worker.id: DetachRun(run.id)}))
    await worker.maintenance
    await node.tick()
    await worker.maintenance
    self.assertNotIn(run.id, worker.loaded)
    self.assertEqual((controller.record(run.id).status, controller.record(run.id).snapshot), ("saved", image))

  async def test_permanent_save_error_never_publishes_a_snapshot_during_forced_drain(self):
    self.model.call.side_effect = OSError("storage unavailable")
    self.control.take.side_effect = acknowledge(Release.STOP)
    self.node.begin_drain()
    with patch("tinyrl.node.TICK", 0.01), patch("tinyrl.node.DRAIN_S", 0.08):
      await asyncio.wait_for(self.node.serve(), 2)
    self.assertGreater(self.model.call.await_count, 2)
    self.assertFalse(any(offers(call.args[2]) for call in self.control.take.await_args_list))
    self.model.close.assert_awaited_once()
