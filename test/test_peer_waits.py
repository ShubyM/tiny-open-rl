import asyncio

from test.helpers import ControllerTest
from tinyrl.control.controller import Controller
from tinyrl.types import NodeStatus, Op, Reply, Run


class TestPeerWaits(ControllerTest):
  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.start_maintenance()
    self.writer = Controller(self.db_path)
    self.addAsyncCleanup(self.writer.aclose)
    self.ok = Reply(True, "application/json", b"{}")

  async def wait(self, key):
    future = asyncio.create_task(self.controller.wait_for_reply(key, 3))
    await asyncio.sleep(0)
    return future

  async def test_renewed_expired_row_and_gc_rowid_reuse_both_wake(self):
    key = "old/result"
    for remove in (False, True):
      with self.writer.db:
        self.writer.put_reply(key, self.ok)
        self.writer.db.sql("UPDATE replies SET expires=0 WHERE id=?", (key,))
      waiter = await self.wait(key)
      self.assertFalse(waiter.done())
      with self.writer.db:
        if remove:
          self.writer.db.sql("DELETE FROM replies")
        self.writer.put_reply(key, self.ok)
      self.assertEqual(await asyncio.wait_for(waiter, 0.5), self.ok)

  async def test_waiting_keys_survive_a_burst_and_now_receipts_are_read_without_a_poll(self):
    waiting = [await self.wait(str(i)) for i in (0, 1, 599)]
    with self.writer.db:
      for i in range(600):
        self.writer.put_reply(str(i), self.ok)
    self.assertEqual(await asyncio.wait_for(asyncio.gather(*waiting), 0.5), [self.ok] * 3)
    await self.controller.aclose()
    self.controller = Controller(self.db_path)
    self.assertEqual(await self.controller.wait_for_reply("599", 3), self.ok)

  async def test_remote_work_wakes_parked_nodes_and_ignores_unrelated_writes(self):
    status = NodeStatus(1)
    for node in ("east", "west"):
      await self.controller.take(node, "boot", status)
    parked = [asyncio.create_task(self.controller.take(n, "boot", status, wait_ms=2000)) for n in ("east", "west")]
    try:
      await asyncio.sleep(0.05)
      self.writer.db.heartbeat_session("unrelated")
      await asyncio.sleep(0.05)
      self.assertFalse(any(p.done() for p in parked))
      self.writer.submit_command(Run("model", "base", 4), Op.CREATE_MODEL, {})
      plans = await asyncio.wait_for(asyncio.gather(*parked), 0.5)
      self.assertEqual(sum(len(p.grants) for p in plans), 1)
    finally:
      for task in parked:
        task.cancel()
      await asyncio.gather(*parked, return_exceptions=True)

  async def test_remote_submit_between_dispatch_and_wait_rechecks_the_node(self):
    from unittest.mock import patch

    await self.controller.take("host", "boot", NodeStatus(1))
    observe = self.controller.observe

    def submit_after_read(*args):
      plan = observe(*args)
      self.assertFalse(plan.grants)
      self.writer.submit_command(Run("model", "base", 4), Op.CREATE_MODEL, {})
      return plan

    with patch.object(self.controller, "observe", side_effect=submit_after_read):
      plan = await asyncio.wait_for(self.controller.take("host", "boot", NodeStatus(1), wait_ms=2500), 0.5)
    self.assertEqual(len(plan.grants), 1)
