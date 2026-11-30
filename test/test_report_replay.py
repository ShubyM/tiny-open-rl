"""A saved report is an immutable event, even when a run returns to the same worker."""

import sqlite3
import tempfile
import unittest

from tinyrl.control import pager
from tinyrl.control.controller import Controller
from tinyrl.types import (
  Completion,
  Effect,
  NodeSnapshot,
  Op,
  Parked,
  Reply,
  Role,
  Run,
  RunStatus,
  SavedSnap,
  WorkerGoal,
  WorkerView,
)


class TestSavedReportReplay(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.path = f"{folder.name}/state.db"
    self.run = Run("r", "tiny", 4)
    self.ctrl = self.open()
    self.ctrl.create_run(self.run)
    self.report = WorkerView("w", self.run.spec, (0,), loaded={"r": False}, dirty=("r",))
    self.ctrl.sync(self.snapshot())

  async def asyncTearDown(self):
    await self.ctrl.aclose()

  def open(self):
    def schedule(ctrl, now):
      return {"n": {"w": WorkerGoal(self.run.spec, (0,), ("r",))}}, {}, []

    return Controller(self.path, scheduler=schedule)

  async def reopen(self):
    await self.ctrl.aclose()
    self.ctrl = self.open()

  def snapshot(self, **kwargs):
    return NodeSnapshot("n", "b", gpus=1, workers=(self.report,), **kwargs)

  def mutate(self, op=Op.OPTIM_STEP):
    req = self.ctrl.submit_command("r", op, b"{}")
    self.assertTrue(
      self.ctrl.claim_train(self.ctrl.nodes["n"], "w", (0,), self.ctrl.db.get_run("r"), self.ctrl.db.get_command(req))
    )
    done = Completion(req, "w", reply=Reply(True, "application/json", b"{}"), effect=Effect(loaded=True, mutated=True))
    self.ctrl.sync(self.snapshot(done=(done,)))
    state = self.ctrl.db.get_run("r")
    self.assertEqual((state.status, state.owner, state.snapshot), (RunStatus.LIVE, ("w", "n", "b"), None))

  async def test_old_save_cannot_overwrite_newer_mutation_after_same_worker_reassignment_and_restart(self):
    self.mutate(Op.CREATE_MODEL)
    old = self.snapshot(saved=(SavedSnap("w", "r", "old-version"),))
    self.ctrl.sync(old)
    self.mutate()
    before = self.ctrl.db.get_run("r")
    self.ctrl.sync(old)
    self.assertEqual(self.ctrl.db.get_run("r"), before)
    await self.reopen()
    self.ctrl.sync(old)
    self.assertEqual(self.ctrl.db.get_run("r"), before)

  async def test_rejected_save_cannot_become_valid_after_a_later_claim(self):
    old = self.snapshot(saved=(SavedSnap("w", "r", "rejected-version"),))
    self.ctrl.sync(old)  # This worker does not own the run yet.
    self.mutate(Op.CREATE_MODEL)
    before = self.ctrl.db.get_run("r")
    self.ctrl.sync(old)
    self.assertEqual(self.ctrl.db.get_run("r"), before)

  async def test_receipt_rolls_back_with_failed_snapshot_commit(self):
    self.mutate(Op.CREATE_MODEL)
    saved = self.snapshot(saved=(SavedSnap("w", "r", "retry-version"),))
    self.ctrl.db.execute(
      "CREATE TEMP TRIGGER fail_save BEFORE UPDATE ON training_runs BEGIN SELECT RAISE(ABORT, 'save failed'); END"
    )
    try:
      with self.assertRaisesRegex(sqlite3.IntegrityError, "save failed"):
        self.ctrl.sync(saved)
    finally:
      self.ctrl.db.execute("DROP TRIGGER fail_save")
    self.ctrl.sync(saved)
    self.assertEqual(self.ctrl.db.get_run("r").snapshot, "retry-version")

  async def test_fencing_and_owner_cleanup_commit_together_before_sample_reclaim(self):
    self.mutate(Op.CREATE_MODEL)
    self.ctrl.sync(self.snapshot(saved=(SavedSnap("w", "r", "earlier-save"),)))
    self.mutate()
    before = self.ctrl.db.get_run("r")
    self.ctrl.create_run(Run("s", "tiny", 4, role=Role.SAMPLER))
    req = self.ctrl.submit_command("s", Op.SAMPLE, b"{}")
    with self.ctrl.db:
      self.ctrl.db.claim_command(req, "s", ("sampler", "n", "b"), 0, (0,), None, None, sample=True)
    self.ctrl.db.execute(
      "CREATE TEMP TRIGGER fail_fence AFTER DELETE ON saved_reports BEGIN SELECT RAISE(ABORT, 'fence failed'); END"
    )
    try:
      with self.assertRaisesRegex(sqlite3.IntegrityError, "fence failed"):
        self.ctrl.expire_node("n", "b")
    finally:
      self.ctrl.db.execute("DROP TRIGGER fail_fence")
    self.assertEqual(self.ctrl.db.get_run("r"), before)
    self.assertFalse(self.ctrl.db.is_fenced("b"))
    self.assertEqual(self.ctrl.db.one("SELECT COUNT(*) FROM saved_reports"), (1,))
    self.assertEqual(self.ctrl.db.get_command(req, sample=True).owner, ("sampler", "n", "b"))

    self.ctrl.expire_node("n", "b")
    self.assertTrue(self.ctrl.db.is_fenced("b"))
    self.assertEqual(self.ctrl.db.live_boots(), set())
    state = self.ctrl.db.get_run("r")
    self.assertEqual((state.status, state.owner), (RunStatus.LOST, None))
    self.assertIsNone(self.ctrl.db.get_command(req, sample=True).owner)

  async def test_old_park_report_does_not_reset_a_new_quantum(self):
    self.ctrl.scheduler.on_park = pager.on_park
    older, newer = Parked("w", 1, 0.25), Parked("peer", 2, 0.5)
    self.ctrl.sync(self.snapshot(parked=(newer, older)))
    timing = pager.timing("n", "w")
    self.assertEqual(timing.park_s, older.duration_s)
    timing.hold_until, timing.idle_until = 10, 11
    self.assertIn(older.ack_id, self.ctrl.sync(self.snapshot(parked=(older,))).ack)
    self.assertEqual((timing.hold_until, timing.idle_until), (10, 11))
    self.ctrl.sync(self.snapshot(parked=(Parked("w", 3, older.duration_s),)))
    self.assertEqual((timing.hold_until, timing.idle_until), (0, 0))

  async def test_receipt_only_boot_gets_restart_grace_then_normal_fencing_cleanup(self):
    self.mutate(Op.CREATE_MODEL)
    saved = self.snapshot(saved=(SavedSnap("w", "r", "saved-version"),))
    self.ctrl.sync(saved)
    self.assertIsNone(self.ctrl.db.get_run("r").owner)
    await self.reopen()
    self.assertIn("n", self.ctrl.nodes)
    self.ctrl.nodes["n"].until = 0
    self.ctrl.maintain()
    self.assertEqual(self.ctrl.db.live_boots(), set())
    self.assertTrue(self.ctrl.sync(saved).reset)
    self.assertEqual(self.ctrl.db.get_run("r").snapshot, "saved-version")

  async def test_v3_upgrade_keeps_existing_run_and_pending_command(self):
    self.mutate(Op.CREATE_MODEL)
    req = self.ctrl.submit_command("r", Op.OPTIM_STEP, b'{"adam_params":{"learning_rate":0.1}}')
    before = self.ctrl.db.get_run("r"), self.ctrl.db.get_command(req, hydrate=True)
    with self.ctrl.db:
      self.ctrl.db.execute("DROP TABLE saved_reports")
      self.ctrl.db.execute("PRAGMA user_version=3")
    await self.reopen()
    self.assertEqual((self.ctrl.db.get_run("r"), self.ctrl.db.get_command(req, hydrate=True)), before)
    self.ctrl.sync(self.snapshot(saved=(SavedSnap("w", "r", "after-upgrade"),)))
    self.assertEqual(self.ctrl.db.get_run("r").snapshot, "after-upgrade")


if __name__ == "__main__":
  unittest.main()
