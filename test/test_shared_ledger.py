import asyncio
import sqlite3
import tempfile
import time
import unittest

from tinyrl.control.controller import Controller
from tinyrl.control.db import DB
from tinyrl.types import Charge, Op, Reply, Role, Run, RunState


class TestSharedLedger(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.path = f"{folder.name}/state.db"
    self.db = DB(self.path)
    self.addCleanup(lambda: self.db.close())
    with self.db:
      for role, rid in ((Role.TRAINER, "train"), (Role.SAMPLER, "sample")):
        self.db.save_run(RunState(Run(rid, "base", 4, role=role), time.time()))

  def submit(self, rid, seq, version=None, body=b"abc"):
    sample = rid == "sample"
    now = time.time()
    with self.db:
      return self.db.insert_command(
        rid,
        Op.SAMPLE if sample else Op.OPTIM_STEP,
        body,
        1,
        None,
        seq,
        now + 60,
        None,
        now,
        sample=sample,
        version=version,
      )

  def claim(self, req):
    item = self.db.get_command(req, sample=True)
    with self.db:
      return self.db.claim_command(
        req, "sample", ("w", "node", "boot"), time.time(), (0,), None, item.version, sample=True
      )

  def test_only_durable_lane_survives_reopen(self):
    t = self.submit("train", 1)
    s = self.submit("sample", 1, "v1")
    self.assertEqual(self.db.get_command(s, sample=True, hydrate=True).cmd.body, b"abc")
    self.assertEqual(self.db.one("SELECT count(*) FROM main.commands"), (1,))
    self.assertEqual(self.db.one("SELECT count(*) FROM main.training_runs"), (1,))
    self.assertEqual([row[1] for row in self.db.execute("PRAGMA database_list")], ["main"])
    self.assertEqual(self.db.sample_queue_bytes, 3)
    self.assertEqual(self.db.seen_request("sample", 1, time.time(), sample=True), s)
    self.db.close()
    self.db = DB(self.path)
    self.assertEqual(self.db.get_command(t, hydrate=True).cmd.body, b"abc")
    self.assertIsNone(self.db.get_run("sample", sample=True))
    self.assertIsNone(self.db.get_command(s, sample=True))
    self.assertEqual(self.db.sample_queue_bytes, 0)

  def test_staging_order_retry_and_version_pinning(self):
    old = self.submit("sample", 1, "old")
    ready = self.submit("sample", 2, "ready")
    self.assertEqual([req for q in self.db.scheduling_requests()[0].values() for req in q], [old, ready])
    self.assertTrue(self.claim(ready))
    self.assertTrue(self.claim(old))
    self.assertEqual([r.cmd.request_id for r in self.db.claimed_commands(sample=True)], [ready, old])
    stale = self.db.get_command(ready, sample=True)
    with self.db:
      self.assertTrue(self.db.reclaim_sample(stale))
    self.assertTrue(self.claim(ready))
    current = self.db.get_command(ready, sample=True)
    self.assertEqual((current.attempt, current.version), (1, "ready"))
    self.assertFalse(self.db.reclaim_sample(stale))
    self.assertEqual(self.db.get_command(ready, sample=True), current)

  def test_pending_training_head_does_not_skip_an_active_request(self):
    first, second = self.submit("train", 1), self.submit("train", 2)
    sample = self.submit("sample", 1)
    with self.db:
      self.db.claim_command(first, "train", ("w", "node", "boot"), time.time(), (0,), None, None)
    self.assertEqual([req for q in self.db.scheduling_requests()[0].values() for req in q], [sample])
    with self.db:
      self.db.remove_command(first, "train", deleting=False)
    self.assertEqual([req for q in self.db.scheduling_requests()[0].values() for req in q], [second, sample])

  def test_failed_completion_publishes_nothing_and_remains_retryable_for_both_roles(self):
    for role in Role:
      with self.subTest(role=role):
        ctrl = Controller(":memory:")
        try:
          sample = role == Role.SAMPLER
          ctrl.create_run(Run("run", "base", 4, role=role, account="account"))
          op = Op.SAMPLE if sample else Op.OPTIM_STEP
          req = ctrl.submit_command("run", op, b"abc", cost=7, schedule=False)
          ctrl.submit_command("run", op, b"other", schedule=False)
          owner = ("worker", "node", "boot")
          with ctrl.db:
            ctrl.db.claim_command(req, "run", owner, time.time(), (0,), None, None, sample=sample)
          before = ctrl.db.get_run("run", sample=sample)
          fair = dict(ctrl.fair_ms)
          ctrl.waiters[req] = waiter = asyncio.Event()
          reply = Reply(True, "application/octet-stream", b"ok", {"seq": ("version", 0, 8)} if sample else None)
          charge, attempt = Charge(busy_ms=3, gpu_ms=5), 0 if sample else None
          target = "INSERT ON stability" if sample else "UPDATE ON training_runs"
          ctrl.db.execute(f"CREATE TEMP TRIGGER fail_finish BEFORE {target} BEGIN SELECT RAISE(ABORT, 'fail'); END")
          with self.assertRaises(sqlite3.IntegrityError):
            ctrl.finish(req, owner, reply, charge, attempt, mutated=True)
          ctrl.db.execute("DROP TRIGGER fail_finish")
          self.assertEqual(ctrl.db.get_run("run", sample=sample), before)
          self.assertEqual(ctrl.db.get_command(req, sample=sample).owner, owner)
          self.assertIsNone(ctrl.read_reply(req))
          self.assertEqual(ctrl.db.load_accounts()[0], {})
          self.assertEqual(ctrl.db.active_stability_refs(time.time()), set())
          self.assertEqual(ctrl.fair_ms, fair)
          self.assertEqual(ctrl.samples.completion_cursor, 0)
          self.assertFalse(waiter.is_set())
          if sample:
            self.assertEqual(ctrl.db.sample_queue_bytes, 8)
          self.assertTrue(ctrl.finish(req, owner, reply, charge, attempt, mutated=True))
          self.assertFalse(ctrl.finish(req, owner, reply, charge, attempt, mutated=True))
          self.assertEqual(ctrl.db.load_accounts()[0], {"account": 5})
          self.assertEqual(ctrl.fair_ms["run"], 5)
          self.assertEqual(ctrl.samples.completion_cursor, int(sample))
          self.assertTrue(waiter.is_set())
        finally:
          ctrl.db.close()
