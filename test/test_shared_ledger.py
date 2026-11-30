import sqlite3
import tempfile
import time
import unittest

from tinyrl.control.db import DB
from tinyrl.types import Op, Reply, Role, Run, RunState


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
    self.assertEqual(self.db.sample_heads(("sample",), {"ready"})["sample"].cmd.request_id, ready)
    self.assertTrue(self.claim(ready))
    self.assertTrue(self.claim(old))
    self.assertEqual([r.cmd.request_id for r in self.db.claimed_commands(sample=True)], [ready, old])
    stale = self.db.get_command(ready, sample=True)
    with self.db:
      self.assertTrue(self.db.reclaim_sample(stale))
    self.assertTrue(self.claim(ready))
    current = self.db.get_command(ready, sample=True)
    self.assertEqual((current.attempt, current.version), (1, "ready"))
    self.assertIsNone(self.db.pending_sample(ready, stale.owner, stale.attempt))
    self.assertIsNotNone(self.db.pending_sample(ready, current.owner, current.attempt))

  def test_cross_lane_failure_rolls_back_payload_and_billing(self):
    req = self.submit("sample", 1, body=b"abc")
    self.assertTrue(self.claim(req))
    with self.db:
      self.db.execute(
        "CREATE TEMP TRIGGER fail_sample BEFORE INSERT ON ephemeral.replies BEGIN SELECT RAISE(ABORT, 'fail'); END"
      )
    with self.assertRaises(sqlite3.IntegrityError), self.db:
      self.db.add_service("account", 5)
      self.db.remove_command(req, "sample", deleting=False, sample=True)
      self.db.save_reply(req, Reply(True, "application/octet-stream", b"ok"), time.time() + 60, sample=True)
    self.assertEqual(self.db.sample_queue_bytes, 3)
    self.assertIsNotNone(self.db.get_command(req, sample=True))
    self.assertEqual(self.db.load_accounts()[0], {})
    self.assertIsNone(self.db.read_reply(req, time.time(), 1, sample=True))
