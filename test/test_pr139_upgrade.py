import asyncio
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import msgspec

from tinyrl.control import upgrade
from tinyrl.control.controller import Controller
from tinyrl.control.db import COUNTERS, DB
from tinyrl.types import FencedError, Op, Reply, Run

FIXTURE = Path(__file__).with_name("fixtures") / "pr139_5d9637d.sql"
NOW = 2_700_000_000.0


class TestPR139Migration(unittest.TestCase):
  def setUp(self):
    self.path = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "tinyrl.db")
    with closing(sqlite3.connect(self.path)) as conn:
      conn.executescript(FIXTURE.read_text())

  @patch("time.time", return_value=NOW)
  @patch("time.time_ns", return_value=int(NOW * 1e9))
  def test_two_first_opens_preserve_the_complete_populated_database(self, _ns, _time):
    first_read = threading.Barrier(2)
    schema_version = upgrade.schema_version

    def simultaneous_version(conn):
      version = schema_version(conn)
      if not conn.in_transaction:
        first_read.wait(5)
      return version

    def open_database():
      DB(self.path).close()

    with patch.object(upgrade, "schema_version", simultaneous_version), ThreadPoolExecutor(2) as pool:
      first, second = pool.submit(open_database), pool.submit(open_database)
      first.result()
      second.result()

    controller = Controller(self.path)
    self.addCleanup(lambda: asyncio.run(controller.aclose()))
    row = controller.record("r")
    owner = ("p9", "node", "boot")
    self.assertEqual(
      row.model,
      Run("r", "tiny", 4, session="sess", lora={"rank": 4, "lora_alpha": 19}, exclusive=True, gpus=2, account="alice"),
    )
    self.assertEqual((row.created, row.status, row.snapshot), (NOW - 2, "saved", "saved@peer"))
    self.assertIsNone(row.owner)
    self.assertEqual(controller.get_run("r")["owner"], list(owner))
    self.assertEqual({k: row[k] for k in COUNTERS}, dict(steps=3, failed=1, cmds=6, tokens=9, busy_ms=25, wait_ms=4))
    self.assertEqual(
      (controller.record("deleted").status, controller.record("deleted").deleted_at), ("deleted", NOW - 1)
    )
    session = controller.get_session("sess")
    self.assertEqual(
      (session["metadata"], session["user_metadata"], session["project_id"], session["display_name"]),
      ({"tag": "blue"}, {"epoch": 2}, "project", "example"),
    )
    self.assertEqual(
      (controller.get_session("finished")["active"], controller.get_session("finished")["finish_reason"]),
      (False, "success"),
    )
    ck = controller.db.get_checkpoint("tinker://r/weights/alpha/beta")
    self.assertEqual((ck.version, ck.size, ck.time, ck.expires_at, ck.owned), ("ver-f@peer", 1043, NOW - 1, 3e9, True))
    self.assertEqual(ck.meta, dict(base="tiny", rank=4, public=True, project_id="project", flags={"train_attn": True}))
    claimed, queued, done = (f"r/2700000000000-{i}" for i in (1, 2, 3))
    self.assertEqual([controller.seen_request("r", i) for i in (6, 7, 8)], [claimed, queued, done])
    self.assertEqual(asyncio.run(controller.wait_for_reply(done, 0)), Reply(True, "opaque/binary", b"\x00\x81\x05"))
    self.assertEqual(list(head for head in controller.queue.ready_heads() if head.run == "r"), [])
    held = controller.queue.get(claimed)
    self.assertEqual(
      (held.owner, held.block, held.claimed_at, held.snapshot, held.version),
      (owner, (3, 5), NOW, "saved@peer", "new-version"),
    )
    self.assertEqual(controller.queue.work(controller.queue.get(claimed)).body, b"{}")
    cmd = controller.queue.work(controller.queue.get(queued), row.model)
    self.assertEqual((cmd.request_id, cmd.op, cmd.cost, cmd.body), (queued, Op.FORWARD_BACKWARD, 7, b"\x00\x04"))
    self.assertEqual(cmd.custom_loss["session_id"], "sess")
    self.assertEqual(cmd.stability, {"sampler/0:0": ("stability-ref@peer", 3, 15)})
    self.assertEqual(controller.db.read_stability({"sampler/0:1"}, NOW), {"sampler/0:1": ("stability-ref@peer", 18, 8)})
    scheduling = controller.state().describe(controller.nodes)
    self.assertEqual(
      (controller.service, scheduling["lag"], scheduling["seen"], scheduling["weights"]),
      ({"alice": 223.0}, {"alice": -12.0}, {"alice": 50.0}, {"alice": 2.5}),
    )
    self.assertEqual(dict(controller.db.sql("SELECT id,boot FROM live_nodes")), {"node": "boot"})
    with self.assertRaises(FencedError):
      controller.fence("any-node", "evicted-boot")
    self.assertEqual(controller.submit_command("r", Op.OPTIM_STEP, b"{}"), "r/2700000000000-4")
    controller.expire_node("node", "boot")
    self.assertFalse(asyncio.run(controller.wait_for_reply(claimed, 0)).ok)
    self.assertEqual(next(head for head in controller.queue.ready_heads() if head.run == "r").id, queued)

  def test_failed_conversion_rolls_back_renames_copies_and_version(self):
    with closing(sqlite3.connect(self.path)) as conn:
      conn.execute("UPDATE replies SET data=x'C1'")
      conn.commit()
      before = list(conn.iterdump())
      with self.assertRaises(msgspec.DecodeError):
        DB(self.path)
      self.assertEqual(list(conn.iterdump()), before)
      self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 3)

  def test_older_accepted_normalized_versions_preserve_populated_pr139_rows(self):
    for version in (1, 2):
      with self.subTest(version=version):
        path = self.path + str(version)
        with closing(sqlite3.connect(path)) as conn:
          conn.executescript(FIXTURE.read_text())
          conn.execute(f"PRAGMA user_version={version}")
        db = DB(path)
        try:
          self.assertEqual(db.one("SELECT snapshot FROM training_runs WHERE id='r'")[0], "saved@peer")
          self.assertEqual(db.one("SELECT count(*) FROM commands")[0], 2)
        finally:
          db.close()
