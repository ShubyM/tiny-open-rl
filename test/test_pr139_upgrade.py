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
from tinyrl.control.db import DB
from tinyrl.control.ledger import Ledger
from tinyrl.types import FencedError, Op, Reply, Run

FIXTURE = Path(__file__).with_name("fixtures") / "pr139_5d9637d.sql"
NOW = 2_700_000_000.0


class TestPR139Migration(unittest.TestCase):
  def setUp(self):
    self.path = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "ledger.db")
    with closing(sqlite3.connect(self.path)) as conn:
      conn.executescript(FIXTURE.read_text())

  @patch("time.time", return_value=NOW)
  @patch("time.time_ns", return_value=int(NOW * 1e9))
  def test_two_first_opens_preserve_the_complete_populated_ledger(self, _ns, _time):
    first_read = threading.Barrier(2)
    schema_version = upgrade.schema_version

    def simultaneous_version(conn):
      version = schema_version(conn)
      if not conn.in_transaction:
        first_read.wait(5)
      return version

    def open_database():
      DB(self.path).conn.close()

    with patch.object(upgrade, "schema_version", simultaneous_version), ThreadPoolExecutor(2) as pool:
      first, second = pool.submit(open_database), pool.submit(open_database)
      first.result()
      second.result()

    bus = Ledger(self.path)
    self.addCleanup(lambda: asyncio.run(bus.aclose()))
    row = bus.runs["r"]
    owner = ("p9", "node", "boot")
    self.assertEqual(
      row.run,
      Run("r", "tiny", 4, session="sess", lora={"rank": 4, "lora_alpha": 19}, exclusive=True, gpus=2, account="alice"),
    )
    self.assertEqual((row.created, row.status, row.snapshot), (NOW - 2, "saved", "saved@peer"))
    self.assertIsNone(row.owner)
    self.assertEqual(bus.get_run("r")["owner"], list(owner))
    self.assertEqual(row.counters, dict(steps=3, failed=1, cmds=6, tokens=9, busy_ms=25, wait_ms=4))
    self.assertEqual((bus.runs["deleted"].status, bus.runs["deleted"].deleted_at), ("deleted", NOW - 1))
    session = bus.get_session("sess")
    self.assertEqual(
      (session["metadata"], session["user_metadata"], session["project_id"], session["display_name"]),
      ({"tag": "blue"}, {"epoch": 2}, "project", "example"),
    )
    self.assertEqual(
      (bus.sessions["finished"]["active"], bus.sessions["finished"]["finish_reason"]), (False, "success")
    )
    ck = bus.get_checkpoint("tinker://r/weights/alpha/beta")
    self.assertEqual((ck.version, ck.size, ck.time, ck.expires_at, ck.owned), ("ver-f@peer", 1043, NOW - 1, 3e9, True))
    self.assertEqual(ck.meta, dict(base="tiny", rank=4, public=True, project_id="project", flags={"train_attn": True}))
    claimed, queued, done = (f"r/2700000000000-{i}" for i in (1, 2, 3))
    self.assertEqual([bus.seen_request("r", i) for i in (6, 7, 8)], [claimed, queued, done])
    self.assertEqual(asyncio.run(bus.wait_for_reply(done, 0)), Reply(True, "opaque/binary", b"\x00\x81\x05"))
    self.assertEqual(list(bus.inbox.heads({"r"})), [])
    held = bus.inbox.pending[claimed]
    self.assertEqual(
      (held.owner, held.block, held.claimed_at, held.snapshot, held.version),
      (owner, (3, 5), NOW, "saved@peer", "new-version"),
    )
    self.assertEqual(bus.inbox.work(bus.inbox.pending[claimed]).cmd.body, b"{}")
    cmd = bus.inbox.work(bus.inbox.pending[queued], row.run).cmd
    self.assertEqual((cmd.request_id, cmd.op, cmd.cost, cmd.body), (queued, Op.FORWARD_BACKWARD, 7, b"\x00\x04"))
    self.assertEqual(cmd.custom_loss["session_id"], "sess")
    self.assertEqual(cmd.stability, {"sampler/0:0": ("stability-ref@peer", 3, 15)})
    self.assertEqual(bus.db.read_stability({"sampler/0:1"}, NOW), {"sampler/0:1": ("stability-ref@peer", 18, 8)})
    self.assertEqual(
      (bus.service, bus.plan_state.lag, bus.plan_state.seen, bus.plan_state.weights),
      ({"alice": 223.0}, {"alice": -12.0}, {"alice": 50.0}, {"alice": 2.5}),
    )
    self.assertEqual(bus.meta["live_boots"], {"node": "boot"})
    with self.assertRaises(FencedError):
      bus.fence("any-node", "evicted-boot")
    self.assertEqual(bus.submit_command("r", Op.OPTIM_STEP, b"{}"), "r/2700000000000-4")
    bus.expire_node("node", "boot")
    self.assertFalse(asyncio.run(bus.wait_for_reply(claimed, 0)).ok)
    self.assertEqual(bus.inbox.heads({"r"})["r"].cmd.request_id, queued)

  def test_failed_conversion_rolls_back_renames_copies_and_version(self):
    with closing(sqlite3.connect(self.path)) as conn:
      conn.execute("UPDATE replies SET data=x'C1'")
      conn.commit()
      before = list(conn.iterdump())
      with self.assertRaises(msgspec.DecodeError):
        DB(self.path)
      self.assertEqual(list(conn.iterdump()), before)
      self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 3)

  def test_compact_v10_preserves_a_dirty_revision_and_derives_a_clean_owner_from_its_call(self):
    db = DB(self.path)
    with db.conn:
      for rid, status, revision, snapshot in (("r", "saved", None, "saved@peer"), ("dirty", "live", "dirty/7-1", None)):
        old = {
          "run": {"id": rid, "base": "tiny", "rank": 4},
          "created": NOW - 1,
          "status": status,
          "owner": ["p9", "node", "boot"],
          "revision": revision,
          "snapshot": snapshot,
        }
        db.conn.execute("INSERT OR REPLACE INTO kv VALUES('runs',?,?)", (rid, msgspec.msgpack.encode(old)))
      db.conn.execute("PRAGMA user_version=10")
    db.conn.close()
    ledger = Ledger(self.path)
    self.addCleanup(lambda: asyncio.run(ledger.aclose()))
    self.assertEqual(ledger.runs["dirty"].source.revision, "dirty/7-1")
    self.assertEqual(ledger.get_run("dirty")["owner"], ["p9", "node", "boot"])
    self.assertEqual(ledger.runs["r"].snapshot, "saved@peer")
    self.assertIsNone(ledger.runs["r"].owner)
    self.assertEqual(ledger.get_run("r")["owner"], ["p9", "node", "boot"])

  def test_compact_v1_rows_require_no_conversion(self):
    db = DB(self.path)
    with db.conn:
      db.conn.execute("PRAGMA user_version=1")
    before = db.conn.execute("SELECT * FROM kv ORDER BY ns,k").fetchall()
    db.conn.close()
    reopened = DB(self.path)
    self.addCleanup(reopened.conn.close)
    self.assertEqual(reopened.conn.execute("SELECT * FROM kv ORDER BY ns,k").fetchall(), before)
    self.assertEqual(reopened.conn.execute("PRAGMA user_version").fetchone()[0], upgrade.SCHEMA_VERSION)
