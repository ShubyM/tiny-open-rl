import sqlite3
from contextlib import closing
from pathlib import Path

from test.helpers import BusTest
from tinyrl.control.ledger import Ledger
from tinyrl.control.upgrade import SCHEMA_VERSION
from tinyrl.types import NodeStatus, Op, Reply, Role, Run

OK = Reply(True, "application/json", b"{}")
LEGACY_DB = Path(__file__).with_name("fixtures") / "bus_7afae95.sql"


class TestPopulatedUpgrade(BusTest):
  def test_future_schema_is_rejected_without_writes(self):
    future = f"{self._db_dir.name}/future.db"
    with closing(sqlite3.connect(future)) as conn:
      conn.executescript("CREATE TABLE future(payload); PRAGMA user_version=19")
      before = conn.execute("SELECT sql FROM sqlite_master").fetchall()
      with self.assertRaisesRegex(ValueError, "unsupported ledger database version 19"):
        Ledger(future)
      self.assertEqual(conn.execute("SELECT sql FROM sqlite_master").fetchall(), before)
      self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")

  def test_populated_legacy_kv_is_rejected_before_any_write(self):
    old = f"{self._db_dir.name}/legacy.db"
    with closing(sqlite3.connect(old)) as reader:
      reader.executescript(LEGACY_DB.read_text())
      for version in (0, 1, 3, 10, 12):
        reader.execute(f"PRAGMA user_version={version}")
        before = list(reader.iterdump())
        with self.subTest(version=version), self.assertRaises(ValueError):
          Ledger(old)
        self.assertEqual(list(reader.iterdump()), before)
        self.assertEqual(reader.execute("PRAGMA user_version").fetchone()[0], version)
        self.assertEqual(reader.execute("PRAGMA journal_mode").fetchone()[0], "delete")

  def test_empty_legacy_table_allows_fresh_start_as_in_pr139(self):
    old = f"{self._db_dir.name}/empty.db"
    with closing(sqlite3.connect(old)) as conn:
      conn.execute("CREATE TABLE kv(ns TEXT,k TEXT,v BLOB,PRIMARY KEY(ns,k))")
    db = Ledger(old)
    try:
      self.assertEqual(db.one("PRAGMA user_version")[0], SCHEMA_VERSION)
      self.assertIsNone(db.model("foo"))
    finally:
      db.db.conn.close()

  async def test_new_owner_fails_old_pending_command_and_keeps_the_queued_tail(self):
    self.bus.create_run(Run("t", "base", 8, role=Role.TRAINER))
    first = self.bus.submit_command("t", Op.OPTIM_STEP, b"\xff")
    second = self.bus.submit_command("t", Op.OPTIM_STEP, b"\xff")
    [a1] = (await self.bus.take("n1", "b1", NodeStatus(1))).grants
    [w1] = a1.work
    self.assertEqual(w1.cmd.request_id, first)

    self.bus.nodes["n1"].until = 0.0
    [a2] = (await self.bus.take("n2", "b2", NodeStatus(1))).grants
    self.assertFalse((await self.bus.wait_for_reply(first, 0)).ok)
    self.assertEqual(self.bus.get_run("t")["failed"], 1)
    [w2] = a2.work
    self.assertEqual((w2.cmd.request_id, w2.cmd.body), (second, b"\xff"))
    self.bus.finish("n2", "b2", a2.worker, w2.cmd.request_id, OK, revision=w2.cmd.request_id)
    self.assertEqual(await self.bus.wait_for_reply(second, 0), OK)

  async def test_sampler_recovers_abandoned_claim_alongside_fresh_entries(self):
    self.bus.create_run(Run("s", "base", 8, role=Role.SAMPLER))
    first = self.bus.submit_command("s", Op.SAMPLE, b"{}")
    [a1] = (await self.bus.take("n1", "b1", NodeStatus(1))).grants
    [w1] = a1.work
    self.assertEqual(w1.cmd.request_id, first)

    second = self.bus.submit_command("s", Op.SAMPLE, b"{}")
    self.bus.nodes["n1"].until = 0.0
    [a2] = (await self.bus.take("n2", "b2", NodeStatus(1))).grants
    claimed = a2.work
    self.assertEqual([w.cmd.request_id for w in claimed], [first, second])
    for w in claimed:
      self.bus.finish("n2", "b2", a2.worker, w.cmd.request_id, OK, attempt=w.attempt)
    self.assertEqual(await self.bus.wait_for_reply(first, 0), OK)
    self.assertEqual(await self.bus.wait_for_reply(second, 0), OK)
    self.assertEqual(self.bus.queued_and_in_flight("s"), {"live": True, "queued": 0, "in_flight": []})

  async def test_persisted_metadata_and_trainer_replies_survive_db_reopen(self):
    self.bus.heartbeat_session("sess-1", {"sdk": "0.39"})
    self.bus.create_run(Run("t", "base", 8, session="sess-1", role=Role.TRAINER))
    self.seed_checkpoint("tinker://t/weights/v1", 42, version="ver-1")
    req = self.bus.submit_command("t", Op.OPTIM_STEP, b"{}", seq_id=7)
    [a1] = (await self.bus.take("n1", "b1", NodeStatus(1))).grants
    [w] = a1.work
    self.bus.finish("n1", "b1", a1.worker, w.cmd.request_id, OK, revision=w.cmd.request_id)
    await self.bus.aclose()

    self.bus = Ledger(self.db_path)
    self.assertEqual(self.bus.get_session("sess-1")["metadata"], {"sdk": "0.39"})
    self.assertEqual(self.bus.checkpoint_version("tinker://t/weights/v1"), "ver-1")
    self.assertEqual(await self.bus.wait_for_reply(req, 0), OK)
    self.assertEqual(self.bus.seen_request("t", 7), req)
