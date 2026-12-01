import sqlite3
from contextlib import closing
from pathlib import Path

from test.helpers import ControllerTest
from tinyrl.control.controller import Controller
from tinyrl.control.upgrade import SCHEMA_VERSION
from tinyrl.types import NodeStatus, Op, Reply, Role, Run

OK = Reply(True, "application/json", b"{}")
LEGACY_DB = Path(__file__).with_name("fixtures") / "bus_7afae95.sql"


class TestPopulatedUpgrade(ControllerTest):
  def test_future_schema_is_rejected_without_writes(self):
    future = f"{self._db_dir.name}/future.db"
    with closing(sqlite3.connect(future)) as conn:
      conn.executescript("CREATE TABLE future(payload); PRAGMA user_version=19")
      before = conn.execute("SELECT sql FROM sqlite_master").fetchall()
      with self.assertRaisesRegex(ValueError, "unsupported database version 19"):
        Controller(future)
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
          Controller(old)
        self.assertEqual(list(reader.iterdump()), before)
        self.assertEqual(reader.execute("PRAGMA user_version").fetchone()[0], version)
        self.assertEqual(reader.execute("PRAGMA journal_mode").fetchone()[0], "delete")

  def test_empty_legacy_table_allows_fresh_start_as_in_pr139(self):
    old = f"{self._db_dir.name}/empty.db"
    with closing(sqlite3.connect(old)) as conn:
      conn.execute("CREATE TABLE kv(ns TEXT,k TEXT,v BLOB,PRIMARY KEY(ns,k))")
    controller = Controller(old)
    try:
      self.assertEqual(controller.db.one("PRAGMA user_version")[0], SCHEMA_VERSION)
      self.assertIsNone(controller.model("foo"))
    finally:
      controller.db.close()

  async def test_new_owner_fails_old_pending_command_and_keeps_the_queued_tail(self):
    self.controller.create_run(Run("t", "base", 8, role=Role.TRAINER))
    first = self.controller.submit_command("t", Op.OPTIM_STEP, b"\xff")
    second = self.controller.submit_command("t", Op.OPTIM_STEP, b"\xff")
    [a1] = (await self.controller.take("n1", "b1", NodeStatus(1))).grants
    [w1] = a1.work
    self.assertEqual(w1.request_id, first)

    self.controller.nodes["n1"].until = 0.0
    [a2] = (await self.controller.take("n2", "b2", NodeStatus(1))).grants
    self.assertFalse((await self.controller.wait_for_reply(first, 0)).ok)
    self.assertEqual(self.controller.get_run("t")["failed"], 1)
    [w2] = a2.work
    self.assertEqual((w2.request_id, w2.body), (second, b"\xff"))
    self.controller.finish("n2", "b2", a2.worker, w2.request_id, OK, revision=w2.request_id)
    self.assertEqual(await self.controller.wait_for_reply(second, 0), OK)

  async def test_sampler_recovers_abandoned_claim_alongside_fresh_entries(self):
    self.controller.create_run(Run("s", "base", 8, role=Role.SAMPLER))
    first = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    [a1] = (await self.controller.take("n1", "b1", NodeStatus(1))).grants
    [w1] = a1.work
    self.assertEqual(w1.request_id, first)

    second = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    self.controller.nodes["n1"].until = 0.0
    [a2] = (await self.controller.take("n2", "b2", NodeStatus(1))).grants
    claimed = a2.work
    self.assertEqual([w.request_id for w in claimed], [first, second])
    for w in claimed:
      self.controller.finish("n2", "b2", a2.worker, w.request_id, OK, attempt=w.attempt)
    self.assertEqual(await self.controller.wait_for_reply(first, 0), OK)
    self.assertEqual(await self.controller.wait_for_reply(second, 0), OK)
    self.assertEqual(self.controller.queued_and_in_flight("s"), {"live": True, "queued": 0, "in_flight": []})

  async def test_persisted_metadata_and_trainer_replies_survive_db_reopen(self):
    self.controller.db.heartbeat_session("sess-1", {"sdk": "0.39"})
    self.controller.create_run(Run("t", "base", 8, session="sess-1", role=Role.TRAINER))
    self.seed_checkpoint("tinker://t/weights/v1", 42, version="ver-1")
    req = self.controller.submit_command("t", Op.OPTIM_STEP, b"{}", seq_id=7)
    [a1] = (await self.controller.take("n1", "b1", NodeStatus(1))).grants
    [w] = a1.work
    self.controller.finish("n1", "b1", a1.worker, w.request_id, OK, revision=w.request_id)
    await self.controller.aclose()

    self.controller = Controller(self.db_path)
    self.assertEqual(self.controller.get_session("sess-1")["metadata"], {"sdk": "0.39"})
    self.assertEqual(self.controller.db.get_checkpoint("tinker://t/weights/v1").version, "ver-1")
    self.assertEqual(await self.controller.wait_for_reply(req, 0), OK)
    self.assertEqual(self.controller.seen_request("t", 7), req)
