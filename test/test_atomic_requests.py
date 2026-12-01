import asyncio
import sqlite3
import time

from test.helpers import ControllerTest
from tinyrl.control.controller import Controller
from tinyrl.types import Charge, Completion, NodeStatus, Op, Reply, Residency, Role, Run

OK = Reply(True, "application/json", b"{}")


class TestAtomicRequests(ControllerTest):
  async def test_first_request_and_its_model_are_one_transaction(self):
    run = Run("model", "base", 2)
    conn = self.controller.db
    conn.execute("CREATE TEMP TRIGGER fail BEFORE INSERT ON dedup BEGIN SELECT RAISE(ABORT,'failed'); END")
    with self.assertRaises(sqlite3.IntegrityError):
      self.controller.submit_command(run, Op.CREATE_MODEL, {}, -1)
    self.assertIsNone(self.controller.model(run.id))
    self.assertFalse(self.controller.events)
    self.assertFalse(self.controller.db.one("SELECT id FROM pending LIMIT 1"))
    conn.execute("DROP TRIGGER fail")
    req = self.controller.submit_command(run, Op.CREATE_MODEL, {}, -1)
    other = Controller(self.db_path)
    self.addAsyncCleanup(other.aclose)
    self.assertEqual(other.submit_command(run, Op.CREATE_MODEL, {}, -1), req)
    self.assertEqual([c.id for c in other.db.sql("SELECT id FROM pending")], [req])

  def test_first_sampler_request_over_budget_leaves_no_session_or_receipt(self):
    from unittest.mock import patch

    from tinyrl.control.samples import QueueFullError

    run = Run("samp-test", "base", 2, role=Role.SAMPLER)
    with patch("tinyrl.control.samples.SAMPLE_QUEUE_BYTES", 1), self.assertRaises(QueueFullError):
      self.controller.submit_command(run, Op.SAMPLE, b"large", seq_id=1)
    self.assertIsNone(self.controller.model(run.id))
    self.assertIsNone(self.controller.seen_request(run.id, 1))
    self.assertFalse(self.controller.events)
    self.assertIsNone(self.controller.queue.sampling_sessions.get(run.id))

  def test_rejected_trainer_admission_never_exposes_its_dependent_sampler(self):
    db = self.controller.db
    db.executescript("""
      PRAGMA foreign_keys=ON;
      CREATE TABLE parent(x PRIMARY KEY);
      CREATE TABLE dependent(x REFERENCES parent(x) DEFERRABLE INITIALLY DEFERRED);
      CREATE TRIGGER reject_on_commit AFTER INSERT ON dedup BEGIN INSERT INTO dependent VALUES(1); END;
    """)
    trainer = Run("model", "base", 2)
    sampler = Run("samp-dependent", "base", 2, role=Role.SAMPLER)
    with self.assertRaises(sqlite3.IntegrityError):
      self.controller.submit_command(trainer, Op.SAVE_WEIGHTS_FOR_SAMPLER, {}, 7, sampler=sampler)
    self.assertIsNone(self.controller.model(trainer.id))
    self.assertIsNone(self.controller.model(sampler.id))
    self.assertFalse(self.controller.events)

  def test_session_expiry_only_drops_samples_after_committing_its_durable_changes(self):
    self.controller.db.heartbeat_session("client")
    run = Run("samp-client", "base", 2, session="client", role=Role.SAMPLER)
    req = self.controller.submit_command(run, Op.SAMPLE, {})
    self.controller.db.sql(
      "CREATE TEMP TRIGGER reject_expiry BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT,'failed'); END"
    )
    with self.assertRaises(sqlite3.IntegrityError):
      self.controller.end_session("client")
    self.assertTrue(self.controller.get_session("client")["active"])
    self.assertEqual(self.controller.queued_and_in_flight(run.id), {"live": True, "queued": 1, "in_flight": []})
    self.assertEqual(self.controller.queue.get(req).id, req)

  def test_admission_uses_the_runs_actual_queue_for_every_operation(self):
    trainer, sampler = Run("model", "base", 2), Run("samp-live", "base", 2, role=Role.SAMPLER)
    sample = self.controller.submit_command(sampler, Op.OPTIM_STEP, {})
    train = self.controller.submit_command(trainer, Op.SAMPLE, {})
    self.assertTrue(self.controller.queue.get(sample).sample)
    self.assertFalse(self.controller.queue.get(train).sample)
    self.assertEqual([r.id for r in self.controller.db.sql("SELECT id FROM commands")], [train])
    self.assertEqual(set(self.controller.queue.sampling_sessions), {sampler.id})

  async def test_settling_a_sample_is_atomic_and_only_its_clone_wakes_up(self):
    run = Run("samp-test", "base", 2, role=Role.SAMPLER, account="team")
    self.controller.create_run(run)
    req = self.controller.submit_command(run.id, Op.SAMPLE, {}, 2_000_000_001)
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    owner = (grant.worker, "east", "boot")
    watchers = [asyncio.create_task(self.controller.retrieve_futures(run.id, i, 0, 0.2)) for i in (1, 2)]
    await asyncio.sleep(0)
    reply = Reply(True, "application/json", b"{}", {"sequence": ("object", 0, 41)})
    charge = Charge(busy_ms=5, gpu_ms=5)
    self.controller.db.sql(
      "CREATE TEMP TRIGGER reject_account BEFORE INSERT ON accounts BEGIN SELECT RAISE(ABORT,'simulated commit failure'); END"
    )
    try:
      with self.assertRaises(sqlite3.IntegrityError):
        self.controller.complete_command(req, owner, Completion(reply, charge))
    finally:
      self.controller.db.sql("DROP TRIGGER reject_account")
    self.assertFalse(any(w.done() for w in watchers))
    self.assertFalse(self.controller.db.read_stability({"sequence"}, time.time()))
    self.assertFalse(self.controller.queue.sample_replies.unread)
    self.assertFalse(self.controller.queue.sample_replies.read)
    self.assertEqual(self.controller.get_run(run.id)["cmds"], 0)
    self.assertTrue(self.controller.complete_command(req, owner, Completion(reply, charge)))
    self.assertFalse(self.controller.complete_command(req, owner, Completion(reply, charge)))
    (other, _), (matched, cursor) = await asyncio.gather(*watchers)
    self.assertFalse(other)
    self.assertEqual([r["request_id"] for r in matched], [req])
    self.assertEqual(self.controller.service["team"], 5.0)
    self.assertEqual(self.controller.db.read_stability({"sequence"}, time.time()), reply.stability)
    self.assertEqual(await self.controller.retrieve_futures(run.id, 2, cursor, 0, [req]), ([], cursor))
    reader = Controller(self.db_path)
    self.addAsyncCleanup(reader.aclose)
    self.assertEqual(reader.service["team"], 5.0)
    self.assertIsNone(reader.model(run.id))

  async def test_recovery_errors_settle_at_fifo_head_without_compute(self):
    self.controller.create_run(Run("lost", "base", 2))
    req = self.controller.submit_command("lost", Op.CREATE_MODEL, {})
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.controller.finish("east", "boot", grant.worker, req, OK, revision=req)
    self.controller.expire_node("east", "boot")
    first = self.controller.submit_command("lost", Op.OPTIM_STEP, {})
    second = self.controller.submit_command("lost", Op.LOAD_WEIGHTS, {}, uri="tinker://lost/weights/gone")
    last = self.controller.submit_command("lost", Op.DELETE_MODEL, {})
    self.controller.maintain()
    self.assertIn(b"lost its unsaved steps", (await self.controller.wait_for_reply(first, 0)).body)
    self.assertIn(b"no checkpoint", (await self.controller.wait_for_reply(second, 0)).body)
    self.assertTrue((await self.controller.wait_for_reply(last, 0)).ok)
    self.assertFalse(self.controller.live_nodes())
    self.assertEqual(self.controller.get_run("lost")["status"], "deleted")

  async def test_cancelled_training_result_survives_restart_and_its_mutation_still_owns_the_fifo(self):
    from tinyrl.types import LocalWorker

    run = Run("trainer", "base", 4)
    self.controller.create_run(run)
    req = self.controller.submit_command(run.id, Op.OPTIM_STEP, {})
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    report = NodeStatus(1, workers={grant.worker: LocalWorker(current=(0,), holding=(req,))})
    await self.controller.take("east", "boot", report)
    self.assertTrue(self.controller.cancel_request(req))
    cancelled = await self.controller.wait_for_reply(req, 0)
    self.assertIn(b"cancelled", cancelled.body)
    # The worker can outlive the public reply TTL. Its pending call still pins the client's cancellation.
    self.controller.db.sql("UPDATE replies SET expires=0 WHERE id=?", (req,))
    self.controller.gc_due = 0
    self.controller.maintain()
    self.assertEqual(await self.controller.wait_for_reply(req, 0), cancelled)
    tail = self.controller.submit_command(run.id, Op.OPTIM_STEP, {})
    await self.controller.aclose()
    self.controller = Controller(self.db_path)
    self.assertEqual(await self.controller.wait_for_reply(req, 0), cancelled)
    self.assertFalse(any(g.work for g in (await self.controller.take("east", "boot", report)).grants))
    self.assertTrue(
      self.controller.finish("east", "boot", grant.worker, req, OK, Charge(busy_ms=8, gpu_ms=8), revision=req)
    )
    self.assertFalse(self.controller.finish("east", "boot", grant.worker, req, OK, revision=req))
    self.assertEqual(await self.controller.wait_for_reply(req, 0), cancelled)
    row = self.controller.record(run.id)
    self.assertEqual((row.revision, row.steps, row.cmds), (req, 1, 1))
    self.assertFalse(self.controller.detach("east", "boot", grant.worker, run.id, "old", revision="old"))
    view = NodeStatus(1, workers={grant.worker: LocalWorker(current=(0,), loaded={run.id: Residency(False)})})
    [next_grant] = (await self.controller.take("east", "boot", view)).grants
    self.assertEqual(next_grant.work[0].request_id, tail)

  async def test_claiming_a_clean_model_leaves_its_weight_source_untouched(self):
    run = Run("new", "base", 4)
    req = self.controller.submit_command(run, Op.CREATE_MODEL, {})
    conn = self.controller.db
    conn.execute(
      "CREATE TEMP TRIGGER lock_runs BEFORE UPDATE OF status,owner_wid,owner_node,owner_boot,snapshot,revision ON training_runs BEGIN SELECT raise(ABORT,'rewrote the model'); END"
    )
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.assertIsNone(self.controller.record(run.id).owner)
    self.assertEqual(self.controller.get_run(run.id)["owner"], [grant.worker, "east", "boot"])
    conn.execute("DROP TRIGGER lock_runs")
    self.assertTrue(self.controller.finish("east", "boot", grant.worker, req, OK, revision=req))
    self.assertEqual(self.controller.record(run.id).revision, req)
    self.assertEqual(self.controller.db.one("SELECT count(*) FROM commands WHERE run_id=?", (run.id,))[0], 0)

  async def test_sample_cancellation_wakes_a_node_already_waiting_for_its_next_grant(self):
    from tinyrl.types import LocalWorker

    run = Run("samp-long", "base", 4, role=Role.SAMPLER)
    req = self.controller.submit_command(run, Op.SAMPLE, {})
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    inventory = NodeStatus(1, workers={grant.worker: LocalWorker(current=(0,), holding={req: 0})})
    waiter = asyncio.create_task(self.controller.take("east", "boot", inventory, wait_ms=3000))
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())
    self.controller.cancel_request(req)
    plan = await asyncio.wait_for(waiter, 0.5)
    self.assertEqual(plan.cancel, ((grant.worker, req, 0),))

  async def test_replay_keeps_wave_order_across_a_database_refresh(self):
    for run in ("samp-red", "samp-blue"):
      self.controller.create_run(Run(run, "base", 2, role=Role.SAMPLER, account=run))
    requests = [self.controller.submit_command(("samp-red", "samp-blue")[i % 2], Op.SAMPLE, {}) for i in range(10)]
    [first] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    order = [w.request_id for w in first.work]
    self.assertCountEqual(order, requests)
    other = Controller(self.db_path)
    self.addAsyncCleanup(other.aclose)
    other.db.heartbeat_session("another-client")
    [redelivery] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.assertEqual([w.request_id for w in redelivery.work], order)
    self.controller.expire_node("east", "boot")
    [reclaimed] = (await self.controller.take("west", "new-boot", NodeStatus(1))).grants
    self.assertCountEqual([w.request_id for w in reclaimed.work], requests)
    self.assertTrue(all(w.attempt == 1 for w in reclaimed.work))

  async def test_read_cursors_are_released_when_their_sampling_run_disappears(self):
    for name in ("samp-deleted", "samp-orphan", "samp-live"):
      run = Run(name, "base", 2, role=Role.SAMPLER)
      req = self.controller.submit_command(run, Op.SAMPLE, {})
      self.assertTrue(self.controller.complete_command(req, None, Completion(OK)))
    self.controller.delete_run("samp-deleted")
    self.assertFalse(self.controller.queue.sampling_sessions["samp-deleted"].receipts)
    del self.controller.queue.sampling_sessions["samp-orphan"]
    self.controller.maintain()
    self.assertEqual(
      {(rid, clone) for rid, s in self.controller.queue.sampling_sessions.items() for clone in s.receipts},
      {("samp-live", 0)},
    )

  async def test_waiting_reader_sees_another_controller_commit_without_loading_its_request_history(self):
    other = Controller(self.db_path)
    self.addAsyncCleanup(other.aclose)
    run = Run("external", "base", 2)
    req = other.submit_command(run, Op.CREATE_MODEL, {}, 4)
    waiter = asyncio.create_task(self.controller.wait_for_reply(req, timeout=0.05))
    await asyncio.sleep(0)
    self.assertFalse(waiter.done())
    self.assertTrue(other.complete_command(req, None, Completion(OK)))
    self.assertEqual(await waiter, OK)
    self.assertEqual(self.controller.seen_request(run.id, 4), req)
