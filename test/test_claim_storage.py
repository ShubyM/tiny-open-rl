import sqlite3

from test.helpers import ControllerTest
from tinyrl.types import Charge, NodeStatus, Op, Reply, Role, Run

OK = Reply(True, "application/json", b"{}")


class TestClaimStorage(ControllerTest):
  async def test_sample_keeps_its_version_on_retry_and_reassignment(self):
    uri = "tinker://trainer/sampler_weights/latest"
    self.seed_checkpoint(uri, 1, version="first")
    self.controller.create_run(Run("s", "base", 8, role=Role.SAMPLER, model_path=uri))
    first = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    staged = NodeStatus(1, staged=("first", "second"))

    [initial] = [g for g in (await self.controller.take("east", "boot1", staged)).grants if g.work]
    self.seed_checkpoint(uri, 1, version="second")
    second = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    [replay] = [g for g in (await self.controller.take("east", "boot1", staged)).grants if g.work]
    self.assertEqual(replay, initial)
    self.assertIn("first", self.controller.live_versions())

    self.controller.nodes["east"].until = 0
    [retry] = [g for g in (await self.controller.take("west", "boot2", staged)).grants if g.work]
    self.assertEqual([(w.request_id, w.version) for w in retry.work], [(first, "first")])
    self.assertTrue(self.controller.finish("west", "boot2", retry.worker, first, OK, attempt=retry.work[0].attempt))
    self.assertNotIn("first", self.controller.live_versions())
    [new] = [g for g in (await self.controller.take("west", "boot2", staged)).grants if g.work]
    self.assertEqual([(w.request_id, w.version) for w in new.work], [(second, "second")])

  async def test_redelivered_wave_preserves_interleaved_run_order(self):
    for run in ("a", "b"):
      self.controller.create_run(Run(run, "base", 8, role=Role.SAMPLER, account="owner"))
      for _ in range(2):
        self.controller.submit_command(run, Op.SAMPLE, b"{}")
    [initial] = [g for g in (await self.controller.take("n", "boot", NodeStatus(1))).grants if g.work]
    self.assertEqual([w.run for w in initial.work], ["a", "b", "a", "b"])
    [replay] = [g for g in (await self.controller.take("n", "boot", NodeStatus(1))).grants if g.work]
    self.assertEqual(replay, initial)

  async def test_failed_finish_preserves_trainer_claim_and_bills_once_on_retry(self):
    self.controller.create_run(Run("r", "base", 8, account="a"))
    req = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    [grant] = [g for g in (await self.controller.take("n", "b", NodeStatus(1))).grants if g.work]
    # Fail the run update after the reply and billing writes have already succeeded.
    self.controller.db.execute(
      """CREATE TEMP TRIGGER fail_run_write BEFORE UPDATE OF cmds ON training_runs
         BEGIN SELECT RAISE(ABORT, 'injected write failure'); END"""
    )
    try:
      with self.assertRaisesRegex(sqlite3.IntegrityError, "injected write failure"):
        self.controller.finish("n", "b", grant.worker, req, OK, Charge(gpu_ms=5), revision=req)
    finally:
      self.controller.db.execute("DROP TRIGGER fail_run_write")

    self.assertIsNone(await self.controller.wait_for_reply(req, 0))
    self.assertEqual([x["request_id"] for x in self.controller.queued_and_in_flight("r")["in_flight"]], [req])
    [replay] = [g for g in (await self.controller.take("n", "b", NodeStatus(1))).grants if g.work]
    self.assertEqual(replay, grant)
    self.assertTrue(self.controller.finish("n", "b", grant.worker, req, OK, Charge(gpu_ms=5), revision=req))
    self.assertEqual(await self.controller.wait_for_reply(req, 0), OK)
    self.assertEqual(self.controller.service["a"], 5)
    self.assertEqual(self.controller.get_run("r")["steps"], 1)
