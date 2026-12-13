import unittest

from tinyrl.control.controller import Controller
from tinyrl.types import MAX_SEQS, Checkpoint, LocalWorker, NodeStatus, Op, Reply, Role, Run


class TestSampleFailover(unittest.IsolatedAsyncioTestCase):
  async def test_legacy_report_from_another_worker_cannot_pin_a_delivery(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    req = controller.submit_command(Run("s", "base", 4, role=Role.SAMPLER), Op.SAMPLE, {})
    [grant] = (await controller.take("east", "boot", NodeStatus(1))).grants

    other = LocalWorker(current=grant.gpus, spec=grant.spec, holding=(req,))
    await controller.take("east", "boot", NodeStatus(1, draining=True, workers={"other": other}))
    [moved] = (await controller.take("west", "boot", NodeStatus(1))).grants
    self.assertEqual((moved.work[0].request_id, moved.work[0].attempt), (req, 1))

  async def test_old_attempt_cannot_suppress_replay_or_pin_a_delivery_during_drain(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    run = Run("s", "base", 4, role=Role.SAMPLER)
    req = controller.submit_command(run, Op.SAMPLE, {})
    [first] = (await controller.take("east", "boot", NodeStatus(1))).grants
    await controller.take("east", "boot", NodeStatus(1, draining=True))

    async def report(holding, *, draining=False):
      worker = LocalWorker(current=first.gpus, spec=first.spec, holding=holding)
      status = NodeStatus(1, draining=draining, workers={first.worker: worker})
      return await controller.take("east", "boot", status)

    [retry] = (await report({})).grants
    self.assertEqual((retry.worker, retry.work[0].attempt), (first.worker, 1))
    stale = await report({req: 0})
    self.assertEqual(stale.cancel, ((first.worker, req, 0),))
    self.assertEqual(stale.grants, [retry])
    self.assertEqual((await report({req: 1})).grants, [])

    plan = await report({req: 0}, draining=True)
    self.assertEqual(plan.cancel, ((first.worker, req, 0),))
    [moved] = (await controller.take("west", "boot", NodeStatus(1))).grants
    self.assertEqual((moved.work[0].request_id, moved.work[0].attempt), (req, 2))

  async def test_unstarted_claim_can_move_on_cache_loss_and_fences_all_earlier_attempts(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    uri, version = "tinker://train/sampler_weights/latest", "v1"
    with controller.db:
      controller.db.put_checkpoint(Checkpoint(uri, version, 1))
    cold, warm = NodeStatus(1), NodeStatus(1, staged=(version,))
    for node in ("east", "west"):
      await controller.take(node, node, cold)
    controller.create_run(Run("sample", "base", 8, role=Role.SAMPLER, model_path=uri))
    ids = [controller.submit_command("sample", Op.SAMPLE, b"{}") for _ in range(MAX_SEQS + 1)]
    [first] = [g for g in (await controller.take("east", "east", warm)).grants if g.work]
    running, unseen = first.work[:2]
    self.assertEqual(running.request_id, ids[0])

    # Cache eviction leaves one sample executing. Its unstarted siblings can run on the staged replica.
    local = LocalWorker(current=first.gpus, spec=first.spec, holding=(running.request_id,))
    await controller.take("east", "east", NodeStatus(1, workers={first.worker: local}))
    [west] = [g for g in (await controller.take("west", "west", warm)).grants if g.work]
    west_claim = next(w for w in west.work if w.request_id == unseen.request_id)
    self.assertNotIn(running.request_id, [w.request_id for w in west.work])
    ok = Reply(True, "application/json", b"{}")
    self.assertTrue(controller.finish("east", "east", first.worker, running.request_id, ok, attempt=running.attempt))
    self.assertFalse(controller.finish("east", "east", first.worker, unseen.request_id, ok, attempt=unseen.attempt))

    # Return to the same boot and worker that owned the initial attempt.
    await controller.take("west", "west", cold)
    [east] = [
      g
      for g in (
        await controller.take(
          "east",
          "east",
          NodeStatus(1, workers={first.worker: LocalWorker(current=first.gpus, spec=first.spec)}, staged=(version,)),
        )
      ).grants
      if g.work
    ]
    current = next(w for w in east.work if w.request_id == unseen.request_id)
    self.assertEqual(east.worker, first.worker)
    self.assertEqual(current.version, version)
    self.assertLess(unseen.attempt, west_claim.attempt)
    self.assertLess(west_claim.attempt, current.attempt)
    self.assertFalse(controller.finish("east", "east", east.worker, unseen.request_id, ok))
    self.assertFalse(controller.finish("west", "west", west.worker, unseen.request_id, ok, attempt=west_claim.attempt))
    self.assertTrue(controller.finish("east", "east", east.worker, unseen.request_id, ok, attempt=current.attempt))
    self.assertEqual(await controller.wait_for_reply(unseen.request_id, 0), ok)

  async def test_unstaged_old_revision_does_not_block_later_samples_in_same_run(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    uri = "tinker://train/sampler_weights/latest"
    controller.create_run(Run("sample", "base", 8, role=Role.SAMPLER, model_path=uri))
    ids = []
    for version in ("v1", "v2", "v1", "v2"):
      with controller.db:
        controller.db.put_checkpoint(Checkpoint(uri, version, 1))
      ids.append(controller.submit_command("sample", Op.SAMPLE, b"{}"))
    plan = await controller.take("n", "boot", NodeStatus(1))
    self.assertEqual(set(plan.stage), {"v1", "v2"})
    plan = await controller.take("n", "boot", NodeStatus(1, staged=("v2",)))
    [grant] = [g for g in plan.grants if g.work]
    self.assertEqual([w.request_id for w in grant.work], [ids[1], ids[3]])
    self.assertEqual(set(plan.stage), {"v1", "v2"})
