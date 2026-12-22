from test.helpers import ControllerTest
from tinyrl.types import LocalWorker, NodeStatus, Op, Reply, Residency, Run


class TestEvents(ControllerTest):
  async def test_the_scheduler_assigns_new_runs_and_the_log_has_the_process_membership(self):
    for run in ("a", "b"):
      self.controller.create_run(Run(run, "tiny", 4))
    self.controller.create_run(Run("f", "tiny", 0))
    status = NodeStatus(2)
    for run in ("a", "b", "f"):
      req = self.controller.submit_command(run, Op.CREATE_MODEL, b"{}")
      [grant] = (await self.controller.take("node", "boot", status)).grants
      self.assertTrue(
        self.controller.finish("node", "boot", grant.worker, req, Reply(True, "json", b"{}"), revision=req)
      )
      previous = status.workers.get(grant.worker, LocalWorker())
      status = NodeStatus(
        2,
        workers=status.workers
        | {
          grant.worker: LocalWorker(
            current=grant.gpus, spec=grant.spec, loaded=previous.loaded | {run: Residency(revision=req)}
          )
        },
      )
    await self.controller.take("node", "boot", status)
    state = self.controller.state()
    home = state.home
    self.assertEqual(home["a"], home["b"])
    self.assertNotEqual(home["a"], home["f"])
    self.assertEqual(sorted(r for r, wid in home.items() if wid == home["a"]), ["a", "b"])
    self.assertEqual(sorted(r for r, wid in home.items() if wid == home["f"]), ["f"])

  async def test_retirement_and_node_loss_report_the_observed_worker_ids(self):
    self.controller.create_run(Run("train", "base", 4))
    for node in ("retire", "lose"):
      req = self.controller.submit_command("train", Op.CREATE_MODEL, b"{}")
      [g] = (await self.controller.take(node, node, NodeStatus(1))).grants
      self.assertTrue(self.controller.finish(node, node, g.worker, req, Reply(True, "json", b"{}")))
      status = NodeStatus(1, workers={g.worker: LocalWorker(current=(0,), spec=g.spec, loaded={"train": Residency()})})
      await self.controller.take(node, node, status)
      self.assertEqual(len(self.controller.state().procs), 1)
      if node == "retire":
        await self.controller.take(node, node, NodeStatus(1))
        self.controller.expire_node(node, node)
      else:
        self.controller.expire_node(node, node)
      self.assertEqual(len(self.controller.state().procs), 0)
