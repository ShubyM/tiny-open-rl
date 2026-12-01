from test.helpers import BusTest
from tinyrl.types import Ev, LocalWorker, NodeStatus, Op, Reply, Residency, Run


class TestEvents(BusTest):
  async def test_round_trip(self):
    first = self.bus.record_event(Ev.NODE_UP, {"node": "n", "gpus": 2, "memory": 0}).id
    second = self.bus.record_event(Ev.NODE_LOST, {"node": "n"}).id
    events = self.bus.read_events()
    self.assertEqual([(e.id, e.kind) for e in events], [(first, "node_up"), (second, "node_lost")])
    self.assertEqual(events[0].body, {"node": "n", "gpus": 2, "memory": 0})
    self.assertLessEqual(events[0].t, events[1].t)
    self.assertEqual([e.id for e in self.bus.read_events(first)], [second])

  async def test_the_scheduler_assigns_new_runs_and_the_log_has_the_process_membership(self):
    for run in ("a", "b"):
      self.bus.create_run(Run(run, "tiny", 4))
    self.bus.create_run(Run("f", "tiny", 0))
    status = NodeStatus(2)
    for run in ("a", "b", "f"):
      req = self.bus.submit_command(run, Op.CREATE_MODEL, b"{}")
      [grant] = (await self.bus.take("node", "boot", status)).grants
      self.assertTrue(self.bus.finish("node", "boot", grant.worker, req, Reply(True, "json", b"{}"), revision=req))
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
    await self.bus.take("node", "boot", status)
    state = self.bus.state()
    home = state.home
    self.assertEqual(home["a"], home["b"])
    self.assertNotEqual(home["a"], home["f"])
    self.assertEqual(sorted(r for r, wid in home.items() if wid == home["a"]), ["a", "b"])
    self.assertEqual(sorted(r for r, wid in home.items() if wid == home["f"]), ["f"])

  async def test_retirement_and_node_loss_report_the_observed_worker_ids(self):
    self.bus.create_run(Run("train", "base", 4))
    for node in ("retire", "lose"):
      req = self.bus.submit_command("train", Op.CREATE_MODEL, b"{}")
      [g] = (await self.bus.take(node, node, NodeStatus(1))).grants
      self.assertTrue(self.bus.finish(node, node, g.worker, req, Reply(True, "json", b"{}")))
      status = NodeStatus(1, workers={g.worker: LocalWorker(current=(0,), spec=g.spec, loaded={"train": Residency()})})
      await self.bus.take(node, node, status)
      self.assertEqual(len(self.bus.state().procs), 1)
      if node == "retire":
        await self.bus.take(node, node, NodeStatus(1))
        self.bus.expire_node(node, node)
      else:
        self.bus.expire_node(node, node)
      self.assertEqual(len(self.bus.state().procs), 0)
      self.assertEqual([e.body["proc"] for e in self.bus.events if e.kind == Ev.UNPLACED][-1], g.worker)
