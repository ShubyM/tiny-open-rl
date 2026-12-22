import asyncio
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tinyrl.control.controller import Controller
from tinyrl.node import NodeDaemon, Worker
from tinyrl.types import (
  Charge,
  Cmd,
  Completion,
  DetachRun,
  FencedError,
  Grant,
  LocalWorker,
  NodePlan,
  NodeStatus,
  Op,
  Release,
  Reply,
  Residency,
  Role,
  Run,
  RunStatus,
  WorkerSpec,
)
from tinyrl.wire import Out, Seq
from tinyrl.workers.process import Process
from tinyrl.workers.sampler import Sampler


class TestPullRecovery(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.control = SimpleNamespace(finish=AsyncMock(return_value=True), detach=AsyncMock(return_value=True))
    self.node = NodeDaemon(self.control, gpus=2, gpu_mib=0, store=Mock())
    self.addAsyncCleanup(self.node.close)

  def grant(self, worker, block, spec=WorkerSpec(), version=None):
    cmd = Cmd(worker, "1-1", Op.SAMPLE if spec.role == Role.SAMPLER else Op.CREATE_MODEL, b"{}")
    return Grant(worker, spec, block, (replace(cmd, version=version),))

  async def test_blocked_pull_cannot_extend_local_lease_or_keep_child_alive(self):

    async def blocked(*args, **kwargs):
      await asyncio.Event().wait()

    self.control.take = AsyncMock(side_effect=blocked)
    old = self.node.boot_id
    process = SimpleNamespace(close=AsyncMock(), proc=None)
    self.node.workers["old"] = Worker("old", WorkerSpec(), process, resident=(0,))
    with patch("tinyrl.node.LEASE_MS", 50):
      self.assertFalse(await asyncio.wait_for(self.node.step_once(), 1))
    self.assertNotEqual(old, self.node.boot_id)
    self.assertFalse(self.node.workers)
    process.close.assert_awaited_once()

  async def test_fencing_reaps_other_workers_during_slow_cancellation_and_close(self):
    stopped, close_started, finish_close, finish_cancel = (asyncio.Event() for _ in range(4))
    held = WorkerSpec()

    async def slow_cancel():
      try:
        await asyncio.Event().wait()
      finally:
        await finish_cancel.wait()

    async def slow_close():
      close_started.set()
      await finish_close.wait()

    a = self.node.workers["cancel"] = Worker("cancel", held, SimpleNamespace(close=AsyncMock()))
    a.tasks["job", 1] = asyncio.create_task(slow_cancel())
    self.node.workers["close"] = Worker("close", held, SimpleNamespace(close=slow_close))
    self.node.workers["other"] = Worker("other", held, SimpleNamespace(close=AsyncMock(side_effect=stopped.set)))
    await asyncio.sleep(0)
    reset = asyncio.create_task(self.node.reset())
    try:
      async with asyncio.timeout(1):
        await asyncio.gather(stopped.wait(), close_started.wait())
      self.assertFalse(reset.done())
    finally:
      finish_cancel.set()
      finish_close.set()
      await reset
    self.assertFalse(self.node.workers)

  async def test_failed_save_transport_reaps_the_living_trainer(self):
    child = """
from multiprocessing.connection import Connection
import socket, time
connection = Connection(0)
connection.recv()
socket.socket(fileno=0).shutdown(socket.SHUT_RDWR)
time.sleep(60)
"""
    model = Process([sys.executable, "-c", child], dict(os.environ))
    self.addAsyncCleanup(model.close)
    worker = self.node.workers["w"] = Worker("w", WorkerSpec(), model, resident=(0,))
    worker.loaded["run"] = Residency(revision="run/1")
    with patch("tinyrl.node.TICK", 0):
      self.node.apply(NodePlan(release={"w": Release.STOP}))
      await asyncio.wait_for(worker.maintenance, 10)
      async with asyncio.timeout(2):
        while model.proc.poll() is None:
          await asyncio.sleep(0.01)
      self.node.apply(NodePlan())
      self.assertIsNotNone(worker.maintenance)
      await asyncio.wait_for(worker.maintenance, 10)
    self.assertNotIn("w", self.node.workers)
    self.assertIsNotNone(model.proc.poll())

  async def test_transport_error_after_local_deadline_fences_immediately(self):
    async def blocked(*args, **kwargs):
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError as exc:
        raise ConnectionResetError("transport closed during timeout") from exc

    self.control.take = blocked
    old = self.node.boot_id
    process = SimpleNamespace(close=AsyncMock(), proc=None)
    self.node.workers["old"] = Worker("old", WorkerSpec(), process, resident=(0,))
    with patch("tinyrl.node.LEASE_MS", 50):
      self.assertFalse(await asyncio.wait_for(self.node.step_once(), 1))
    process.close.assert_awaited_once()
    self.assertNotEqual(old, self.node.boot_id)

  async def test_cancelled_cold_sampler_waiter_does_not_restart_its_siblings_engine(self):
    entered, ready = asyncio.Event(), asyncio.Event()

    async def resume(gpus):
      entered.set()
      await ready.wait()

    model = SimpleNamespace(resume=AsyncMock(side_effect=resume), close=AsyncMock())
    worker = self.node.workers["s"] = Worker("s", WorkerSpec(Role.SAMPLER), model)
    first, second = [asyncio.create_task(worker.place((0,))) for _ in range(2)]
    try:
      await entered.wait()
      first.cancel()
      await asyncio.gather(first, return_exceptions=True)
      self.assertFalse(second.done())
      self.assertEqual(worker.observe(0, {}).current, (0,))
    finally:
      ready.set()
      await second
    model.resume.assert_awaited_once()

  async def test_races_and_stale_grants_never_admit_overlapping_physical_work(self):
    first = self.grant("first", (0,))
    other = self.grant("other", (0,))
    parked = asyncio.Event()
    first_model = SimpleNamespace(park=AsyncMock(side_effect=parked.wait), close=AsyncMock(), proc=None)
    worker = self.node.workers["first"] = Worker("first", first.spec, first_model, resident=(0,))
    self.node.open_model = Mock(side_effect=AssertionError("overlapping process opened"))
    self.node.apply(NodePlan([other], {"first": Release.PARK}))
    await asyncio.sleep(0)
    self.node.apply(NodePlan([other]))
    self.node.open_model.assert_not_called()
    parked.set()
    await worker.maintenance
    self.assertFalse(worker.resident)
    startup = asyncio.Event()
    self.node.open_model.side_effect = lambda w, s, g: SimpleNamespace(
      resume=AsyncMock(side_effect=startup.wait), close=AsyncMock(), proc=None
    )
    self.node.apply(NodePlan([other, self.grant("third", (0,)), self.grant("bad", (1, 2))]))
    self.assertEqual(set(self.node.workers), {"first", "other"})
    self.assertEqual(self.node.workers["other"].observe(0, {}).current, (0,))

  async def test_failed_spawn_terminates_the_claim_with_its_original_error(self):
    self.node.open_model = Mock(side_effect=OSError("launcher failed"))
    turn = self.grant("trainer", (1,))
    self.node.apply(NodePlan([turn]))
    await asyncio.gather(*self.node.workers["trainer"].tasks.values())
    self.control.take = AsyncMock(return_value=NodePlan())
    self.assertTrue(await self.node.step_once())
    [(wid, rid, result)] = self.control.take.await_args.args[2].completed
    self.assertEqual((wid, rid), ("trainer", turn.work[0].request_id))
    self.assertFalse(result.reply.ok)
    self.assertIn(b"launcher failed", result.reply.body)
    self.assertTrue(result.dead)

  async def test_failed_resume_reserves_its_gpu_until_the_device_process_exits(self):
    close_started, release = asyncio.Event(), asyncio.Event()

    async def close():
      close_started.set()
      await release.wait()

    def spawn(wid, spec, gpus):
      model = SimpleNamespace(resume=AsyncMock(side_effect=RuntimeError("CUDA init failed")), close=close, proc=None)
      return model

    self.node.open_model = Mock(side_effect=spawn)
    bad, other = self.grant("bad", (0,)), self.grant("other", (0,))
    self.node.apply(NodePlan([bad]))
    worker = self.node.workers["bad"]
    await asyncio.gather(*worker.tasks.values())
    self.control.take = AsyncMock(return_value=NodePlan([other]))
    self.assertTrue(await self.node.step_once())
    await close_started.wait()
    try:
      self.assertEqual(worker.observe(0, {}).current, (0,))
      self.node.apply(NodePlan([other]))
      self.assertNotIn("other", self.node.workers)
    finally:
      release.set()
      await worker.maintenance
    self.node.apply(NodePlan([other]))
    self.assertIn("other", self.node.workers)

  async def test_lost_heartbeat_response_replays_every_receipt_and_charges_once(self):
    from tinyrl.types import Completion

    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    controller.create_run(Run("s", "base", 2, role=Role.SAMPLER, account="team"))
    requests = [controller.submit_command("s", Op.SAMPLE, {}) for _ in range(3)]
    node, boot = self.node.id, self.node.boot_id
    [grant] = (await controller.take(node, boot, NodeStatus(1))).grants
    child = SimpleNamespace(close=AsyncMock(), proc=None)
    worker = self.node.workers[grant.worker] = Worker(grant.worker, grant.spec, child, resident=(0,))
    response = Reply(True, "application/octet-stream", b"x" * 1024)

    async def finish(work):
      return Completion(response, Charge(gpu_ms=1), work.attempt)

    for item in grant.work:
      worker.tasks[item.request_id, item.attempt] = asyncio.create_task(finish(item))
    await asyncio.gather(*worker.tasks.values())
    payloads = []

    async def take(*args, **kw):
      plan = await controller.take(*args, **kw)
      payloads.append(args[2].completed)
      if len(payloads) == 1:
        raise ConnectionResetError("lost reply after commit")
      return plan

    self.control.take = take
    self.node.swept = float("inf")
    self.assertFalse(await self.node.step_once())
    self.assertEqual(len(worker.tasks), 3)
    self.assertTrue(await self.node.step_once())
    self.assertEqual(payloads[0], payloads[1])
    self.assertEqual([key for _, key, _ in payloads[0]], requests)
    self.assertFalse(worker.tasks)
    self.assertFalse(controller.node_status()[node].completed)
    self.assertEqual(controller.service["team"], 3)
    self.assertEqual([await controller.wait_for_reply(req, 0) for req in requests], [response] * 3)

  async def test_large_results_keep_the_exact_unreported_attempts_until_their_next_pull(self):
    spec = WorkerSpec(Role.SAMPLER, "base", True)
    reply = Reply(True, "application/octet-stream", b"a" * (5 * 2**20))
    model = SimpleNamespace(execute=AsyncMock(return_value=reply), close=AsyncMock(), proc=None)
    worker = self.node.workers["sampler"] = Worker("sampler", spec, model, resident=(0,))
    work = tuple(Cmd("s", str(i), Op.SAMPLE, b"{}", attempt=i + 1) for i in range(3))
    self.node.apply(NodePlan([Grant("sampler", spec, (0,), work)]))
    await asyncio.gather(*worker.tasks.values())
    self.control.take = AsyncMock(return_value=NodePlan())
    for i, item in enumerate(work):
      self.assertTrue(await self.node.step_once())
      status = self.control.take.await_args.args[2]
      self.assertEqual(
        [(wid, rid, r.attempt) for wid, rid, r in status.completed], [("sampler", item.request_id, item.attempt)]
      )
      self.assertEqual(status.workers["sampler"].holding, {w.request_id: w.attempt for w in work[i + 1 :]})
    self.assertFalse(worker.tasks)

  async def test_evicted_staged_version_is_released_before_any_gpu_is_occupied(self):
    sample = self.grant("s", (0,), WorkerSpec(Role.SAMPLER), "version-a")
    with tempfile.TemporaryDirectory() as root:
      folder = Path(root, "version-a")
      folder.mkdir()
      self.node.wanted = {"version-a"}
      self.node.store.cached_folder.side_effect = lambda _: str(folder) if folder.is_dir() else None
      folder.rmdir()
      self.node.open_model = Mock()
      self.node.apply(NodePlan([sample]))
      self.node.open_model.assert_not_called()
      self.control.take = AsyncMock(return_value=NodePlan())
      await self.node.step_once()
      self.assertFalse(self.control.take.await_args.args[2].staged)

  async def test_completed_checkpoints_fall_out_of_heartbeats_when_the_queue_moves_on(self):
    self.node.store.cached_folder.side_effect = lambda v: "/cache/" + v
    self.node.apply(NodePlan(stage=("used", "still-needed")))
    self.control.take = AsyncMock(return_value=NodePlan(stage=("still-needed",)))
    await self.node.step_once()
    await self.node.step_once()
    reports = [set(call.args[2].staged) for call in self.control.take.await_args_list]
    self.assertEqual(reports, [{"used", "still-needed"}, {"still-needed"}])

  async def test_detach_during_a_claim_preserves_resident_revision_for_replay(self):
    model = SimpleNamespace(call=AsyncMock(return_value="snap"), close=AsyncMock(), proc=None)
    local = self.node.workers["w"] = Worker("w", WorkerSpec(), model, resident=(0,))
    local.loaded["a"] = Residency(revision="a/1")
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    controller.create_run(Run("a", "base", 0))
    controller.submit_command("a", Op.OPTIM_STEP, {})
    owner = "w", self.node.id, self.node.boot_id
    self.assertTrue(controller.claim(controller.queue.head("a"), owner, (0,)))
    self.control.take = controller.take
    self.node.swept = float("inf")
    self.node.apply(NodePlan(release={"w": DetachRun("a")}))
    with patch("tinyrl.node.TICK", 0):
      async with asyncio.timeout(1):
        await local.maintenance
        await self.node.step_once()
        self.assertIsNone(local.maintenance)
    model.call.assert_awaited_once()
    [held] = controller.state().procs["w"].claims
    self.assertEqual((held.run, held.block), ("a", (0,)))
    self.assertEqual(local.loaded["a"].revision, "a/1")

  async def test_early_transport_timeout_preserves_boot_and_empty_sweep_collects_all_objects(self):
    self.control.take = AsyncMock(side_effect=[TimeoutError("early connection failure"), NodePlan(sweep=[])])
    self.node.store.versions.return_value = {"unused"}
    boot = self.node.boot_id
    self.assertFalse(await self.node.step_once())
    self.assertEqual(self.node.boot_id, boot)
    self.assertTrue(await self.node.step_once())
    await self.node.sweeping
    self.node.store.sweep.assert_called_once()
    self.assertEqual(self.node.store.sweep.call_args.args[0], {"unused"})

  async def test_cancelled_adapter_waiter_leaves_the_single_gpu_load_for_its_sibling(self):
    started, release = asyncio.Event(), asyncio.Event()

    async def load(ckpt):
      started.set()
      await release.wait()

    model = SimpleNamespace(load=AsyncMock(side_effect=load), close=AsyncMock())
    worker = Worker("s", WorkerSpec(Role.SAMPLER), model)
    ref = ("/tmp/checkpoint", "version")
    first, second = [asyncio.create_task(worker.share(ref, lambda: worker.model.load(ref), Charge())) for _ in range(2)]
    await started.wait()
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    self.assertEqual(worker.gpu_timer.active, 1)
    third = asyncio.create_task(worker.share(ref, lambda: worker.model.load(ref), Charge()))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(second, third)
    model.load.assert_awaited_once()
    self.assertEqual((worker.gpu_timer.active, worker.shared_calls), (0, {}))
    release.clear()
    started.clear()
    last = asyncio.create_task(worker.share(ref, lambda: worker.model.load(ref), Charge()))
    await started.wait()
    last.cancel()
    await asyncio.gather(last, return_exceptions=True)
    self.assertEqual((worker.gpu_timer.active, worker.shared_calls), (0, {}))

  async def test_new_worker_start_waits_for_a_cancelled_start_to_finish_reaping(self):
    entered, reaping, leave = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def resume(gpus):
      nonlocal calls
      calls += 1
      if calls == 1:
        entered.set()
        try:
          await asyncio.Event().wait()
        finally:
          reaping.set()
          await leave.wait()
      self.assertTrue(leave.is_set())

    model = SimpleNamespace(resume=resume, close=AsyncMock())
    worker = self.node.workers["s"] = Worker("s", WorkerSpec(Role.SAMPLER), model)
    first = asyncio.create_task(worker.place((0,)))
    await entered.wait()
    first.cancel()
    await reaping.wait()
    second = asyncio.create_task(worker.place((0,)))
    try:
      await asyncio.sleep(0)
      self.assertFalse(second.done())
      self.assertEqual(calls, 1)
    finally:
      leave.set()
      await asyncio.gather(first, return_exceptions=True)
    await second
    self.assertEqual(calls, 2)

  async def test_gpu_charge_ends_before_durable_stability_upload(self):
    stages = []

    async def sample(job, name):
      stages.append(("gpu", worker.gpu_timer.active))
      return Out([Seq([7], [-0.5], [{7: -0.5}], True)], [])

    def write_blob(data, *, durable):
      stages.append(("blob", worker.gpu_timer.active))
      return "version"

    sampler = Sampler("base", True, engine=Mock(), store=SimpleNamespace(put_blob=write_blob))
    sampler.running = SimpleNamespace(sample=sample)
    worker = Worker("s", WorkerSpec(Role.SAMPLER, lora=True), sampler, resident=(0,))
    cmd = Cmd("s", "1-1", Op.SAMPLE, b'{"prompt":[1],"record_stability_info":true}')
    result = await worker.sample(cmd, sampler.store, None, Charge())
    self.assertTrue(result.ok, result.body)
    self.assertEqual(stages, [("gpu", 1), ("blob", 0)])


class TestEpochFencing(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.path = str(Path(directory.name, "state.db"))
    self.controller = Controller(self.path)

  async def asyncTearDown(self):
    await self.controller.aclose()

  async def test_lost_mutated_worker_fails_its_next_command_without_a_grant(self):
    self.controller.create_run(Run("r", "tiny", 8))
    first = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.assertTrue(
      self.controller.finish(
        "east", "boot", grant.worker, first, Reply(True, "application/json", b"{}"), revision=first
      )
    )
    second = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    plan = await self.controller.take("east", "boot", NodeStatus(1))
    self.assertFalse(plan.grants)
    self.assertFalse((await self.controller.wait_for_reply(second, 0)).ok)
    self.assertEqual(self.controller.record("r").status, RunStatus.LOST)

  async def test_unseen_grant_for_dirty_state_is_failed_after_its_process_disappears(self):
    self.controller.create_run(Run("r", "tiny", 8))
    first = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    [g] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.controller.finish("east", "boot", g.worker, first, Reply(True, "application/json", b"{}"), revision=first)
    second = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    live = NodeStatus(1, workers={g.worker: LocalWorker(current=(0,), loaded={"r": Residency(False)})})
    [next_g] = (await self.controller.take("east", "boot", live)).grants
    self.assertEqual(next_g.work[0].request_id, second)
    # The second grant response was lost. The worker then exits before acknowledging anything.
    plan = await self.controller.take("east", "boot", NodeStatus(1))
    self.assertFalse(plan.grants)
    self.assertFalse((await self.controller.wait_for_reply(second, 0)).ok)
    self.assertEqual(self.controller.record("r").status, RunStatus.LOST)

  async def test_equal_boot_strings_on_different_hosts_survive_replacement_and_restart(self):
    for host in ("east", "west"):
      await self.controller.take(host, "same", NodeStatus(1))
    await self.controller.take("east", "next", NodeStatus(1))
    self.assertEqual(self.controller.live_nodes(), {"east": 1, "west": 1})
    await self.controller.aclose()
    self.controller = Controller(self.path)
    self.assertFalse(self.controller.live_nodes())
    await self.controller.take("west", "same", NodeStatus(1))
    with self.assertRaises(FencedError):
      await self.controller.take("east", "same", NodeStatus(1))
    # A boot without a single request still expires across the controller restart.
    self.controller.nodes["east"].until = 0
    self.controller.maintain()
    with self.assertRaises(FencedError):
      await self.controller.take("east", "next", NodeStatus(1))
    self.assertEqual(self.controller.live_nodes(), {"west": 1})

  async def test_gateway_with_sampler_claims_reconciles_a_durable_boot_change(self):
    self.controller.create_run(Run("s", "tiny", 8, role=Role.SAMPLER))
    req = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    [original] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    other = Controller(self.path)
    try:
      await other.take("node", "new", NodeStatus(1))
      [retry] = (await self.controller.take("node", "new", NodeStatus(1))).grants
      self.assertEqual((retry.work[0].request_id, retry.work[0].attempt), (req, original.work[0].attempt + 1))
      with self.assertRaises(FencedError):
        self.controller.finish("node", "old", original.worker, req, Reply(True, "application/json", b"{}"))
    finally:
      await other.aclose()

  @contextmanager
  def peer_fences_after_validation(self, register=True):
    barrier = threading.Barrier(2, timeout=3)
    validate = self.controller.fence

    def revoke():
      peer = Controller(self.path)
      try:
        barrier.wait()
        peer.expire_node("node", "old")
      finally:
        peer.db.close()

    with ThreadPoolExecutor(1) as threads:
      revoked = threads.submit(revoke)

      def interleave(node, boot, **kwargs):
        previous = validate(node, boot, **kwargs)
        if kwargs.get("register", False) == register:
          barrier.wait()
          revoked.result(timeout=3)
        return previous

      with patch.object(self.controller, "fence", side_effect=interleave):
        yield
      revoked.result(timeout=3)

  async def test_remote_fence_wins_over_a_heartbeat_receipt_waiting_to_commit(self):
    self.controller.create_run(Run("s", "tiny", 8, role=Role.SAMPLER, account="team"))
    req = self.controller.submit_command("s", Op.SAMPLE, b"{}")
    [grant] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    result = Completion(Reply(True, "application/json", b"{}"), Charge(busy_ms=8, gpu_ms=8))
    with self.peer_fences_after_validation(), self.assertRaises(FencedError):
      await self.controller.take("node", "old", NodeStatus(1, completed=((grant.worker, req, result),)))
    self.assertEqual(self.controller.get_run("s")["cmds"], 0)
    self.assertNotIn("team", self.controller.service)
    [retry] = (await self.controller.take("node", "new", NodeStatus(1))).grants
    self.assertEqual((retry.work[0].request_id, retry.work[0].attempt), (req, 1))

  async def test_remote_fence_prevents_a_stale_drain_from_reclaiming_local_requests(self):
    req = self.controller.submit_command(Run("s", "tiny", 8, role=Role.SAMPLER), Op.SAMPLE, b"{}")
    [grant] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    with self.peer_fences_after_validation(), self.assertRaises(FencedError):
      await self.controller.take("node", "old", NodeStatus(0, draining=True))
    sample = self.controller.queue.get(req)
    self.assertEqual((sample.owner, sample.attempt), ((grant.worker, "node", "old"), 0))
    self.assertFalse(self.controller.nodes["node"].status.draining)

  async def test_wake_from_long_poll_rechecks_the_epoch_when_it_can_issue_a_grant(self):
    await self.controller.take("node", "old", NodeStatus(1))
    waiting = asyncio.create_task(self.controller.take("node", "old", NodeStatus(1), wait_ms=1000))
    while None not in self.controller.waiters:
      await asyncio.sleep(0)
    with self.peer_fences_after_validation(register=False), self.assertRaises(FencedError):
      req = self.controller.submit_command(Run("run", "tiny", 8), Op.OPTIM_STEP, {})
      await asyncio.wait_for(waiting, 4)
    self.assertIsNone(self.controller.queue.get(req).owner)

  async def test_failed_sampler_receipt_commit_keeps_its_claim_and_prior_committed_receipt(self):
    self.controller.create_run(Run("s", "tiny", 8, role=Role.SAMPLER, account="team"))
    requests = [self.controller.submit_command("s", Op.SAMPLE, b"{}") for _ in range(2)]
    [grant] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    self.controller.db.executescript("""
      PRAGMA foreign_keys=ON;
      CREATE TABLE valid(k PRIMARY KEY);
      CREATE TABLE blocked(k REFERENCES valid(k) DEFERRABLE INITIALLY DEFERRED);
      CREATE TEMP TRIGGER delay_failure AFTER UPDATE OF service ON accounts WHEN new.service>8
        BEGIN INSERT INTO blocked VALUES(1); END;
    """)
    reply = Reply(True, "application/json", b"{}")
    receipt = Completion(reply, Charge(busy_ms=8, gpu_ms=8))
    report = NodeStatus(1, completed=tuple((grant.worker, req, receipt) for req in requests))
    with self.assertRaises(sqlite3.IntegrityError):
      await self.controller.take("node", "old", report)
    self.assertEqual(self.controller.service["team"], 8)
    self.assertEqual(self.controller.get_run("s")["cmds"], 1)
    self.assertEqual(await self.controller.wait_for_reply(requests[0], 0), reply)
    self.assertIsNone(await self.controller.wait_for_reply(requests[1], 0))
    self.assertIsNotNone(self.controller.queue.get(requests[1]).owner)
    self.controller.db.sql("DROP TRIGGER delay_failure")
    await self.controller.take("node", "old", report)
    self.assertEqual(self.controller.service["team"], 16)
    self.assertEqual(self.controller.get_run("s")["cmds"], 2)
    self.assertEqual(await self.controller.wait_for_reply(requests[1], 0), reply)

  async def test_rejected_boot_replacement_keeps_the_prior_inventory_and_claims(self):
    req = self.controller.submit_command(Run("s", "tiny", 8, role=Role.SAMPLER), Op.SAMPLE, {})
    [grant] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    self.controller.db.sql(
      "CREATE TEMP TRIGGER reject_boot BEFORE INSERT ON live_nodes BEGIN SELECT RAISE(ABORT,'failed'); END"
    )
    with self.assertRaises(sqlite3.IntegrityError):
      await self.controller.take("node", "new", NodeStatus(1))

    self.assertEqual(self.controller.live_nodes(), {"node": 1})
    [replay] = (await self.controller.take("node", "old", NodeStatus(1))).grants
    self.assertEqual(replay, grant)
    self.assertEqual(self.controller.queue.get(req).attempt, 0)

  async def test_fence_and_trainer_cleanup_rollback_together(self):
    self.controller.create_run(Run("r", "tiny", 8))
    req = self.controller.submit_command("r", Op.OPTIM_STEP, b"{}")
    [grant] = (await self.controller.take("east", "boot", NodeStatus(1))).grants
    self.controller.db.execute("""CREATE TRIGGER fail_release BEFORE DELETE ON commands
      BEGIN SELECT RAISE(ABORT, 'write failed'); END""")
    with self.assertRaises(sqlite3.IntegrityError):
      self.controller.expire_node("east", "boot")
    self.assertIn("east", self.controller.nodes)
    self.assertEqual(dict(self.controller.db.sql("SELECT id,boot FROM live_nodes")), {"east": "boot"})
    self.assertFalse(self.controller.db.one("SELECT 1 FROM fenced"))
    self.assertIsNone(self.controller.queue.read_reply(req, False, 1))
    self.assertEqual(self.controller.queue.get(req).owner, (grant.worker, "east", "boot"))
    self.controller.db.execute("DROP TRIGGER fail_release")
    self.controller.expire_node("east", "boot")
    self.assertFalse((await self.controller.wait_for_reply(req, 0)).ok)
