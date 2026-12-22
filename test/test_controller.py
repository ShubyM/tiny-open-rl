import asyncio
import json
import tempfile
import time
import unittest
from unittest import mock

from test.helpers import ControllerTest, new_id, serve_control
from tinyrl.control.controller import Controller
from tinyrl.control.samples import QueueFullError, RequestGoneError
from tinyrl.node import ControlClient
from tinyrl.types import (
  Charge,
  Checkpoint,
  Ev,
  FencedError,
  LocalWorker,
  NodeStatus,
  Op,
  Reply,
  Residency,
  Role,
  Run,
  RunStatus,
)


def ok(**body) -> Reply:
  return Reply(True, "application/json", json.dumps(body).encode())


class TestController(ControllerTest):
  def new_run(self, session: str = "", role: Role = Role.TRAINER, account: str = "") -> str:
    run_id = new_id()
    self.controller.create_run(Run(id=run_id, base="base", rank=8, session=session, role=role, account=account))
    return run_id

  async def take_one(self, node: str = "n1", boot: str = "b1", gpus: int = 1):
    plan = await self.controller.take(node, boot, NodeStatus(gpus))
    [grant] = [g for g in plan.grants if g.work]
    [work] = grant.work
    return grant.worker, work

  async def test_a_command_goes_through_take_and_finish_and_its_reply_comes_back(self):
    run_id = self.new_run(account="alice")
    request_id = self.controller.submit_command(run_id, Op.OPTIM_STEP, b'{"lr": 1}', cost=42)

    wid, w = await self.take_one()
    cmd = w
    self.assertEqual(
      (cmd.run, cmd.op, cmd.body, cmd.request_id, cmd.cost), (run_id, Op.OPTIM_STEP, b'{"lr": 1}', request_id, 42)
    )
    self.assertIsNone(await self.controller.wait_for_reply(request_id, 0))

    charge = Charge(started_ms=int(cmd.entry_id.split("-")[0]) + 12, busy_ms=50, gpu_ms=100.5)
    self.assertTrue(
      self.controller.finish("n1", "b1", wid, request_id, ok(type="optim_step"), charge, revision=request_id)
    )
    self.assertEqual(await self.controller.wait_for_reply(request_id, 0), ok(type="optim_step"))

    # Repeated finish is idempotent and does not double-charge.
    self.assertFalse(
      self.controller.finish("n1", "b1", wid, request_id, ok(type="optim_step"), charge, revision=request_id)
    )

    run = self.controller.get_run(run_id)
    self.assertEqual(
      (run["base"], run["rank"], run["steps"], run["tokens"], run["status"]), ("base", 8, 1, 42, RunStatus.LIVE)
    )
    self.assertEqual((run["wait_ms"], run["busy_ms"]), (12, 50))
    self.assertEqual(self.controller.service["alice"], 100.5)

  async def test_a_reply_wakes_every_waiter_and_reading_it_never_consumes_it(self):
    run_id = self.new_run()
    request_id = self.controller.submit_command(run_id, Op.OPTIM_STEP, b"")
    wid, _ = await self.take_one()

    waiters = [asyncio.create_task(self.controller.wait_for_reply(request_id, 5)) for _ in range(3)]
    await asyncio.sleep(0.05)
    start = time.perf_counter()
    self.controller.finish("n1", "b1", wid, request_id, ok(n=1))

    self.assertEqual(await asyncio.gather(*waiters), [ok(n=1)] * 3)
    self.assertLess(time.perf_counter() - start, 0.5)
    self.assertEqual(await self.controller.wait_for_reply(request_id, 0), ok(n=1))

  async def test_hundreds_of_requests_wait_for_replies_at_once(self):
    got = await asyncio.gather(*[self.controller.wait_for_reply(f"req-{i}", 0.2) for i in range(300)])
    self.assertEqual(got, [None] * 300)

  async def test_waiting_for_a_reply_outlasts_a_delay(self):
    run_id = self.new_run()
    request_id = self.controller.submit_command(run_id, Op.OPTIM_STEP, b"")
    wid, _ = await self.take_one()

    async def answer_late():
      await asyncio.sleep(0.2)
      self.controller.finish("n1", "b1", wid, request_id, ok(n=1))

    answering = asyncio.create_task(answer_late())
    self.assertEqual(await self.controller.wait_for_reply(request_id, 10), ok(n=1))
    await answering

  async def test_a_retried_call_is_queued_once(self):
    run_id = self.new_run()
    first = self.controller.submit_command(run_id, Op.OPTIM_STEP, b"", seq_id=5)
    self.assertEqual(self.controller.submit_command(run_id, Op.OPTIM_STEP, b"", seq_id=5), first)
    self.assertNotEqual(self.controller.submit_command(run_id, Op.OPTIM_STEP, b"", seq_id=6), first)
    self.assertEqual(self.controller.queued_and_in_flight(run_id)["queued"], 2)

  async def test_a_retry_after_its_run_was_deleted_gets_the_first_request_id(self):
    run_id = self.new_run()
    first = self.controller.submit_command(run_id, Op.DELETE_MODEL, b"", seq_id=3)
    self.controller.delete_run(run_id)
    self.assertEqual(self.controller.submit_command(run_id, Op.DELETE_MODEL, b"", seq_id=3), first)
    self.assertIsNone(self.controller.submit_command(run_id, Op.DELETE_MODEL, b"", seq_id=4))

  async def test_unknown_and_deleted_runs_take_no_work(self):
    self.assertIsNone(self.controller.submit_command(new_id(), Op.OPTIM_STEP, b""))
    run_id = self.new_run()
    self.controller.delete_run(run_id)
    self.assertIsNone(self.controller.submit_command(run_id, Op.OPTIM_STEP, b""))
    self.assertEqual(self.controller.queued_and_in_flight(run_id), {"live": False})
    self.assertEqual(list(self.controller.db.sql("SELECT id FROM commands WHERE run_id=?", (run_id,))), [])

  async def test_delete_removes_owned_checkpoints_and_keeps_saved_weights(self):
    run = self.new_run()
    owned, saved = [f"tinker://{run}/{path}" for path in ("sampler_weights/session", "weights/save")]
    for uri in (owned, saved):
      self.seed_checkpoint(uri, 1, ttl=60, owned=uri == owned)
    request = self.controller.submit_command(run, Op.DELETE_MODEL, b"{}")
    wid, _ = await self.take_one()
    self.controller.finish("n1", "b1", wid, request, ok())
    self.assertEqual(await self.controller.wait_for_reply(request, 5), ok())
    self.assertEqual(list(self.controller.db.sql("SELECT id FROM commands WHERE run_id=?", (run,))), [])
    self.assertIsNone(self.controller.get_run(run).get("snapshot"))
    self.assertIsNone(self.controller.get_run(run).get("owner"))
    self.assertNotIn(run, self.controller.state().runs)
    self.assertIsNone(self.controller.db.get_checkpoint(owned))
    self.assertIsNotNone(self.controller.db.get_checkpoint(saved))

  async def test_lost_take_reply_redelivers_same_command_unless_held(self):
    run_id = self.new_run()
    request_ids = [self.controller.submit_command(run_id, Op.OPTIM_STEP, b"") for _ in range(3)]
    self.assertEqual(self.controller.queued_and_in_flight(run_id), {"live": True, "queued": 3, "in_flight": []})

    wid, w1 = await self.take_one()
    _, w1_retry = await self.take_one()
    self.assertEqual(w1, w1_retry)
    running = NodeStatus(1, workers={wid: LocalWorker(current=(0,), holding=(w1.request_id,))})
    held = await self.controller.take("n1", "b1", running)
    self.assertFalse(any(g.work for g in held.grants))
    queue = self.controller.queued_and_in_flight(run_id)
    self.assertEqual(queue["queued"], 2)
    self.assertEqual([c["request_id"] for c in queue["in_flight"]], [request_ids[0]])

    self.assertTrue(self.controller.finish("n1", "b1", wid, w1.request_id, ok(), revision=w1.request_id))
    ready = NodeStatus(1, workers={wid: LocalWorker(current=(0,), loaded={run_id: Residency(False)})})
    [next_grant] = (await self.controller.take("n1", "b1", ready)).grants
    self.assertEqual(next_grant.work[0].request_id, request_ids[1])

  async def test_take_recomputes_placement_only_when_its_inputs_changed(self):
    with (
      mock.patch("tinyrl.control.controller.TICK_MS", 10**9),
      mock.patch.object(self.controller, "reconcile", wraps=self.controller.reconcile) as plan,
    ):
      run_id = self.new_run()
      await self.controller.take("n1", "b1", NodeStatus(1))
      self.controller.submit_command(run_id, Op.OPTIM_STEP, b"")
      await self.controller.take("n1", "b1", NodeStatus(1))
      self.assertEqual(plan.call_count, 1)
      self.new_run()
      await self.controller.take("n1", "b1", NodeStatus(1))
      self.assertEqual(plan.call_count, 2)

  async def test_expired_dedupe_keys_are_swept_less_often_than_the_tick(self):
    self.controller.maintain()
    with self.controller.db:
      self.controller.db.sql("INSERT INTO dedup VALUES(?,?,?,?)", ("run", 1, "run/1-1", 0.0))
    self.controller.maintain()
    self.assertEqual([tuple(r) for r in self.controller.db.sql("SELECT run_id,seq_id FROM dedup")], [("run", 1)])
    self.controller.gc_due = 0.0
    self.controller.maintain()
    self.assertFalse(list(self.controller.db.sql("SELECT req_id FROM dedup")))

  async def test_gc_prunes_reused_sample_dedup_keys_and_expired_session_custom_losses(self):
    sid = self.new_run(role=Role.SAMPLER)
    session = self.controller.samplers[sid]
    session.seen[1] = ("old-1", 0.0)
    session.seen[2] = ("old-2", 0.0)
    refreshed = self.controller.submit_command(sid, Op.SAMPLE, b"{}", seq_id=1)

    spec = {
      "inputs": [{"name": "logprobs", "rank": 1}],
      "graph": {"format": 1, "nodes": [{"op": "output", "target": "output", "name": "o"}]},
    }
    self.controller.db.heartbeat_session("expired")
    self.controller.db.sql("UPDATE sessions SET active=0,seen=0 WHERE id='expired'")
    self.controller.db.heartbeat_session("live")
    _, gone = self.controller.create_custom_loss("expired", 1, spec)
    _, kept = self.controller.create_custom_loss("live", 1, spec)
    _, standalone = self.controller.create_custom_loss("unregistered", 1, spec)

    self.controller.gc_due = 0.0
    self.controller.maintain()
    self.assertEqual(list(session.seen), [1])
    self.assertEqual(session.seen[1][0], refreshed)
    self.assertIsNone(self.controller.custom_loss_owner(gone))
    self.assertEqual(self.controller.custom_loss_owner(kept).session_id, "live")
    self.assertEqual(self.controller.custom_loss_owner(standalone).session_id, "unregistered")

  async def test_state_prunes_deleted_runs_and_late_finish_is_ignored(self):
    run_id = self.new_run()
    req = self.controller.submit_command(run_id, Op.FORWARD_BACKWARD, b"")
    wid, _ = await self.take_one()
    self.controller.delete_run(run_id)
    st = self.controller.state()
    self.assertNotIn(run_id, st.home)
    self.assertNotIn(wid, st.home.values())
    self.assertFalse((await self.controller.wait_for_reply(req, 0)).ok)
    self.assertFalse(self.controller.finish("n1", "b1", wid, req, ok(), revision=req))

  async def test_sample_finish_ignores_trainer_checkpoint_effects(self):
    sid = self.new_run(role=Role.SAMPLER)
    req = self.controller.submit_command(sid, Op.SAMPLE, b"{}")
    wid, _ = await self.take_one()
    saved = Checkpoint(f"tinker://{sid}/weights/bad", "v1", 1, 1.0)
    self.controller.finish("n1", "b1", wid, req, ok(), checkpoint=saved)
    self.assertFalse(self.controller.db.in_transaction)
    self.assertIsNone(self.controller.db.get_checkpoint(saved.uri))

  async def test_reaped_boot_id_is_fenced_and_gets_reset_without_overwriting_checkpoint(self):
    run = self.new_run()
    first = self.controller.submit_command(run, Op.SAVE_WEIGHTS, b"{}")
    w1, _ = await self.take_one("n1", "b1", 1)

    self.controller.nodes["n1"].until = 0.0
    self.controller.maintain()
    failed = await self.controller.wait_for_reply(first, 0)
    self.assertFalse(failed.ok)
    self.assertIn("save_weights", json.loads(failed.body)["error"])
    self.assertEqual(self.controller.get_run(run)["failed"], 1)

    second = self.controller.submit_command(run, Op.SAVE_WEIGHTS, b"{}")
    w2, item2 = await self.take_one("n2", "b2", 1)
    self.assertEqual(item2.request_id, second)
    uri = f"tinker://{run}/weights/step"
    self.controller.finish("n2", "b2", w2, second, ok(), checkpoint=Checkpoint(uri, "new", 20, 1.0))

    stale = Checkpoint(uri, "old", 10, 1.0, expires_at=61.0)
    with self.assertRaises(FencedError):
      self.controller.finish("n1", "b1", w1, first, ok(), checkpoint=stale)
    self.assertEqual(await self.controller.wait_for_reply(first, 0), failed)
    self.assertEqual(self.controller.db.get_checkpoint(uri).version, "new")
    self.assertIsNone(self.controller.db.get_checkpoint(uri).expires_at)

    await self.controller.take("n1", "replacement", NodeStatus(1))
    with self.assertRaises(FencedError):
      await self.controller.take("n1", "b1", NodeStatus(1))
    self.assertEqual(self.controller.live_nodes().get("n1"), 1)
    await self.controller.take("n1", "replacement", NodeStatus(1))

  async def test_node_churn_cannot_reauthorize_an_old_heartbeat(self):
    await self.controller.take("node", "old", NodeStatus(1))
    run = self.new_run()
    request = self.controller.submit_command(run, Op.CREATE_MODEL, b"{}")
    worker, _ = await self.take_one("node", "current", 1)
    self.controller.finish("node", "current", worker, request, ok(), revision=request)
    for generation in range(1026):
      await self.controller.take("another-node", str(generation), NodeStatus(0))

    with self.assertRaises(FencedError):
      await self.controller.take("node", "old", NodeStatus(1))
    self.assertEqual(self.controller.get_run(run)["owner"], [worker, "node", "current"])

  async def test_delayed_recovery_cannot_supersede_newer_incarnations_or_another_daemon(self):
    status = NodeStatus(1)
    await self.controller.take("host", "daemon-a/126", status)
    with self.assertRaises(FencedError):
      await self.controller.take("host", "daemon-a", status)
    # These valid resets were delayed without ever reaching the gateway.
    for epoch in range(1, 126):
      with self.assertRaises(FencedError):
        await self.controller.take("host", f"daemon-a/{epoch}", status)
    await self.controller.take("host", "daemon-b", status)
    with self.assertRaises(FencedError):
      await self.controller.take("host", "daemon-a", status)
    for epoch in range(126, 300):
      with self.assertRaises(FencedError):
        await self.controller.take("host", f"daemon-a/{epoch}", status)
    self.assertEqual(self.controller.nodes["host"].boot_id, "daemon-b")

  async def test_detach_saves_parked_snapshot_and_mutating_step_clears_it(self):
    run_id = self.new_run()
    req1 = self.controller.submit_command(run_id, Op.OPTIM_STEP, b"{}")
    w1, _ = await self.take_one("n1", "b1", 1)
    self.controller.finish("n1", "b1", w1, req1, ok(), revision=req1)

    plan = await self.controller.take("n1", "b1", NodeStatus(1, draining=True, workers={w1: LocalWorker()}))
    self.assertFalse(plan.grants)
    snap_ver = "a" * 32
    self.assertTrue(self.controller.detach("n1", "b1", w1, run_id, snapshot=snap_ver, revision=req1))
    info = self.controller.get_run(run_id)
    self.assertIsNone(info.get("owner"))
    self.assertEqual(info["snapshot"], snap_ver)
    self.assertEqual(info["status"], RunStatus.SAVED)
    self.assertIn(snap_ver, self.controller.live_versions())
    self.assertEqual(
      list(self.controller.db.checkpoint_rows(run_id)), []
    )  # parked snapshots stay out of user checkpoints

    # Read-only SAVE_WEIGHTS on n2 keeps parked snap; mutating OPTIM_STEP clears it.
    req2 = self.controller.submit_command(run_id, Op.SAVE_WEIGHTS, b"{}")
    w2, ro = await self.take_one("n2", "b2", 1)
    self.assertEqual(ro.snapshot, snap_ver)
    self.controller.finish("n2", "b2", w2, req2, ok(), revision=None)
    self.assertIn(snap_ver, self.controller.live_versions())

    req3 = self.controller.submit_command(run_id, Op.OPTIM_STEP, b"{}")
    w3, mut = await self.take_one("n2", "b2")
    self.assertEqual(mut.snapshot, snap_ver)
    self.assertTrue(self.controller.finish("n2", "b2", w3, req3, ok(), revision=req3))
    self.assertIsNone(self.controller.get_run(run_id).get("snapshot"))
    self.assertNotIn(snap_ver, self.controller.live_versions())

  async def test_competing_sampler_replicas_answer_and_charge_exactly_once(self):
    sid = self.new_run(role=Role.SAMPLER, account="bob")
    req = self.controller.submit_command(sid, Op.SAMPLE, b"{}", cost=100)
    wid, _ = await self.take_one("n1", "b1", 1)
    # A competing replica that did not claim `req` cannot answer or bill it.
    self.assertFalse(self.controller.finish("n1", "b1", "other", req, ok(replica=-1), Charge(busy_ms=99, gpu_ms=99)))
    results = [
      self.controller.finish("n1", "b1", wid, req, ok(replica=i), Charge(busy_ms=40, gpu_ms=40.5 + i)) for i in range(5)
    ]
    self.assertEqual(sum(results), 1)
    winner = results.index(True)
    self.assertEqual(await self.controller.wait_for_reply(req, 0), ok(replica=winner))
    run = self.controller.get_run(sid)
    self.assertEqual((run["cmds"], run["tokens"]), (1, 100))
    service = self.controller.service["bob"]
    self.assertEqual(service, 40.5 + winner)

    self.controller.queue.sample_replies.discard((req,))
    self.assertFalse(self.controller.finish("n1", "b1", wid, req, ok(late=True), Charge(busy_ms=100, gpu_ms=100)))
    with self.assertRaises(RequestGoneError):
      await self.controller.wait_for_reply(req, 0)
    self.assertEqual(self.controller.get_run(sid), run)
    self.assertEqual(self.controller.service["bob"], service)

  async def test_sampling_backpressure_and_unknown_promise_raise_typed_errors(self):
    sid = self.new_run(role=Role.SAMPLER)
    with mock.patch("tinyrl.control.samples.SAMPLE_QUEUE_BYTES", 16):
      self.controller.submit_command(sid, Op.SAMPLE, b"0123456789")
      with self.assertRaises(QueueFullError):
        self.controller.submit_command(sid, Op.SAMPLE, b"0123456789")
    with self.assertRaises(RequestGoneError):
      await self.controller.wait_for_reply("samp-missing/1-1", 0)

  async def test_a_sample_in_flight_is_reclaimed_only_from_a_dead_node(self):
    session = self.new_run(role=Role.SAMPLER)
    requests = [self.controller.submit_command(session, Op.SAMPLE, b"{}") for _ in range(2)]
    [a1] = (await self.controller.take("n1", "b1", NodeStatus(1))).grants
    t1 = a1.work
    self.assertEqual([w.request_id for w in t1], requests)
    plan = await self.controller.take("n2", "b2", NodeStatus(1))
    self.assertFalse(any(g.work for g in plan.grants))
    self.controller.nodes["n1"].until = 0.0
    [a2] = (await self.controller.take("n2", "b2", NodeStatus(1))).grants
    t2 = a2.work
    self.assertEqual([w.request_id for w in t2], requests)

  async def test_a_dead_node_daemon_stops_counting(self):
    await self.controller.take("node-a", "ba", NodeStatus(2))
    await self.controller.take("node-b", "bb", NodeStatus(8))
    self.controller.nodes["node-b"].until = 0.0
    self.assertEqual(self.controller.live_nodes(), {"node-a": 2})

  async def test_sessions(self):
    self.controller.db.heartbeat_session("s")
    run_id = self.new_run(session="s")
    session = self.controller.get_session("s")
    self.assertTrue(session["live"])
    self.assertEqual(session["runs"], [run_id])
    self.assertIsNone(self.controller.get_session("nope"))

  async def test_a_session_is_ended_again_until_its_training_runs_are_gone(self):
    self.controller.db.heartbeat_session("s")
    run_id = self.new_run(session="s")
    self.controller.end_session("s")
    self.assertEqual(self.controller.queued_and_in_flight(run_id)["queued"], 1)
    self.assertTrue(self.controller.get_session("s")["active"])
    with self.controller.db:
      self.controller.db.sql("DELETE FROM commands WHERE run_id=?", (run_id,))
    self.controller.end_session("s")
    self.assertEqual(self.controller.queued_and_in_flight(run_id)["queued"], 1)
    self.controller.delete_run(run_id)
    self.controller.end_session("s")
    self.assertFalse(self.controller.get_session("s")["active"])

  async def test_a_deleted_run_does_not_hide_another_runs_command(self):
    run_id, gone = self.new_run(role=Role.SAMPLER), self.new_run(role=Role.SAMPLER)
    request = self.controller.submit_command(run_id, Op.SAMPLE, b"{}")
    self.controller.delete_run(gone)
    _, w = await self.take_one()
    self.assertEqual((w.run, w.request_id), (run_id, request))

  async def test_deleting_run_with_inflight_cmd_keeps_sibling_lora_run_live(self):
    keep, drop = self.new_run(), self.new_run()
    r1 = self.controller.submit_command(keep, Op.OPTIM_STEP, b"{}")
    wid, _ = await self.take_one("n1", "b1", 1)
    self.controller.finish("n1", "b1", wid, r1, ok(), revision=r1)
    self.assertEqual(self.controller.get_run(keep)["status"], RunStatus.LIVE)
    self.controller.submit_command(drop, Op.FORWARD_BACKWARD, b"{}")
    resident = LocalWorker(current=(0,), loaded={keep: Residency(False)})
    plan = await self.controller.take("n1", "b1", NodeStatus(1, workers={wid: resident}))
    [taken] = next(g.work for g in plan.grants if g.worker == wid)
    self.assertEqual(taken.run, drop)
    self.controller.delete_run(drop)
    self.assertEqual(self.controller.get_run(keep)["status"], RunStatus.LIVE)
    self.assertEqual(self.controller.get_run(keep)["owner"], [wid, "n1", "b1"])

  async def test_unstaged_samples_wait_while_base_samples_can_run(self):
    base_sid = self.new_run(role=Role.SAMPLER)
    ckpt_uri = "tinker://tr/sampler_weights/s1"
    self.seed_checkpoint(ckpt_uri, 1, version="badver")
    lora_sid = f"samp-{new_id()}"
    self.controller.create_run(Run(lora_sid, "base", 1, model_path=ckpt_uri, role=Role.SAMPLER))
    base_req = self.controller.submit_command(base_sid, Op.SAMPLE, b"{}")
    r1 = self.controller.submit_command(lora_sid, Op.SAMPLE, b"{}")
    r2 = self.controller.submit_command(lora_sid, Op.SAMPLE, b"{}")
    plan = await self.controller.take("n1", "b1", NodeStatus(1))
    self.assertIn("badver", plan.stage)
    [g] = [g for g in plan.grants if g.work]
    self.assertEqual([w.request_id for w in g.work], [base_req])
    self.controller.finish("n1", "b1", g.worker, base_req, ok())
    for req in (r1, r2):
      self.assertIsNone(await self.controller.wait_for_reply(req, 0))
    plan = await self.controller.take("n1", "b1", NodeStatus(1, staged=("badver",)))
    self.assertEqual([w.request_id for g in plan.grants for w in g.work], [r1, r2])

  async def test_sampler_billing_persists_across_maintain_and_reopen(self):
    self.controller.maintain()  # seed meta["service"]
    sid = self.new_run(role=Role.SAMPLER, account="carol")
    req = self.controller.submit_command(sid, Op.SAMPLE, b"{}")
    wid, _ = await self.take_one("n1", "b1", 1)
    self.controller.finish("n1", "b1", wid, req, ok(), Charge(busy_ms=10, gpu_ms=77.5))
    self.controller.maintain()
    reopened = Controller(self.db_path)
    try:
      self.assertEqual(reopened.service["carol"], 77.5)
    finally:
      await reopened.aclose()

  async def test_db_table_rolls_back_in_memory_mutations_on_error(self):
    with self.controller.db:
      self.controller.db.sql("INSERT INTO accounts(id,service) VALUES('k',5)")
    with self.assertRaises(RuntimeError), self.controller.db:
      self.controller.db.sql("UPDATE accounts SET service=9 WHERE id='k'")
      self.controller.db.sql("INSERT INTO accounts(id) VALUES('new')")
      raise RuntimeError("abort")
    self.assertEqual(self.controller.service["k"], 5)
    self.assertNotIn("new", self.controller.service)

  async def test_sample_reply_lru_evicts_read_replies_before_unread(self):
    sid = self.new_run(role=Role.SAMPLER)
    reqs = [self.controller.submit_command(sid, Op.SAMPLE, b"{}") for i in range(3)]
    [a] = (await self.controller.take("n1", "b1", NodeStatus(1))).grants
    self.assertEqual([w.request_id for w in a.work], reqs)
    big = Reply(True, "application/json", b"x" * 60)
    with mock.patch("tinyrl.control.samples.SAMPLE_REPLY_BYTES", 120):
      self.controller.finish("n1", "b1", a.worker, reqs[0], big)
      self.controller.finish("n1", "b1", a.worker, reqs[1], big)
      # Read reqs[1] (newer), leaving reqs[0] unread; completing reqs[2] must evict reqs[1], not unread reqs[0].
      self.assertEqual(await self.controller.wait_for_reply(reqs[1], 0), big)
      self.controller.finish("n1", "b1", a.worker, reqs[2], big)
      self.assertEqual(await self.controller.wait_for_reply(reqs[0], 0), big)
      self.assertEqual(await self.controller.wait_for_reply(reqs[2], 0), big)
      with self.assertRaises(RequestGoneError):
        await self.controller.wait_for_reply(reqs[1], 0)


class TestControlRestart(unittest.IsolatedAsyncioTestCase):
  async def test_a_node_that_never_returns_after_a_restart_is_lost_once(self):
    with tempfile.TemporaryDirectory() as tmp:
      controller = Controller(f"{tmp}/tinyrl.db")
      for name in ("a", "b"):
        controller.create_run(Run(name, f"base-{name}", 0))
        controller.submit_command(name, Op.OPTIM_STEP, b"")
      plan = await controller.take("n1", "b1", NodeStatus(2))
      self.assertEqual(sum(len(g.work) for g in plan.grants), 2)
      await controller.aclose()
      with mock.patch("tinyrl.control.controller.LEASE_MS", 0):
        controller = Controller(f"{tmp}/tinyrl.db")
      controller.maintain()
      self.assertEqual([e.kind for e in controller.read_events()].count(Ev.NODE_LOST), 1)
      await controller.aclose()
      # Reaped boot_id stays fenced even across another controller restart.
      controller = Controller(f"{tmp}/tinyrl.db")
      with self.assertRaises(FencedError):
        await controller.take("n1", "b1", NodeStatus(2))
      await controller.aclose()

  async def test_rpc_client_survives_control_server_restart_and_preserves_durable_state(self):
    with tempfile.TemporaryDirectory() as tmp:
      db_path = f"{tmp}/tinyrl.db"
      controller = Controller(db_path)
      runner, url = await serve_control(controller, host="127.0.0.1", port=0)
      port = int(url.rsplit(":", 1)[1])
      client = ControlClient(url)
      try:
        controller.db.heartbeat_session("s1", {"sdk": "0.39"})
        controller.create_run(Run("tr-1", "base", 4, session="s1", account="alice"))
        req = controller.submit_command("tr-1", Op.SAVE_WEIGHTS, b"\x00\xff", cost=5)
        [a] = (await client.take("node-a", "boot-a", NodeStatus(1))).grants
        [w] = a.work
        self.assertEqual(a.gpus, (0,))
        self.assertEqual(w.body, b"\x00\xff")
        ckpt = Checkpoint("tinker://tr-1/weights/v1", "ver1", 99, 1.0)

        await runner.cleanup()
        await controller.aclose()
        controller = Controller(db_path)
        runner, _ = await serve_control(controller, host="127.0.0.1", port=port)

        replay = await client.take("node-a", "boot-a", NodeStatus(1))
        self.assertEqual(replay.grants, [a])
        running = LocalWorker(current=a.gpus, holding=(req,))
        observed = await client.take("node-a", "boot-a", NodeStatus(1, workers={a.worker: running}))
        self.assertFalse(any(g.work for g in observed.grants))
        from tinyrl.types import Completion

        completed = Completion(ok(done=1), None, 0, residency=Residency(revision=req), checkpoint=ckpt)
        status = NodeStatus(1, workers={a.worker: LocalWorker(current=a.gpus)}, completed=((a.worker, req, completed),))
        await client.take("node-a", "boot-a", status)
        self.assertEqual(await controller.wait_for_reply(req, 0), ok(done=1))
        self.assertEqual(controller.get_session("s1")["metadata"], {"sdk": "0.39"})
        self.assertEqual(controller.db.get_checkpoint("tinker://tr-1/weights/v1").version, "ver1")
        with self.assertRaises(RequestGoneError):
          await controller.wait_for_reply("samp-lost/1-1", 0)
      finally:
        await client.aclose()
        await runner.cleanup()
        await controller.aclose()

  async def test_reopen_redelivers_exact_trainer_claim_and_preserves_drain_ownership(self):
    from test.execution import TestNode
    from tinyrl.storage.store import Store

    with tempfile.TemporaryDirectory() as tmp:
      db_path = f"{tmp}/tinyrl.db"
      store = Store(root=f"{tmp}/ckpt")
      controller = Controller(db_path)
      node = TestNode(controller, gpus=1, node="n1", store=store)
      try:
        rid = new_id()
        controller.create_run(Run(rid, "tiny", 4, account="alice"))
        controller.submit_command(rid, Op.CREATE_MODEL, b'{"base_model":"tiny","rank":4,"lora":{}}')
        await node.drain(rid)
        [worker] = node.workers
        self.assertEqual(node.workers[worker].resident, (0,))

        # Reopen SQLite: node keeps local GPU residency & dirty state; sampler parks trainer cleanly without overlap.
        await controller.aclose()
        controller = Controller(db_path)
        node.control = controller
        controller.create_run(Run("samp-1", "other", 4, role=Role.SAMPLER, account="bob"))
        sreq = controller.submit_command(
          "samp-1",
          Op.SAMPLE,
          b'{"prompt":[1],"num_samples":1,"max_tokens":2,"temperature":1,"top_k":-1,"top_p":1,"seed":0,"stop":null,"prompt_logprobs":false,"prompt_logprobs_last_n":null,"topk_prompt":0,"topk_sample":0}',
        )
        await node.drain("samp-1")
        self.assertTrue((await controller.wait_for_reply(sreq, 1)).ok)
        self.assertEqual(node.workers[worker].resident, ())

        # Draining the node after controller restart snapshots the dirty trainer and publishes `snap`.
        node.begin_drain()
        async with asyncio.timeout(5):
          while node.workers or node.busy():
            await node.tick()
            await asyncio.sleep(0.005)
        info = controller.get_run(rid)
        self.assertIsNone(info.get("owner"))
        self.assertEqual(info["status"], RunStatus.SAVED)
        self.assertIsNotNone(info.get("snapshot"))
      finally:
        await node.aclose()
        await controller.aclose()


if __name__ == "__main__":
  unittest.main()
