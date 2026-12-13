import unittest
from dataclasses import replace
from unittest.mock import patch

from tinyrl.control.controller import Controller
from tinyrl.control.scheduler import Allocator
from tinyrl.types import (
  Checkpoint,
  Completion,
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
  entry_sort_key,
)


class TestDirectScheduler(unittest.IsolatedAsyncioTestCase):
  async def test_custom_fifo_policy_produces_real_training_and_sampling_grants(self):
    def fifo(controller, node):
      if not controller.nodes[node].status.gpus or any(controller.queue.owned()):
        return NodePlan()
      call = min(
        controller.queue.ready_heads(),
        key=lambda c: entry_sort_key(c.entry_id),
        default=None,
      )
      if not call:
        return NodePlan()
      owner = ("custom-worker", node, controller.nodes[node].boot_id)
      run = controller.model(call.run)
      work = [item] if (item := controller.claim(call, owner, (0,))) else []
      return NodePlan([Grant(owner[0], run.spec, (0,), tuple(work))])

    controller = Controller(":memory:", scheduler=fifo)
    self.addAsyncCleanup(controller.aclose)
    controller.create_run(Run("trainer", "base", 4))
    controller.create_run(Run("sampler", "base", 4, role=Role.SAMPLER))
    training = controller.submit_command("trainer", Op.OPTIM_STEP, b"{}")
    sample = controller.submit_command("sampler", Op.SAMPLE, b"{}")
    status = NodeStatus(1)
    for request in (training, sample):
      [grant] = (await controller.take("node", "boot", status)).grants
      [work] = grant.work
      self.assertEqual((work.request_id, grant.worker), (request, "custom-worker"))
      self.assertTrue(controller.finish("node", "boot", grant.worker, request, Reply(True, "json", b"{}")))
      self.assertTrue((await controller.wait_for_reply(request, 0)).ok)


class TestPhysicalPlacement(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.controller = Controller(":memory:")
    self.addAsyncCleanup(self.controller.aclose)

  async def pull(self, node, capacity, workers=None, versions=()):
    return await self.controller.take(node, "boot", NodeStatus(capacity, workers=workers or {}, staged=versions))

  def submit(self, run, op=Op.OPTIM_STEP):
    if self.controller.model(run.id) is None:
      self.controller.create_run(run)
    return self.controller.submit_command(run.id, op, b"{}")

  async def test_batched_sessions_leave_the_next_gpu_for_training(self):
    samples = {self.submit(Run(r, "base", 0, role=Role.SAMPLER), Op.SAMPLE) for r in ("a", "b")}
    trainer = self.submit(Run("trainer", "other", 4))
    plan = await self.pull("node", 2)
    self.assertEqual({g.gpus for g in plan.grants}, {(0,), (1,)})
    self.assertCountEqual([{c.request_id for c in g.work} for g in plan.grants], [samples, {trainer}])

  async def test_partially_batched_sessions_keep_their_remaining_work(self):
    requests = {self.submit(Run(r, "base", 0, role=Role.SAMPLER), Op.SAMPLE) for r in ("a", "b") for _ in range(2)}
    with patch("tinyrl.types.MAX_SEQS", 2):
      plan = await self.pull("node", 2)
    self.assertEqual([len(g.work) for g in plan.grants], [2, 2])
    self.assertCountEqual([c.request_id for g in plan.grants for c in g.work], requests)

  async def test_cold_sampler_sessions_share_one_staging_request(self):
    uri = "tinker://source/sampler_weights/named"
    runs = [Run(f"samp-{i}", "base", 1, model_path=uri, role=Role.SAMPLER) for i in range(48)]
    await self.pull("node", 1)
    for version in ("early", "late"):
      self.controller.db.put_checkpoint(Checkpoint(uri, version, 8, meta={"base": "base", "rank": 1}))
      for run in runs:
        self.submit(run, Op.SAMPLE)

    visits = 0

    class CountedHeads(list):
      def __iter__(self):
        nonlocal visits
        for head in super().__iter__():
          visits += 1
          yield head

    allocator = Allocator(self.controller, "node")
    for run in allocator.state.runs.values():
      run.heads = CountedHeads(run.heads)
    plan = allocator.plan()
    self.assertEqual(plan.stage, ("early", "late"))
    self.assertEqual(plan.grants, [])
    self.assertLessEqual(visits, 3 * 2 * len(runs))  # Placement and staging grow with the number of heads.

  async def test_wide_job_parks_the_resident_worker_and_waits_for_its_release(self):
    reader, idle = Run("reader", "small", 1), Run("idle", "other", 1)
    self.controller.create_run(reader)
    self.controller.create_run(idle)
    active = LocalWorker(spec=reader.spec, current=(0,), loaded={reader.id: Residency()}, resident_s=30)
    parked = LocalWorker(spec=idle.spec, bound=(1,), loaded={idle.id: Residency()})
    wide = self.submit(Run("wide", "big", 0, gpus=2))
    workers = {"reader": active, "already-parked": parked}

    plan = await self.pull("host", 2, workers)
    self.assertEqual(plan.release, {"reader": Release.PARK})
    self.assertEqual(plan.grants, [])
    workers["reader"] = replace(active, current=())
    [grant] = (await self.pull("host", 2, workers)).grants
    self.assertEqual((grant.gpus, grant.work[0].request_id), ((0, 1), wide))

  async def test_a_cold_sampler_stages_on_the_free_node(self):
    req = self.submit(Run("trainer", "base", 1), Op.CREATE_MODEL)
    [grant] = (await self.pull("alpha", 1)).grants
    busy = {grant.worker: LocalWorker(spec=grant.spec, current=grant.gpus, holding=(req,), busy=True)}
    await self.pull("alpha", 1, busy)
    await self.pull("zeta", 1)

    uri = "tinker://trainer/sampler_weights/step"
    self.controller.db.put_checkpoint(Checkpoint(uri, "v", 10, meta={"base": "base", "rank": 1}))
    sample = self.submit(Run("sampler", "base", 1, model_path=uri, role=Role.SAMPLER), Op.SAMPLE)
    self.assertEqual((await self.pull("alpha", 1, busy)).stage, ())
    self.assertEqual((await self.pull("zeta", 1)).stage, ("v",))
    [work] = (await self.pull("zeta", 1, versions=("v",))).grants[0].work
    self.assertEqual(work.request_id, sample)

  async def test_workers_are_born_on_grant_and_gangs_wait_for_a_capable_node(self):
    self.controller.create_run(run := Run("wide", "m", 0, gpus=2))
    self.assertFalse(self.controller.state().procs)
    self.submit(run)
    self.assertFalse((await self.pull("small", 1)).grants)
    self.assertFalse(self.controller.state().procs)
    [grant] = (await self.pull("wide", 2)).grants
    self.assertEqual(grant.gpus, (0, 1))
    self.assertEqual(self.controller.state().home, {"wide": grant.worker})
    self.assertFalse(self.controller.db.one("SELECT 1 FROM sqlite_master WHERE name='home'"))

  async def test_published_adapter_waits_for_the_new_host_after_the_source_polls_again(self):
    await self.pull("source", 1)
    runs = [Run(r, "base", 4) for r in ("a", "b")]
    loaded = {}
    for run in runs:
      req = self.submit(run)
      call = self.controller.queue.head(run.id)
      self.assertIsNotNone(self.controller.claim(call, ("shared", "source", "boot"), (0,)))
      self.assertTrue(self.controller.finish("source", "boot", "shared", req, Reply(True, "json", b"{}"), revision=req))
      loaded[run.id] = Residency(open_grad=True, revision=req)
    active = LocalWorker(spec=runs[0].spec, current=(0,), loaded=loaded)
    await self.pull("source", 1, {"shared": active})
    await self.pull("new", 1)
    for run in runs:
      self.submit(run)
    self.assertFalse((await self.pull("new", 1)).grants)
    initial = await self.pull("source", 1, {"shared": active})
    moved = initial.release["shared"].run
    revision = loaded[moved].revision
    self.assertTrue(self.controller.detach("source", "boot", "shared", moved, "saved", revision=revision))
    retained = replace(
      active,
      loaded={r: v for r, v in loaded.items() if r != moved},
      holding=tuple(job.request_id for g in initial.grants for job in g.work),
    )
    immediate = await self.pull("source", 1, {"shared": retained})
    self.assertFalse(any(job.run == moved for g in immediate.grants for job in g.work))
    [incoming] = (await self.pull("new", 1)).grants
    self.assertEqual((incoming.work[0].run, incoming.work[0].snapshot), (moved, "saved"))

  async def test_full_model_and_its_sampler_prefer_a_shared_host_with_room(self):
    await self.pull("a", 1)
    await self.pull("b", 2)
    req = self.submit(Run("train", "base", 0))
    self.assertFalse((await self.pull("a", 1)).grants)
    [trainer] = (await self.pull("b", 2)).grants
    self.controller.finish("b", "boot", trainer.worker, req, Reply(True, "json", b"{}"), revision=req)
    resident = LocalWorker(
      current=trainer.gpus, bound=trainer.gpus, spec=trainer.spec, loaded={"train": Residency(revision=req)}
    )
    await self.pull("b", 2, {trainer.worker: resident})
    self.submit(Run("sample", "base", 0, role=Role.SAMPLER, train_run="train"), Op.SAMPLE)
    self.assertFalse((await self.pull("a", 1)).grants)
    [sample] = (await self.pull("b", 2, {trainer.worker: resident})).grants
    self.assertTrue(set(sample.gpus).isdisjoint(trainer.gpus))

  async def test_replicas_follow_sequence_and_adapter_limits_and_exclusive_sessions_stay_single(self):
    await self.pull("a", 1)
    await self.pull("b", 1)
    self.controller.create_run(Run("parent", "m", 4))
    exclusive = Run("exclusive", "m", 4, role=Role.SAMPLER, exclusive=True, train_run="parent")
    with patch("tinyrl.types.MAX_SEQS", 1):
      for _ in range(4):
        self.submit(exclusive, Op.SAMPLE)
      [first] = (await self.pull("a", 1)).grants
      self.assertFalse((await self.pull("b", 1)).grants)
      self.assertEqual(self.controller.state().procs_of(exclusive.id), [first.worker])
      self.controller.delete_run(exclusive.id)
      for r in ("x", "y"):
        uri = f"tinker://parent/sampler_weights/{r}"
        with self.controller.db:
          self.controller.db.put_checkpoint(Checkpoint(uri, r, 0))
        self.submit(Run(r, "m", 0, role=Role.SAMPLER, model_path=uri), Op.SAMPLE)
      [one] = (await self.pull("a", 1, versions=("x", "y"))).grants
      [two] = (await self.pull("b", 1, versions=("x", "y"))).grants
      self.assertNotEqual(one.worker, two.worker)
      self.assertEqual({one.work[0].version, two.work[0].version}, {"x", "y"})

  async def test_successive_last_completions_leave_one_warm_sampler(self):
    await self.pull("a", 1)
    await self.pull("b", 1)
    sampler = Run("s", "base", 4, role=Role.SAMPLER)
    with patch("tinyrl.types.MAX_SEQS", 1):
      for _ in range(2):
        self.submit(sampler, Op.SAMPLE)
      [first] = (await self.pull("a", 1)).grants
      [second] = (await self.pull("b", 1)).grants
      releases = []
      for node, grant in (("a", first), ("b", second)):
        (work,) = grant.work
        worker = LocalWorker(current=grant.gpus, spec=grant.spec)
        result = Completion(Reply(True, "json", b"{}"), attempt=work.attempt)
        status = NodeStatus(1, workers={grant.worker: worker}, completed=((grant.worker, work.request_id, result),))
        plan = await self.controller.take(node, "boot", status)
        releases.extend(plan.release)
    self.assertEqual(releases, [second.worker])

  async def test_exclusive_prefers_a_free_card_outside_a_parked_gang_binding(self):
    wide = Run("wide", "wide", 0, gpus=2)
    req = self.submit(wide)
    [g] = (await self.pull("n", 4)).grants
    self.assertEqual(g.gpus, (0, 1))
    self.controller.finish("n", "boot", g.worker, req, Reply(True, "json", b"{}"), revision=req)
    parked = LocalWorker(spec=g.spec, bound=g.gpus, loaded={"wide": Residency(revision=req)})
    self.submit(Run("ex", "ex", 0, exclusive=True))
    [ex] = (await self.pull("n", 4, {g.worker: parked})).grants
    self.assertEqual(ex.gpus, (2,))
    self.submit(wide)
    [next_wide] = (
      await self.pull(
        "n",
        4,
        {g.worker: parked, ex.worker: LocalWorker(spec=ex.spec, current=ex.gpus, holding=(ex.work[0].request_id,))},
      )
    ).grants
    self.assertEqual((next_wide.worker, next_wide.gpus), (g.worker, (0, 1)))

  async def test_exact_clean_residency_survives_an_obsolete_node_report(self):
    run = Run("run", "m", 4)
    req = self.submit(run)
    [g] = (await self.pull("src", 1)).grants
    self.controller.finish("src", "boot", g.worker, req, Reply(True, "json", b"{}"), revision=req)
    self.assertTrue(self.controller.detach("src", "boot", g.worker, run.id, "snapshot", revision=req))
    old = LocalWorker(spec=g.spec, current=g.gpus, loaded={run.id: Residency(revision=req)})
    await self.pull("src", 1, {g.worker: old})
    self.assertNotIn(run.id, self.controller.state().home)
    matching = replace(old, loaded={run.id: Residency(snapshot="snapshot")})
    await self.pull("src", 1, {g.worker: matching})
    self.assertEqual(self.controller.state().home[run.id], g.worker)
    self.submit(run)
    stale_peer = replace(old, current=(1,))
    [restored] = (await self.pull("src", 2, {"a-stale": stale_peer, g.worker: matching})).grants
    self.assertEqual((restored.worker, restored.work[0].snapshot), (g.worker, "snapshot"))

  async def test_a_shrinking_host_publishes_the_exact_dirty_snapshot_before_the_new_host_runs(self):
    run = Run("gang", "m", 4, gpus=2)
    first = self.submit(run)
    [g] = (await self.pull("a", 2)).grants
    self.assertTrue(self.controller.finish("a", "boot", g.worker, first, Reply(True, "json", b"{}"), revision=first))
    observed = {g.worker: LocalWorker(spec=g.spec, bound=g.gpus, loaded={run.id: Residency(revision=first)})}
    await self.pull("a", 1, observed)
    await self.pull("b", 2)
    second = self.submit(run)
    self.assertFalse((await self.pull("b", 2)).grants)
    release = await self.pull("a", 1, observed)
    self.assertEqual(release.release[g.worker].run, run.id)
    self.assertTrue(self.controller.detach("a", "boot", g.worker, run.id, "v", revision=first))
    [moved] = (await self.pull("b", 2)).grants
    self.assertEqual((moved.gpus, moved.work[0].request_id, moved.work[0].snapshot), ((0, 1), second, "v"))

  async def test_a_waiting_gang_reserves_only_its_usable_block_behind_an_exclusive(self):
    exclusive = Run("exclusive", "ex", 0, exclusive=True)
    busy = Run("busy", "busy", 0)
    gang = Run("gang", "wide", 0, gpus=2)
    small = Run("small", "small", 0)
    e = self.submit(exclusive)
    [x] = (await self.pull("n", 4)).grants
    self.assertTrue(self.controller.finish("n", "boot", x.worker, e, Reply(True, "json", b"{}"), revision=e))
    ex = LocalWorker(spec=x.spec, current=(0,), bound=(0,), loaded={exclusive.id: Residency(revision=e)})
    request = self.submit(busy)
    b = self.controller.claim(self.controller.queue.head(busy.id), ("busy", "n", "boot"), (3,))
    self.assertEqual(b.request_id, request)
    running = LocalWorker(spec=busy.spec, current=(3,), bound=(3,), holding=(request,))
    self.submit(gang)
    self.submit(small)
    observing = {x.worker: ex, "busy": running}
    [narrow] = (await self.pull("n", 4, observing)).grants
    self.assertEqual((narrow.gpus, narrow.work[0].run), ((1,), small.id))
    self.assertTrue(self.controller.finish("n", "boot", "busy", request, Reply(True, "json", b"{}")))
    observing["busy"] = replace(running, current=(), holding=())
    observing[narrow.worker] = LocalWorker(spec=narrow.spec, current=narrow.gpus, holding=(narrow.work[0].request_id,))
    [wide] = (await self.pull("n", 4, observing)).grants
    self.assertEqual((wide.gpus, wide.work[0].run), ((2, 3), gang.id))

  async def test_two_small_lora_sessions_share_the_single_existing_adapter_worker(self):
    await self.pull("a", 1)
    await self.pull("b", 1)
    runs = [Run(s, "base", 4, role=Role.SAMPLER) for s in ("first", "second")]
    for r in runs:
      self.submit(r, Op.SAMPLE)
    [wave] = (await self.pull("a", 1)).grants
    self.assertEqual({w.run for w in wave.work}, {"first", "second"})
    self.submit(runs[0], Op.SAMPLE)
    self.assertFalse((await self.pull("b", 1)).grants)
    local = LocalWorker(spec=wave.spec, current=wave.gpus, holding={w.request_id: w.attempt for w in wave.work})
    [topup] = (await self.pull("a", 1, {wave.worker: local})).grants
    self.assertEqual(topup.worker, wave.worker)
    self.assertEqual(self.controller.state().procs_of(runs[1].id), [wave.worker])
