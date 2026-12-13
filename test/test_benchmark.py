import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from k8s.benchmark import Result, Workload, benchmark, check_restore, inventory, layout, p95, run_jobs, summarize


class TestReport(unittest.TestCase):
  def test_cost_uses_the_whole_pool_through_the_last_completion(self):
    jobs = [
      Result("a", "lora", 0, 1, 2, requests_s={"forward": [0.1] * 19}),
      Result("b", "lora", 2, 3, 4, requests_s={"forward": [0.5]}),
    ]
    report = summarize(jobs, Workload(users=2, slots=2), price=9)
    self.assertEqual(report["jobs_per_slot_hour"], 900)
    self.assertAlmostEqual(report["cost_per_job"], 0.01)
    self.assertEqual(report["request_p95_s"], 0.1)
    self.assertEqual(report["first_step_p95_s"], 3)
    self.assertAlmostEqual(report["fairness_by_role"]["lora"], 0.9)
    self.assertIsNone(report["restore_p95_s"])
    self.assertIsNone(p95([]))

  def test_missing_jobs_cannot_improve_throughput(self):
    with self.assertRaisesRegex(ValueError, "incomplete"):
      summarize([], Workload())

  def test_all_layouts_use_the_same_capacity(self):
    self.assertEqual(layout("dedicated", 4), [1, 1, 1, 1])
    self.assertEqual(layout("shared", 4), [4])
    self.assertEqual(layout("split", 4), [3, 1])


class TestPool(unittest.IsolatedAsyncioTestCase):
  async def test_split_keeps_rl_rollouts_with_the_trainer(self):
    def client(base_url, **kwargs):
      return SimpleNamespace(url=base_url, close=AsyncMock())

    routes = {}

    async def record(client, job, spec, seed, start):
      routes[job.role] = client.url

    with (
      patch.dict(sys.modules, tinker=SimpleNamespace(ServiceClient=client)),
      patch("k8s.benchmark.experiment", record),
    ):
      await run_jobs("split", ["batch", "interactive"], Workload(users=4))
    self.assertEqual(routes, {"lora": "batch", "rl": "batch", "eval": "batch", "inference": "interactive"})

  async def test_split_rejects_missing_duplicate_and_misrouted_service(self):
    for service in ([{}, {}], [{"a": 1}, {"a": 2}], [{"a": 1}, {}]):
      with (
        self.subTest(service=service),
        patch("k8s.benchmark.run_jobs", return_value=[Result("a", "inference", 0)]),
        patch("k8s.benchmark.inventory", return_value=service),
        self.assertRaisesRegex(ValueError, "gateway accounting"),
      ):
        await benchmark("split", ["batch", "interactive"], Workload(users=1), None)

  async def test_restore_must_reproduce_a_finite_loss(self):
    before = SimpleNamespace(metrics={"loss:sum": 2.0})
    for loss in (3.0, float("nan"), float("inf")):
      after = SimpleNamespace(metrics={"loss:sum": loss})
      job = Mock(call=AsyncMock(side_effect=[before, Mock(path="saved"), Mock(), after]))
      with self.subTest(loss=loss), self.assertRaises(ValueError):
        await check_restore(job, Mock(), Mock(), None)

  async def test_interleaved_rollouts_use_the_requested_adapter(self):
    from test.helpers import TinyEngine, tiny
    from test.test_trainer import train
    from tinyrl.workers.model import Model

    engine = TinyEngine()
    model = Model(tiny)
    model.create_run("trainer", "tiny", 8, {"train_unembed": False, "seed": 1})
    with tempfile.TemporaryDirectory() as root:
      for step in ("initial", "updated"):
        folder = Path(root, step)
        folder.mkdir()
        if step == "updated":
          train(model, "trainer", steps=1)
        model.write_checkpoint("trainer", folder, sampler=True)
        await engine.load_checkpoint(step, folder)
      job = {"prompt": [1], "max_tokens": 3, "seed": 7}
      initial = await engine.sample(job, "initial")
      self.assertNotEqual(initial, await engine.sample(job, "updated"))
      self.assertEqual(initial, await engine.sample(job, "initial"))
      self.assertEqual(len(engine.policy.runs), 1)

  async def test_reject_busy_or_incorrectly_sized_gateways(self):
    info = {"nodes": {}, "state": {"jobs": {}, "service": {}}}

    async def scheduling(request):
      response = web.json_response(info)
      info["nodes"]["worker"] = 2
      if info["state"].pop("procs", None):
        info["state"]["service"] = {"finished": 4.5}
      return response

    app = web.Application()
    app.router.add_get("/api/v1/scheduling", scheduling)
    async with TestServer(app) as server:
      urls = [str(server.make_url("")).rstrip("/")]
      self.assertEqual(await inventory(urls, "shared", 2, before=True), [{}])
      info["state"]["procs"] = {"retiring": {}}
      self.assertEqual(await inventory(urls, "shared", 2, before=False), [{"finished": 4.5}])
      with self.assertRaisesRegex(ValueError, "slot count"):
        await inventory(urls, "dedicated", 1, before=True)
      info["state"]["jobs"]["unrelated"] = {}
      with self.assertRaisesRegex(ValueError, "idle"):
        await inventory(urls, "shared", 2, before=True)
      info["inference_only"] = True
      with self.assertRaisesRegex(ValueError, "second URL"):
        await inventory([*urls, "http://unused"], "split", 3, before=True)


@unittest.skipUnless(importlib.util.find_spec("tinker"), "install tinker to exercise the benchmark")
class TestBenchmark(unittest.TestCase):
  def test_real_sdk_all_layouts_do_the_same_work(self):
    cmd = [sys.executable, "-m", "k8s.benchmark", "--users=8", "--slots=2", "--seed=1", "--split"]
    cmd.extend(["--tokens=2", "--steps=1", "--pause=0.01"])
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    self.assertEqual(run.returncode, 0, run.stderr[-3000:])
    report = json.loads(run.stdout)
    self.assertEqual(report["backend"], "cpu")
    self.assertGreater(report["speedup"], 0)
    self.assertGreater(report["split_speedup"], 0)
    for mode in ("dedicated", "shared", "split"):
      jobs = sorted(report[mode]["jobs"], key=lambda j: j["admitted_s"])
      self.assertEqual(len({j["account"] for j in jobs}), 8)
      self.assertTrue(all(j["service_ms"] > 0 for j in jobs))
      concurrency = max(sum(a["admitted_s"] <= b["admitted_s"] < a["finished_s"] for a in jobs) for b in jobs)
      self.assertEqual(concurrency, 2 if mode == "dedicated" else 8)
      summary = report[mode]["summary"]
      self.assertIsNone(summary["cost_per_job"])
      self.assertEqual(summary["generated_tokens"], 8)
      self.assertEqual(summary["requests"]["optim_step"]["count"], 4)
      self.assertEqual(summary["requests"]["create_training_client_from_state_with_optimizer"]["count"], 2)
      inference = [j for j in jobs if j["role"] == "inference"]
      self.assertEqual(summary["inference_sample_p95_s"], max(j["requests_s"]["sample"][0] for j in inference))
      self.assertEqual(summary["inference_first_p95_s"], max(j["first_s"] for j in inference))
      self.assertEqual(set(summary["fairness_by_role"]), {"lora", "rl", "inference", "eval"})
