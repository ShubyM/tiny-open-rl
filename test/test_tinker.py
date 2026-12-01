import asyncio
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

from test.helpers import tiny
from tinyrl.control.ledger import Ledger
from tinyrl.types import Checkpoint

EXAMPLE = pathlib.Path(__file__).parent.parent / "examples" / "tinker_sdk.py"


def free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def wait_until_up(url: str) -> None:
  for _ in range(300):
    try:
      urllib.request.urlopen(url)
      return
    except OSError:
      time.sleep(0.1)


@unittest.skipUnless(os.getenv("TINKER_PYTHON"), "set TINKER_PYTHON to a python that has the tinker SDK")
class TestTinkerSDK(unittest.TestCase):
  """The real Tinker SDK trains through the gateway (control plane) and a node daemon, each its own process."""

  def test_the_tinker_sdk_trains_through_tinyrl(self):
    tmp = tempfile.mkdtemp()
    base = f"{tmp}/tiny"
    tiny().save_pretrained(base)  # a base model on disk, loaded the way any other is

    port = free_port()
    env = {
      **os.environ,
      "TINYRL_DB": f"{tmp}/tinyrl.db",
      "PORT": str(port),
      "CONTROL_URL": f"http://127.0.0.1:{port}",
      "CKPT": f"file://{tmp}/ckpt",  # a URL, so checkpoints go through upload and download as they do on GCS
      "CKPT_CACHE": f"{tmp}/cache",
      "ENGINE": "test.helpers:FakeEngine",  # the sampler's engine, since CI has no GPU for vLLM
    }
    procs = []
    try:
      procs.append(subprocess.Popen([sys.executable, "-m", "tinyrl.api.gateway"], env=env))
      wait_until_up(f"http://127.0.0.1:{port}/api/v1/healthz")
      procs.append(subprocess.Popen([sys.executable, "-m", "tinyrl.node"], env=env))

      sdk_env = {**env, "BASE_URL": f"http://127.0.0.1:{port}", "BASE_MODEL": base}
      out = subprocess.run(
        [os.environ["TINKER_PYTHON"], EXAMPLE], env=sdk_env, capture_output=True, text=True, timeout=300
      )
      print(out.stdout)
      self.assertEqual(out.returncode, 0, out.stderr[-3000:])

      sampler_path = next(
        line.removeprefix("sampler ") for line in out.stdout.splitlines() if line.startswith("sampler ")
      )

      async def published() -> Checkpoint | None:
        db = Ledger(env["TINYRL_DB"])
        try:
          return db.catalog.get_checkpoint(sampler_path)
        finally:
          await db.aclose()

      record = asyncio.run(published())
      self.assertIsNotNone(record)
      version = record.version.partition("@")[0]
      final = pathlib.Path(tmp, "ckpt", "objects", version)
      for _ in range(300):
        if (final / "manifest.json").exists():
          break
        time.sleep(0.1)
      self.assertTrue((final / "adapter_model.safetensors").is_file())
    finally:
      for proc in procs:
        proc.terminate()
        try:
          proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
          proc.kill()

  def test_tinker_sdk_full_api_parity(self):
    tmp = tempfile.mkdtemp()
    base = f"{tmp}/tiny"
    tiny().save_pretrained(base)

    port = free_port()
    env = {
      **os.environ,
      "TINYRL_DB": f"{tmp}/tinyrl.db",
      "PORT": str(port),
      "CONTROL_URL": f"http://127.0.0.1:{port}",
      "CKPT": f"file://{tmp}/ckpt",
      "CKPT_CACHE": f"{tmp}/cache",
      "ENGINE": "test.helpers:FakeEngine",
    }
    script = pathlib.Path(tmp, "parity_check.py")
    script.write_text(
      """
import json, os, urllib.request
import numpy as np, torch, tinker
from tinker import types

base_url = os.environ["BASE_URL"]
base_model = os.environ["BASE_MODEL"]

svc = tinker.ServiceClient(base_url=base_url, api_key="tml-test", user_metadata={"team": "rl"})
rest = tinker.RestClient(base_url=base_url, api_key="tml-test")
sid = svc.holder.get_session_id()

# 1. Server-side custom losses (rank-1 AND rank-2)
tc = svc.create_lora_training_client(base_model=base_model, rank=4, seed=7).result()
model_id = tc.model_id

def weighted_ce(logprobs, weights):
  loss = -(logprobs * weights).sum()
  return loss, {"custom/wsum:sum": weights.sum(), "custom/mean_lp:mean": logprobs.mean()}

h1 = svc.create_custom_loss(weighted_ce, {"logprobs": 1, "weights": 1}).result()
assert h1.loss_id, f"expected server-side loss_id, got {h1}"

datums1 = [
  types.Datum(
    model_input=types.ModelInput.from_ints([1, 2, 3, 4]),
    loss_fn_inputs={"target_tokens": [2, 3, 4, 5], "weights": [1.0, 1.0, 1.0, 1.0]},
  )
]
r0 = tc.forward_backward_custom(datums1, h1).result()
assert "custom/wsum:sum" in r0.metrics and "custom/mean_lp:mean" in r0.metrics, r0.metrics
assert abs(r0.metrics["custom/wsum:sum"] - 4.0) < 1e-4
tc.optim_step(types.AdamParams(learning_rate=5e-3)).result()
r1 = tc.forward_backward_custom(datums1, h1).result()
assert r1.metrics["loss:sum"] < r0.metrics["loss:sum"], (r0.metrics, r1.metrics)

def rank2_loss(logprobs, weights):
  loss = -(logprobs * weights).sum()
  return loss, {"custom/k2:sum": weights.sum()}

h2 = svc.create_custom_loss(rank2_loss, {"logprobs": 2, "weights": 2}).result()
assert h2.loss_id
datums2 = [
  types.Datum(
    model_input=types.ModelInput.from_ints([1, 2, 3]),
    loss_fn_inputs={
      "target_tokens": types.TensorData(data=[2, 0, 3, 0, 4, 0], dtype="int64", shape=[3, 2]),
      "weights": types.TensorData(data=[1.0, 0.5, 1.0, 0.5, 1.0, 0.5], dtype="float32", shape=[3, 2]),
    },
  )
]
r2 = tc.forward_backward_custom(datums2, h2).result()
assert list(r2.loss_fn_outputs[0]["logprobs"].shape) == [3, 2], r2.loss_fn_outputs
assert abs(r2.metrics["custom/k2:sum"] - 4.5) < 1e-4

# 2. Sampling options: dense & CSR target_prompt_logprobs, prompt_alt_tokens_k, join & cancel
sampler = tc.save_weights_and_get_sampling_client(name="sp0").result()
prompt = types.ModelInput.from_ints([1, 2, 3, 4])
dense_t = types.TensorData(data=[2, 0, 3, 9, 4, -1], dtype="int64", shape=[3, 2])
s_dense = sampler.sample(
  prompt, 1, types.SamplingParams(max_tokens=3, seed=42),
  target_prompt_logprobs=dense_t, prompt_alt_tokens_k=3,
).result()
assert s_dense.target_prompt_logprobs is not None
arr = np.asarray(s_dense.target_prompt_logprobs.data, np.float32).reshape(s_dense.target_prompt_logprobs.shape)
assert arr.shape == (3, 2) and abs(arr[0, 0] - (-1.0)) < 1e-5 and abs(arr[0, 1] - (-2.0)) < 1e-5
assert abs(arr[2, 1]) < 1e-5
assert s_dense.prompt_alt_tokens is not None
assert list(s_dense.prompt_alt_tokens.tokens.shape) == [3, 3]
assert list(s_dense.prompt_alt_tokens.logprobs.shape) == [3, 3]

csr_t = types.TensorData(
  data=[2, 0, 4], dtype="int64", shape=[3, 2],
  sparse_crow_indices=[0, 2, 2, 3], sparse_col_indices=[0, 1, 0],
)
s_csr = sampler.sample(
  prompt, 1, types.SamplingParams(max_tokens=2), target_prompt_logprobs=csr_t
).result()
assert s_csr.target_prompt_logprobs is not None
assert s_csr.target_prompt_logprobs.sparse_crow_indices == [0, 2, 2, 3]
assert s_csr.target_prompt_logprobs.sparse_col_indices == [0, 1, 0]
assert [round(float(x), 3) for x in s_csr.target_prompt_logprobs.data] == [-1.0, -2.0, -1.0]

# Join sampling session via sampler handle (uses join_sampling_session + retrieve_futures) & test future.cancel()
joined = tinker.SamplingClient.from_sampler_handle(sampler.get_sampler_handle(), api_key="tml-test")
assert len(joined.sample(prompt, 1, types.SamplingParams(max_tokens=2)).result().sequences) == 1
fut = sampler.sample(prompt, 1, types.SamplingParams(max_tokens=2))
fut.future().cancel()

# 3. External weights save, download URLs, upload start/PUT/finish (idempotent), copy, publish/unpublish
ext_path = tc.save_weights_external("ext-1").result().path
assert "/external_weights/" in ext_path
urls_resp = rest.get_external_weights_urls(ext_path).result()
assert "adapter_config.json" in urls_resp.urls and "adapter_model.safetensors" in urls_resp.urls
downloaded = {k: urllib.request.urlopen(u).read() for k, u in urls_resp.urls.items()}
assert all(len(b) > 0 for b in downloaded.values())

up = rest.external_weights_upload_start(
  base_model=base_model, lora_config=types.LoraConfig(rank=4), destination_project_id="proj-ext"
).result()
for fname, u in up.urls.items():
  req = urllib.request.Request(getattr(u, "url", u), data=downloaded[fname], headers=dict(getattr(u, "headers", {})), method="PUT")
  with urllib.request.urlopen(req) as resp:
    assert resp.status == 200
fin1 = rest.external_weights_upload_finish(up.upload_id).result()
fin2 = rest.external_weights_upload_finish(up.upload_id).result()
assert fin1.tinker_path == fin2.tinker_path
svc.create_training_client_from_state(fin1.tinker_path).result()

copied = rest.copy_weights(ext_path, destination_project_id="proj-copy").result()
assert copied != ext_path

rest.publish_checkpoint_from_tinker_path(ext_path).result()
ckpts_pub = {c.tinker_path: c for c in rest.list_checkpoints(model_id).result().checkpoints}
assert ckpts_pub[ext_path].public is True
rest.unpublish_checkpoint_from_tinker_path(ext_path).result()
ckpts_priv = {c.tinker_path: c for c in rest.list_checkpoints(model_id).result().checkpoints}
assert ckpts_priv[ext_path].public is False

# 4. Listing, search (with cursor pagination), assign_session_project, export_session_trace
assert sid in rest.list_sessions().result().sessions
sinfo = rest.get_session(sid).result()
assert model_id in sinfo.training_run_ids and len(sinfo.sampler_ids) >= 1

rest.assign_session_project(sid, "proj-moved").result()
tr = rest.get_training_run(model_id).result()
assert tr.training_run_id == model_id and tr.is_lora and tr.lora_rank == 4 and tr.last_sampler_checkpoint is not None
runs_proj = rest.list_training_runs(project_id="proj-moved").result()
assert any(r.training_run_id == model_id for r in runs_proj.training_runs)

ss = rest.search_sessions(types.SessionSearchRequest(project_ids=["proj-moved"], limit=10)).result()
assert any(s.session_id == sid and s.project_id == "proj-moved" for s in ss.sessions)

page1 = rest.search_checkpoints(types.CheckpointSearchRequest(checkpoint_type="external", limit=1)).result()
assert len(page1.checkpoints) == 1 and page1.next_cursor is not None
page2 = rest.search_checkpoints(types.CheckpointSearchRequest(checkpoint_type="external", limit=1, cursor=page1.next_cursor)).result()
assert len(page2.checkpoints) == 1 and page2.checkpoints[0].tinker_path != page1.checkpoints[0].tinker_path

proj_ckpts = rest.search_checkpoints(types.CheckpointSearchRequest(project_ids=["proj-copy"])).result()
assert [c.tinker_path for c in proj_ckpts.checkpoints] == [copied]

trace_url = rest.export_session_trace(sid).result()
trace_data = json.loads(urllib.request.urlopen(trace_url).read())
assert "traceEvents" in trace_data and len(trace_data["traceEvents"]) >= 1
print("ALL TINKER PARITY CHECKS PASSED")
"""
    )

    procs = []
    try:
      procs.append(subprocess.Popen([sys.executable, "-m", "tinyrl.api.gateway"], env=env))
      wait_until_up(f"http://127.0.0.1:{port}/api/v1/healthz")
      procs.append(subprocess.Popen([sys.executable, "-m", "tinyrl.node"], env=env))

      sdk_env = {**env, "BASE_URL": f"http://127.0.0.1:{port}", "BASE_MODEL": base}
      out = subprocess.run(
        [os.environ["TINKER_PYTHON"], str(script)], env=sdk_env, capture_output=True, text=True, timeout=300
      )
      print(out.stdout)
      self.assertEqual(out.returncode, 0, out.stderr[-3000:])
      self.assertIn("ALL TINKER PARITY CHECKS PASSED", out.stdout)
    finally:
      for proc in procs:
        proc.terminate()
        try:
          proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
          proc.kill()


if __name__ == "__main__":
  unittest.main()
