import json
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from test.helpers import ControllerTest
from tinyrl.api import gateway
from tinyrl.control import estimator


class TestInferenceGateway(ControllerTest):
  async def test_training_is_rejected_before_admission_but_sampling_works(self):
    app = gateway.app(self.controller, inference_only=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tinyrl/api/v1/") as client:
      session = (await client.post("create_session", json={})).json()["session_id"]
      body = {"session_id": session, "model_seq_id": 1, "base_model": "tiny"}
      for path in (
        "create_model",
        "load_weights",
        "create_custom_loss",
        "forward_backward",
        "optim_step",
        "save_weights",
        "save_weights_for_sampler",
        "delete_model",
      ):
        with self.subTest(path=path):
          response = await client.post(path, json=body | {"model_id": "trainer", "path": "weights"})
          self.assertEqual(response.status_code, 403)
          self.assertIn("batch gateway", response.json()["detail"])
      status = (await client.get("scheduling")).json()
      self.assertTrue(status["inference_only"])
      self.assertFalse(status["state"]["jobs"])
      self.assertFalse((await client.post("client/config")).json()["custom_loss_server_side"])
      sampler = (await client.post("create_sampling_session", json=body)).json()["sampling_session_id"]
      self.assertIn(sampler, self.controller.samplers)
      self.assertEqual((await client.post(f"sessions/{session}/finish")).status_code, 200)


class TestGatewayDedupe(ControllerTest):
  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.http = httpx.AsyncClient(
      transport=httpx.ASGITransport(app=gateway.app(self.controller)), base_url="http://tinyrl"
    )

  async def asyncTearDown(self):
    await self.http.aclose()
    await super().asyncTearDown()

  async def test_b1_create_model_dedupes(self):
    body = {"base_model": "tiny", "session_id": "sess-1", "model_seq_id": 1, "lora_config": {"rank": 4}}
    r1 = await self.http.post("/api/v1/create_model", json=body)
    r2 = await self.http.post("/api/v1/create_model", json=body)

    self.assertEqual(r1.status_code, 200)
    self.assertEqual(r2.status_code, 200)
    self.assertEqual(r1.json()["model_id"], r2.json()["model_id"])

    runs = self.controller.state().runs
    self.assertEqual(len(runs), 1)

  async def test_b2_save_weights_for_sampler_dedupes(self):
    body = {"base_model": "tiny", "session_id": "sess-1", "model_seq_id": 1}
    r1 = await self.http.post("/api/v1/create_model", json=body)
    run_id = r1.json()["model_id"]

    save_req = {"model_id": run_id, "sampling_session_seq_id": 0, "seq_id": 10}
    s1 = await self.http.post("/api/v1/save_weights_for_sampler", json=save_req)
    s2 = await self.http.post("/api/v1/save_weights_for_sampler", json=save_req)

    self.assertEqual(s1.status_code, 200)
    self.assertEqual(s2.status_code, 200)
    self.assertEqual(s1.json()["request_id"], s2.json()["request_id"])

    runs = self.controller.state().runs
    samplers = [r for r in runs if r.startswith("samp-")]
    self.assertEqual(len(samplers), 1)

  async def test_rejects_invalid_gpus(self):
    body = {"base_model": "tiny", "user_metadata": {"openrl.gpus": 0}}
    res = await self.http.post("/api/v1/create_model", json=body)
    self.assertEqual(res.status_code, 400)


class TestEstimator(unittest.TestCase):
  def test_estimates_full_and_vllm_without_importing_ml_frameworks(self):
    meta = SimpleNamespace(parameter_count={"BF16": 8_000_000_000})
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
      json.dump({"text_config": {"num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32}}, f)
      f.flush()
      with (
        patch("huggingface_hub.get_safetensors_metadata", return_value=meta),
        patch("huggingface_hub.hf_hub_download", return_value=f.name),
      ):
        full_bytes, full_gpus = estimator.estimate("org/model", "full")
        vllm_bytes, vllm_gpus = estimator.estimate("org/model", "vllm")
    self.assertEqual((full_bytes, full_gpus), (8_000_000_000 * 16 + estimator.OVERHEAD, 2))
    self.assertEqual(vllm_gpus, 1)
    self.assertGreater(vllm_bytes, 16_000_000_000)

    check = "import sys, tinyrl.api.gateway, tinyrl.node; assert not ({'torch', 'transformers', 'peft', 'safetensors', 'huggingface_hub', 'redis'} & sys.modules.keys())"
    res = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    self.assertEqual(res.returncode, 0, res.stderr)

  def test_gpus_does_not_cache_failures_and_rejects_oversized_models(self):
    self.addCleanup(estimator.estimate.cache_clear)
    ok = SimpleNamespace(parameter_count={"BF16": 8_000_000_000})
    huge = SimpleNamespace(parameter_count={"BF16": 100_000_000_000})
    with patch("huggingface_hub.get_safetensors_metadata", side_effect=[OSError("offline"), ok, huge]):
      self.assertEqual(estimator.gpus("org/flaky", "full"), 1)
      self.assertEqual(estimator.gpus("org/flaky", "full"), 2)
      self.assertEqual(estimator.gpus("org/flaky", "full"), 2)  # cached without a third lookup
      with self.assertRaises(ValueError):
        estimator.gpus("org/huge", "full")


if __name__ == "__main__":
  unittest.main()
