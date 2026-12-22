import json
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from tinyrl import wire
from tinyrl.control.controller import Controller
from tinyrl.control.db import DB
from tinyrl.proto import tinker_public_pb2 as pb
from tinyrl.storage.store import Store
from tinyrl.types import Cmd, Completion, Op, Role, Run
from tinyrl.wire import Out, Seq
from tinyrl.workers.sampler import Sampler


class TestSampleProvenance(unittest.IsolatedAsyncioTestCase):
  def test_stability_budget_evicts_oldest_and_keeps_one_oversized_record(self):
    db = DB(":memory:")
    self.addCleanup(db.close)
    now = time.time()
    with db:
      db.record_stability({"a": b"aaa", "b": b"bbb", "c": b"c"}, now + 60, 5)
      self.assertEqual(db.read_stability({"a", "b", "c"}, now), {"b": b"bbb", "c": b"c"})
      db.record_stability({"large": b"xxxxxx"}, now + 60, 5)
      self.assertEqual(db.read_stability({"b", "c", "large"}, now), {"large": b"xxxxxx"})

  async def test_queued_training_command_keeps_its_stability_blob_after_expiry(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    controller.create_run(Run("train", "base", 0))
    expires = time.time() + 60
    controller.db.record_stability({"tokens": ("blob", 0, 8), "legacy": b"inline"}, expires, 1024)
    req = controller.submit_command("train", Op.FORWARD_BACKWARD, b"", stability_refs={"tokens", "legacy"})
    with patch("time.time", return_value=expires + 1):
      self.assertEqual(controller.live_versions(), ["blob"])
      self.assertTrue(controller.cancel_request(req))
      self.assertEqual(controller.live_versions(), [])

  async def test_sampler_slices_share_a_single_fetch_and_mix_with_legacy_inline_records(self):
    with tempfile.TemporaryDirectory() as folder:
      store = Store(folder)
      sampler = Sampler("base", False, engine=AsyncMock(), store=store)
      sampler.running = AsyncMock()
      sampler.running.sample.return_value = Out([Seq([i], [-1.0], [{i: -1.0}], False) for i in (2, 3)], [])
      cmd = Cmd("s", "1", Op.SAMPLE, b'{"prompt":[0],"record_stability_info":true}')
      reply = await sampler.execute(cmd)
      self.assertTrue(reply.ok, reply.body)
      a, b = reply.stability.values()
      self.assertEqual((a[0], a[1] + a[2]), (b[0], b[1]))
      legacy = wire.pack_stability(np.array([[1]]), np.array([[-1.0]]))
      with patch.object(store, "read_cached", wraps=store.read_cached) as fetched:
        records = store.read_stability({"legacy": legacy, **reply.stability})
      fetched.assert_called_once()
      self.assertEqual(fetched.call_args.args[0], a[0])
      self.assertEqual([wire.unpack_stability(raw)[0].item() for raw in records.values()], [1, 2, 3])

  async def test_late_attempt_cannot_publish_its_tokens_as_training_inputs(self):
    controller = Controller(":memory:")
    self.addAsyncCleanup(controller.aclose)
    controller.create_run(Run("sample", "base", 8, role=Role.SAMPLER))
    job = {
      "prompt": [0],
      "prompt_logprobs_last_n": None,
      "prompt_logprobs": False,
      "topk_prompt": 0,
      "topk_sample": 0,
      "record_stability_info": True,
    }
    rid = controller.submit_command("sample", Op.SAMPLE, json.dumps(job).encode())
    cmd = controller.queue.work(next(controller.queue.ready_heads()))
    worker = Sampler("base", True, engine=AsyncMock())
    worker.running = AsyncMock()
    worker.running.sample.side_effect = [Out([Seq([t], [-1.0], [{t: -1.0}], False)], []) for t in (1, 2)]
    previous, current = ("w1", "a", "b1"), ("w2", "b", "b2")

    controller.claim(controller.queue.get(rid), previous, ())
    early = await worker.execute(cmd)
    controller.queue.reclaim(*previous[1:])
    retried = controller.claim(controller.queue.get(rid), current, ())
    winner = await worker.execute(cmd)
    self.assertTrue(controller.complete_command(rid, current, Completion(winner, attempt=retried.attempt)))
    self.assertFalse(controller.complete_command(rid, previous, Completion(early)))

    reply = await controller.wait_for_reply(rid, 0)
    returned = pb.SampleResponse.FromString(reply.body).sequences[0].tokens
    self.assertIsNone(reply.stability)
    self.assertEqual(np.frombuffer(returned, np.int32).tolist(), [2])
    sid = f"{rid}:0"
    controller.create_run(Run("train", "base", 8))
    req = controller.submit_command("train", Op.FORWARD_BACKWARD, b"", stability_refs={sid})
    ids, _ = wire.unpack_stability(controller.queue.work(controller.queue.get(req)).stability[sid])
    self.assertEqual(ids.tolist(), [[2]])
