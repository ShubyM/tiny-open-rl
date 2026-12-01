import json
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from tinyrl import wire
from tinyrl.control.db import DB
from tinyrl.control.ledger import Ledger
from tinyrl.proto import tinker_public_pb2 as pb
from tinyrl.storage.store import Store
from tinyrl.types import Cmd, Completion, Op, Role, Run
from tinyrl.workers.sampler import Out, Sampler, Seq
from tinyrl.workers.trainer import Trainer


class TestSampleProvenance(unittest.IsolatedAsyncioTestCase):
  def test_stability_budget_evicts_oldest_and_keeps_one_oversized_record(self):
    db = DB(":memory:")
    self.addCleanup(db.conn.close)
    now = time.time()
    with db:
      db.record_stability({"a": b"aaa", "b": b"bbb", "c": b"c"}, now + 60, 5)
      self.assertEqual(db.read_stability({"a", "b", "c"}, now), {"b": b"bbb", "c": b"c"})
      db.record_stability({"large": b"xxxxxx"}, now + 60, 5)
      self.assertEqual(db.read_stability({"b", "c", "large"}, now), {"large": b"xxxxxx"})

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
      with patch.object(store, "get_blob", wraps=store.get_blob) as fetched:
        records = Trainer(store=store).read_stability({"legacy": legacy, **reply.stability})
      fetched.assert_called_once_with(a[0])
      self.assertEqual([wire.unpack_stability(raw)[0].item() for raw in records.values()], [1, 2, 3])

  async def test_late_attempt_cannot_publish_its_tokens_as_training_inputs(self):
    ledger = Ledger(":memory:")
    self.addAsyncCleanup(ledger.aclose)
    ledger.create_run(Run("sample", "base", 8, role=Role.SAMPLER))
    job = {
      "prompt": [0],
      "prompt_logprobs_last_n": None,
      "prompt_logprobs": False,
      "topk_prompt": 0,
      "topk_sample": 0,
      "record_stability_info": True,
    }
    rid = ledger.submit_command("sample", Op.SAMPLE, json.dumps(job).encode())
    cmd = next(ledger.inbox.queued("sample", 1, None))
    worker = Sampler("base", True, engine=AsyncMock())
    worker.running = AsyncMock()
    worker.running.sample.side_effect = [Out([Seq([t], [-1.0], [{t: -1.0}], False)], []) for t in (1, 2)]
    previous, current = ("w1", "a", "b1"), ("w2", "b", "b2")

    ledger.inbox.claim(ledger.inbox.pending[rid], previous, ())
    early = await worker.execute(cmd)
    ledger.inbox.reclaim(lambda entry: entry.owner == previous)
    retried = ledger.inbox.claim(ledger.inbox.pending[rid], current, ())
    winner = await worker.execute(cmd)
    self.assertTrue(ledger.settle(rid, current, Completion(winner, attempt=retried.attempt)))
    self.assertFalse(ledger.settle(rid, previous, Completion(early)))

    reply = await ledger.wait_for_reply(rid, 0)
    returned = pb.SampleResponse.FromString(reply.body).sequences[0].tokens
    self.assertIsNone(reply.stability)
    self.assertEqual(np.frombuffer(returned, np.int32).tolist(), [2])
    sid = f"{rid}:0"
    ledger.create_run(Run("train", "base", 8))
    req = ledger.submit_command("train", Op.FORWARD_BACKWARD, b"", stability_refs={sid})
    ids, _ = wire.unpack_stability(ledger.inbox.work(ledger.inbox.pending[req]).cmd.stability[sid])
    self.assertEqual(ids.tolist(), [[2]])
