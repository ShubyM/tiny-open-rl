import tempfile
import unittest
import uuid

import torch
import torch.distributed as dist

from test.helpers import tiny
from test.test_api import proto_body
from tinyrl import wire
from tinyrl.storage.store import Store
from tinyrl.types import Run
from tinyrl.workers.model import Model, local_tensor
from tinyrl.workers.trainer import Trainer

LORA = {"rank": 4, "seed": 0, "lora_dropout": 0.0}


def model_tensors(model):
  for p in model.lm.parameters():
    yield local_tensor(p)
    if p.grad is not None:
      yield local_tensor(p.grad)
  yield from map(local_tensor, model.lm.buffers())
  for run in model.runs.values():
    for state in run.optimizer.state.values() if run.optimizer else ():
      yield from map(local_tensor, state.values())


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestParking(unittest.TestCase):
  def test_full_sampler_export_casts_only_the_shard_being_written(self):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
      vocab_size=32768, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4
    )
    with tempfile.TemporaryDirectory() as folder:
      trainer = Trainer(
        Model(lambda _: LlamaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)), Store(folder)
      )
      trainer.model.create_run("run", "base", 0, {})
      before = torch.cuda.memory_allocated()
      torch.cuda.reset_peak_memory_stats()
      ckpt = trainer.save("run", "sampler", sampler=True)
      extra = torch.cuda.max_memory_allocated() - before
      largest = max(p.numel() * 2 for p in trainer.model.runs["run"].params.values())
      self.assertLessEqual(extra, largest + 1024**2)
      self.assertGreater(ckpt.size, extra * 2)

  def test_parking_frees_the_gpu_and_training_continues_exactly(self):
    parked, resident = Model(lambda _: tiny().cuda()), Model(lambda _: tiny().cuda())
    data = wire.datums(wire.parse(proto_body("x")))
    losses = {id(parked): [], id(resident): []}
    for step in range(3):
      for model in (parked, resident):
        if step == 0:
          model.create_run("x", "tiny", 4, LORA)
        _, metrics = model.forward_backward("x", data, "cross_entropy", {}, False)
        losses[id(model)].append(metrics["loss:sum"])
        if model is parked:  # between forward_backward and optim_step, so gradients move too
          # what the allocator holds for them: each tensor's bytes, rounded up to its 512 byte blocks
          on_gpu = sum(-(-t.numel() * t.element_size() // 512) * 512 for t in model_tensors(model) if t.is_cuda)
          before = torch.cuda.memory_allocated()
          model.place("cpu")
          self.assertFalse(any(t.is_cuda for t in model_tensors(model)))
          self.assertEqual(before - torch.cuda.memory_allocated(), on_gpu)  # all of it freed, nothing else
          model.place("cuda")
          self.assertTrue(all(t.is_cuda or not t.is_pinned() for t in model_tensors(model)))
        model.optim_step("x", {"learning_rate": 1e-2})
    self.assertEqual(losses[id(parked)], losses[id(resident)])

  @unittest.skipUnless(dist.is_available() and dist.is_nccl_available(), "requires CUDA distributed support")
  def test_sharded_checkpoints_survive_optimizer_offload_and_host_parking(self):
    with tempfile.TemporaryDirectory() as folder:
      dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method=f"file://{folder}/group",
        rank=0,
        world_size=1,
        device_id=torch.device("cuda", torch.cuda.current_device()),
      )
      try:
        store = Store(folder)
        trainer = Trainer(Model(tiny), store)
        model = trainer.model
        model.create_run("x", "tiny", 0, {})
        data = wire.datums(wire.parse(proto_body("x")))
        model.forward_backward("x", data, "cross_entropy", {}, False)
        model.optim_step("x", {})
        model.forward_backward("x", data, "cross_entropy", {}, False)
        version = trainer.save_run("x", uuid.uuid4().hex)
        expected, metadata = store.get(version)
        trainer.drop_run("x")
        model.create_run("x", "tiny", 0, {})
        # Restoring the gradients needs one additional model. Full-FT Adam slots belong on the host until the next step.
        weights = sum(p.numel() * p.element_size() for p in model.runs["x"].params.values())
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        trainer.load_run(Run("x", "tiny", 0), version, optimizer=True, gradients=True)
        self.assertLess(torch.cuda.max_memory_allocated() - before, weights * 2)
        self.assertTrue(all(t.device.type == "cpu" for t in model.adam_moments()))
        for parked in (False, True):
          if parked:
            trainer.park()
            self.assertFalse(any(t.is_cuda for t in model_tensors(model)))
          got, meta = store.get(trainer.save_run("x", uuid.uuid4().hex))
          self.assertEqual(meta, metadata)
          torch.testing.assert_close(got, expected, rtol=0, atol=0)
        trainer.resume(torch.cuda.current_device())
        model.optim_step("x", {})
        self.assertTrue(all(p.grad is None for p in model.runs["x"].params.values()))
      finally:
        dist.destroy_process_group()


if __name__ == "__main__":
  unittest.main()
