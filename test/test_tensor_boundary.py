"""The tensor shapes and graph operations exercised at the SDK/trainer boundary."""

import unittest

import numpy as np
import torch

from tinyrl import wire
from tinyrl.types import validate_custom_loss
from tinyrl.wire import Datum
from tinyrl.workers.losses import custom_objective
from tinyrl.workers.model import batch_tensors, bind_stability


def example():
  def ref(name):
    return {"ref": name}

  nodes = [
    {"op": "placeholder", "name": "x", "target": "logprobs"},
    {"op": "placeholder", "name": "scale", "target": "scale"},
    {"op": "call_function", "name": "square", "target": "torch.square", "args": [ref("x")]},
    {
      "op": "call_function",
      "name": "skip",
      "target": "operator.getitem",
      "args": [ref("square"), {"slice": [1, None, 2]}],
    },
    {
      "op": "call_method",
      "name": "total",
      "target": "sum",
      "args": [ref("skip")],
      "kwargs": {"dtype": {"dtype": "float64"}},
    },
    {"op": "call_function", "name": "loss", "target": "operator.mul", "args": [ref("total"), ref("scale")]},
    {
      "op": "output",
      "name": "out",
      "target": "output",
      "args": [{"tuple": [ref("loss"), {"dict": {"custom/total:sum": ref("total")}}]}],
    },
  ]
  return {
    "inputs": [{"name": "logprobs", "rank": 1}, {"name": "scale", "rank": 0}],
    "graph": {"format": 1, "nodes": nodes},
  }


class TestTensorBoundary(unittest.TestCase):
  def test_nested_graph_matches_eager_value_and_gradient(self):
    data = {"target_tokens": np.array([1, 2, 3, 4]), "scale": np.array(2.0, dtype=np.float32)}
    objective = custom_objective(example(), [Datum(np.zeros(4), data)])
    for raw in ([1.0, 2.0, -1.0, 4.0], [0.0, -3.0, 5.0, 1.0]):
      x = torch.tensor(raw, requires_grad=True)
      expected = x[1::2].square().sum(dtype=torch.float64)
      value, metrics = objective(x, data)
      torch.testing.assert_close(value, 2 * expected)
      torch.testing.assert_close(torch.autograd.grad(value, x)[0], torch.autograd.grad(2 * expected, x)[0])
      self.assertEqual(metrics, {"custom/total:sum": expected.item()})

  def test_rejects_missing_or_mistyped_declared_inputs_before_execution(self):
    for scale in (None, np.ones(2)):
      fields = {"target_tokens": np.array([1, 2])}
      if scale is not None:
        fields["scale"] = scale
      with self.assertRaisesRegex(ValueError, "scale.*rank 0"):
        custom_objective(example(), [Datum(np.array([0, 1]), fields)])

  def test_worker_accepts_native_numeric_aliases_and_refuses_unknown_operations(self):
    spec = example()
    node = spec["graph"]["nodes"][2]
    for target in ("torch.linalg.vector_norm", "torch.special.expit", "torch.fft.fft", "torch.nn.functional.softplus"):
      node["target"] = target
      custom_objective(spec)
    node["target"] = "torch.unregistered_numeric_operator"
    with self.assertRaisesRegex(ValueError, "invalid custom loss operation"):
      custom_objective(spec)
    node.update(op="call_method", target="item")
    with self.assertRaisesRegex(ValueError, "disallowed custom loss method"):
      validate_custom_loss(spec)

  def test_stability_heads_share_recorded_bytes_and_only_pad_the_current_batch(self):
    wide = wire.pack_stability(np.arange(15).reshape(3, 5), -np.ones((3, 5)))
    narrow = wire.pack_stability(np.array([[7], [8]]), -np.ones((2, 1)))

    def datum(name, n):
      prompt = wire.pb.PromptProvenanceSpan(length=1)
      sampled = wire.SampledSpan(length=n, sequence_id=name)
      return Datum(np.arange(n + 1), {"target_tokens": np.arange(n + 1)}, (prompt,), (prompt, sampled))

    rows = bind_stability(
      [datum("wide", 3), datum("thin", 2), datum("thin", 2)], [4, 3, 3], {"wide": wide, "thin": narrow}
    )
    self.assertTrue(np.shares_memory(rows[1].sampled_heads[0][1], rows[2].sampled_heads[0][1]))
    args = batch_tensors(rows[1:], [3, 1], torch.device("cpu"), "stable_reinforce")
    torch.testing.assert_close(args["topk_ids"], torch.tensor([[[0], [7], [8]], [[0], [0], [0]]]))
    torch.testing.assert_close(args["sampled_mask"], torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    self.assertEqual(args["samp_head_logp"][0, 0, 0].item(), wire.MASK_LOGPROB)

  def test_each_loss_gets_its_own_default_columns(self):
    data = [
      Datum(np.array([3, 4]), {"target_tokens": np.array([4, 5])}),
      Datum(np.array([6]), {"target_tokens": np.array([7])}),
    ]
    args = batch_tensors(data, [2, 1], torch.device("cpu"), "cross_entropy")
    self.assertEqual(set(args), {"ids", "targets", "weights"})
    torch.testing.assert_close(args["weights"], torch.tensor([[1.0, 1.0], [1.0, 0.0]]))
    custom = batch_tensors(data, [2, 1], torch.device("cpu"), "custom")
    self.assertEqual(set(custom), {"ids", "targets"})
