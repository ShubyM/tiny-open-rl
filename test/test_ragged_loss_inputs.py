import unittest

import numpy as np
import torch

from test.helpers import tiny
from test.test_tensor_boundary import example
from test.test_trainer import LORA, counting
from tinyrl.wire import Datum
from tinyrl.workers.losses import gspo
from tinyrl.workers.model import Model, batch_tensors


class TestRaggedLossInputs(unittest.TestCase):
  def test_mixed_candidate_widths_match_the_single_datum_training_steps(self):
    spec = example()
    spec["inputs"][0]["rank"] = 2
    data = []
    for n, k in ((4, 2), (5, 3), (3, 2)):
      tokens = np.arange(n, dtype=np.int32)
      targets = np.arange(n * k, dtype=np.int64).reshape(n, k)
      data.append(Datum(tokens, {"target_tokens": targets, "scale": np.array(2.0, np.float32)}))
    model = Model(tiny)
    model.create_run("r", "tiny", 4, LORA)
    results = []
    for batch in (True, False):
      model.runs["r"].optimizer.zero_grad()
      scores, loss = [], 0
      for rows in [data] if batch else [[d] for d in data]:
        lps, metrics = model.forward_backward("r", rows, "custom", {}, False, custom_loss=spec)
        scores.extend(lps)
        loss += metrics["loss:sum"]
      grad = {k: v.grad.detach().clone() for k, v in model.runs["r"].params.items() if v.grad is not None}
      results.append((scores, loss, grad))
    for got, want, d in zip(results[0][0], results[1][0], data):
      self.assertEqual(got.shape, d.inputs["target_tokens"].shape)
      np.testing.assert_allclose(got, want, atol=1e-6)
    self.assertAlmostEqual(results[0][1], results[1][1], places=4)
    torch.testing.assert_close(results[0][2], results[1][2], atol=1e-5, rtol=1e-5)

  def test_missing_gspo_ratio_mask_uses_its_own_weights_in_a_mixed_batch(self):
    first = counting(3, weights=np.array([1.0, 1.0, 1.0]), sequence_ratio_mask=np.array([1.0, 0.0, 0.0]))
    other = counting(3, weights=np.array([0.0, 0.0, 1.0]))
    scores = torch.tensor([[-2.0, -3.0, -1.0], [-0.1, -0.2, -5.0]], requires_grad=True)

    def loss(data, p):
      a = batch_tensors(data, [3] * len(data), p.device, "gspo")
      return gspo(
        p,
        a["weights"],
        torch.zeros_like(p),
        torch.ones_like(p),
        {"clip_low_threshold": 0.0, "clip_high_threshold": 10.0},
        sequence_ratio_mask=a.get("sequence_ratio_mask"),
      ).sum()

    expected = sum(loss([d], scores[i : i + 1]) for i, d in enumerate([first, other]))
    actual = loss([first, other], scores)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, scores)[0], torch.autograd.grad(expected, scores)[0])
