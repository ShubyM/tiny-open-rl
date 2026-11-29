"""Built-in RL loss functions and validated Tinker FX custom-loss graph executor."""

from __future__ import annotations

import math
import operator

import torch

from tinyrl import wire
from tinyrl.types import safe_getattr, validate_custom_loss_fn, validate_custom_loss_method

# Each loss is elementwise over the target tokens, and the trainer sums it. The arguments are
#   logprobs          the policy's logprob of each target token
#   weights           per-token weights, 1 unless the client sends them
#   sampler_logprobs  the logprob the sampler gave each token, for the RL losses
#   advantages        per-token advantages, for the RL losses


def cross_entropy(logprobs, weights, sampler_logprobs, advantages, config, **_):
  return -logprobs * weights


def importance_sampling(logprobs, weights, sampler_logprobs, advantages, config, **_):
  ratio = (logprobs - sampler_logprobs).clamp(-20, 20).exp()
  return torch.nan_to_num(-ratio * advantages * weights, nan=0.0, posinf=0.0, neginf=0.0)


def ppo(logprobs, weights, sampler_logprobs, advantages, config, **_):
  if bad := set(config) - {"clip_range", "kl_coeff", "clip_low_threshold", "clip_high_threshold"}:
    raise ValueError(f"unknown config keys: {bad}")
  c, kl = config.get("clip_range", 0.2), config.get("kl_coeff", 0.0)
  low, high = config.get("clip_low_threshold", 1 - c), config.get("clip_high_threshold", 1 + c)
  log_ratio = (logprobs - sampler_logprobs).clamp(-20, 20)
  ratio = log_ratio.exp()
  objective = torch.min(ratio * advantages, ratio.clamp(low, high) * advantages)
  return -(objective - kl * ((ratio - 1) - log_ratio)) * weights


def cispo(logprobs, weights, sampler_logprobs, advantages, config, **_):
  if bad := set(config) - {"clip_low_threshold", "clip_high_threshold"}:
    raise ValueError(f"unknown config keys: {bad}")
  low, high = float(config.get("clip_low_threshold", 0.0)), float(config.get("clip_high_threshold", 4.0))
  ratio = (logprobs - sampler_logprobs).clamp(-20, 20).exp().clamp(low, high).detach()
  return torch.nan_to_num(-ratio * advantages * logprobs * weights, nan=0.0, posinf=0.0, neginf=0.0)


def dro(logprobs, weights, sampler_logprobs, advantages, config, **_):
  if bad := set(config) - {"beta"}:
    raise ValueError(f"unknown config keys: {bad}")
  beta = float(config.get("beta", 0.05))
  return -(logprobs * advantages - 0.5 * beta * (logprobs - sampler_logprobs) ** 2) * weights


def gspo(logprobs, weights, sampler_logprobs, advantages, config, *, sequence_ratio_mask=None, **_):
  """GSPO-token: geometric-mean sequence ratio clipped per token, with local-only policy gradient."""
  if bad := set(config) - {"clip_low_threshold", "clip_high_threshold"}:
    raise ValueError(f"unknown config keys: {bad}")
  low, high = float(config.get("clip_low_threshold", 1 - 3e-4)), float(config.get("clip_high_threshold", 1 + 4e-4))
  diff = logprobs - sampler_logprobs
  mask = (weights != 0).float() if sequence_ratio_mask is None else (sequence_ratio_mask != 0).float()
  mean_log_ratio = (diff * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1.0)
  seq_ratio = (mean_log_ratio.detach() + (logprobs - logprobs.detach())).clamp(-20, 20).exp()
  objective = torch.min(seq_ratio * advantages, seq_ratio.clamp(low, high) * advantages)
  return torch.nan_to_num(-objective * weights, nan=0.0, posinf=0.0, neginf=0.0)


def stable_reinforce(
  logprobs,
  weights,
  sampler_logprobs,
  advantages,
  config,
  *,
  train_head_logp=None,
  samp_head_logp=None,
  sampled_mask=None,
  **_,
):
  """Truncated importance sampling + top-k tail-rescaled score centering + sampler-learner KL (Marek & Ryabinin 2026)."""
  if bad := set(config) - {"kl_coeff", "kl_estimator", "tis_cap"}:
    raise ValueError(f"unknown config keys: {bad}")
  kl_coeff, kl_est, tis_cap = (
    float(config.get("kl_coeff", 0.01)),
    config.get("kl_estimator", "k1"),
    float(config.get("tis_cap", 2.0)),
  )
  if not math.isfinite(kl_coeff) or kl_coeff < 0:
    raise ValueError(f"kl_coeff must be finite and >= 0, got {kl_coeff}")
  if kl_est not in ("k1", "k3"):
    raise ValueError(f"unknown kl_estimator {kl_est!r}, expected 'k1' or 'k3'")
  if not math.isfinite(tis_cap) or tis_cap <= 0:
    raise ValueError(f"tis_cap must be finite and > 0, got {tis_cap}")
  log_ratio = (logprobs - sampler_logprobs).clamp(-20, 20)
  ratio = log_ratio.exp()
  w_tok = ratio.clamp(max=tis_cap).detach()
  mask = torch.ones_like(logprobs) if sampled_mask is None else sampled_mask
  if train_head_logp is not None and samp_head_logp is not None:
    valid = samp_head_logp > (wire.MASK_LOGPROB + 1.0)
    q_head = torch.where(valid, samp_head_logp.exp(), 0.0)
    p_head = torch.where(valid, train_head_logp.detach().exp(), 0.0)
    head_ratio = (train_head_logp.detach() - torch.where(valid, samp_head_logp, 0.0)).clamp(-20, 20).exp()
    head_w = torch.where(valid, head_ratio.clamp(max=tis_cap), 0.0)
    q_tail = (1.0 - q_head.sum(-1, keepdim=True)).clamp(min=0.0)
    p_tail = (1.0 - p_head.sum(-1, keepdim=True)).clamp(min=0.0)
    tail_scale = torch.where(
      p_tail > 1e-12, (tis_cap * q_tail / p_tail.clamp(min=1e-12)).clamp(max=1.0), (q_tail > 1e-12).to(q_tail.dtype)
    )
    residual = (q_head * head_w - tail_scale * p_head).detach()
    correction = (residual * torch.where(valid, train_head_logp, 0.0)).sum(-1) * mask
  else:
    correction = 0.0
  pg = -advantages * (w_tok * logprobs - correction)
  kl = (-log_ratio if kl_est == "k1" else (ratio - 1.0) - log_ratio) * mask
  return torch.nan_to_num((pg + kl_coeff * kl) * weights, nan=0.0, posinf=0.0, neginf=0.0)


LOSSES = {
  "cross_entropy": cross_entropy,
  "importance_sampling": importance_sampling,
  "ppo": ppo,
  "cispo": cispo,
  "dro": dro,
  "gspo": gspo,
  "stable_reinforce": stable_reinforce,
}

_CUSTOM_ROOTS = {"torch": torch, "math": math, "operator": operator, "_operator": operator}
_TORCH_ENUM_TYPES = (torch.dtype, torch.layout, torch.memory_format)


def _resolve_custom_fn(target: str):
  validate_custom_loss_fn(target)
  if target == "builtins.getattr":
    return safe_getattr
  head, *parts = target.split(".")
  obj = _CUSTOM_ROOTS[head]
  for part in parts:
    obj = getattr(obj, part)
  if not callable(obj):
    raise ValueError(f"custom loss target {target!r} is not callable")
  return obj


def _decode_custom_arg(arg, env: dict):
  if isinstance(arg, list):
    return [_decode_custom_arg(a, env) for a in arg]
  if not isinstance(arg, dict) or len(arg) != 1:
    return arg
  k, v = next(iter(arg.items()))
  if k == "ref":
    return env[v]
  if k == "tuple":
    return tuple(_decode_custom_arg(a, env) for a in v)
  if k == "dict":
    return {dk: _decode_custom_arg(dv, env) for dk, dv in v.items()}
  if k == "slice":
    return slice(*(_decode_custom_arg(a, env) for a in v))
  if k == "ellipsis":
    return Ellipsis
  if k == "float":
    return float(v)
  if k in ("dtype", "layout", "memory_format"):
    val = safe_getattr(torch, v)
    if not isinstance(val, _TORCH_ENUM_TYPES):
      raise ValueError(f"invalid custom loss {k} {v!r}")
    return val
  if k == "device":
    return torch.device(v)
  raise ValueError(f"unsupported custom loss argument encoding {k!r}")


def eval_custom_loss(spec: dict, logprobs: torch.Tensor, datum_inputs: dict[str, torch.Tensor]):
  """Safely execute a validated Tinker FX custom-loss graph on one datum."""
  env: dict = {}
  for node in spec["graph"]["nodes"]:
    op, name, target = node["op"], node["name"], node["target"]
    args = [_decode_custom_arg(a, env) for a in node.get("args", ())]
    kwargs = {k: _decode_custom_arg(v, env) for k, v in node.get("kwargs", {}).items()}
    if op == "placeholder":
      env[name] = logprobs if target == "logprobs" else datum_inputs[target]
    elif op == "call_function":
      env[name] = _resolve_custom_fn(target)(*args, **kwargs)
    elif op == "call_method":
      validate_custom_loss_method(target)
      if not hasattr(torch.Tensor, target):
        raise ValueError(f"disallowed custom loss method {target!r}")
      env[name] = getattr(args[0], target)(*args[1:], **kwargs)
    elif op == "output":
      res = args[0]
      if not isinstance(res, tuple) or len(res) != 2 or not isinstance(res[1], dict):
        raise ValueError("custom loss must return (scalar_loss, metrics_dict)")
      loss, metrics = res
      if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise ValueError(f"custom loss must return a scalar tensor, got {type(loss).__name__}")
      return loss, {k: float(v.detach().item() if isinstance(v, torch.Tensor) else v) for k, v in metrics.items()}
    else:
      raise ValueError(f"disallowed custom loss op {op!r}")
  raise ValueError("custom loss graph missing output node")
