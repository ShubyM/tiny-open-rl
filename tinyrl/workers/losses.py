"""Built-in RL loss functions and validated Tinker FX custom-loss graph executor."""

from __future__ import annotations

import math
import operator

import torch

from tinyrl import wire
from tinyrl.types import CUSTOM_NAMESPACES, CUSTOM_OPERATORS, validate_custom_loss

# Each loss is elementwise over the target tokens, and the trainer sums it. The arguments are
#   logprobs          the policy's logprob of each target token
#   weights           per-token weights, 1 unless the client sends them
#   sampler_logprobs  the logprob the sampler gave each token, for the RL losses
#   advantages        per-token advantages, for the RL losses


def options(config, **defaults):
  if unknown := config.keys() - defaults.keys():
    raise ValueError(f"unknown config keys: {unknown}")
  return (config.get(name, default) for name, default in defaults.items())


def cross_entropy(logprobs, weights, sampler_logprobs=None, advantages=None, config=None, **_):
  return -logprobs * weights


def importance_sampling(logprobs, weights, sampler_logprobs, advantages, config, **_):
  ratio = (logprobs - sampler_logprobs).clamp(-20, 20).exp()
  return torch.nan_to_num(-ratio * advantages * weights, nan=0.0, posinf=0.0, neginf=0.0)


def ppo(logprobs, weights, sampler_logprobs, advantages, config, **_):
  c = config.get("clip_range", 0.2)
  _, kl, low, high = options(config, clip_range=c, kl_coeff=0.0, clip_low_threshold=1 - c, clip_high_threshold=1 + c)
  log_ratio = (logprobs - sampler_logprobs).clamp(-20, 20)
  ratio = log_ratio.exp()
  objective = torch.min(ratio * advantages, ratio.clamp(low, high) * advantages)
  return -(objective - kl * ((ratio - 1) - log_ratio)) * weights


def cispo(logprobs, weights, sampler_logprobs, advantages, config, **_):
  low, high = map(float, options(config, clip_low_threshold=0.0, clip_high_threshold=4.0))
  ratio = (logprobs - sampler_logprobs).clamp(-20, 20).exp().clamp(low, high).detach()
  return torch.nan_to_num(-ratio * advantages * logprobs * weights, nan=0.0, posinf=0.0, neginf=0.0)


def dro(logprobs, weights, sampler_logprobs, advantages, config, **_):
  (beta,) = options(config, beta=0.05)
  return -(logprobs * advantages - 0.5 * float(beta) * (logprobs - sampler_logprobs) ** 2) * weights


def gspo(logprobs, weights, sampler_logprobs, advantages, config, *, sequence_ratio_mask=None, **_):
  """GSPO-token: geometric-mean sequence ratio clipped per token, with local-only policy gradient."""
  low, high = map(float, options(config, clip_low_threshold=1 - 3e-4, clip_high_threshold=1 + 4e-4))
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
  kl_coeff, kl_est, tis_cap = options(config, kl_coeff=0.01, kl_estimator="k1", tis_cap=2.0)
  kl_coeff, tis_cap = float(kl_coeff), float(tis_cap)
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


LOSSES = {f.__name__: f for f in (cross_entropy, importance_sampling, ppo, cispo, dro, gspo, stable_reinforce)}


def value_attribute(value, attr):
  result = getattr(value, attr)
  if callable(result):
    raise ValueError("custom losses can only read tensor values and metadata")
  return result


def tensor_operations():
  """Resolve registered numerical APIs and tensor metadata once, including public aliases."""
  ops = {"builtins.getattr": value_attribute}
  for module, functions in torch.overrides.get_overridable_functions().items():
    ns = getattr(module, "__name__", None)
    if ns in CUSTOM_NAMESPACES:
      registered = {id(f) for f in functions}
      ops.update({f"{ns}.{k}": v for k, v in vars(module).items() if not k.startswith("_") and id(v) in registered})
  for name in "arange as_tensor eye full linspace logspace ones rand randint randn randperm tensor zeros".split():
    ops[f"torch.{name}"] = getattr(torch, name)
  conversions = (
    "bfloat16 bool byte char contiguous cpu cuda detach dim double expand expand_as float half int is_contiguous long "
    "masked_fill new_full new_ones new_tensor new_zeros numel permute repeat reshape_as short size squeeze t to type_as "
    "unfold view view_as"
  ).split()
  for name in dir(torch.Tensor):
    base = name.removesuffix("_")
    if (f"torch.{base}" in ops or base in conversions) and callable(method := getattr(torch.Tensor, name)):
      ops[f"Tensor.{name}"] = method
  ops.update({f"math.{k}": v for k, v in vars(math).items() if not k.startswith("_") and callable(v)})
  ops.update({f"operator.{k}": getattr(operator, k) for k in CUSTOM_OPERATORS})
  return ops


OPERATIONS = tensor_operations()


def _argument(arg):
  """Bind wire references and constants once. Each getter reads only this datum's values."""
  if isinstance(arg, list):
    items = [_argument(item) for item in arg]
    return lambda env: [get(env) for get in items]
  if not isinstance(arg, dict) or len(arg) != 1:
    return lambda env: arg
  key, val = next(iter(arg.items()))
  if key == "ref":
    return operator.itemgetter(val)
  if key == "dict":
    items = {k: _argument(v) for k, v in val.items()}
    return lambda env: {k: get(env) for k, get in items.items()}
  if key in ("tuple", "slice"):
    items = _argument(val)
    return (lambda env: tuple(items(env))) if key == "tuple" else (lambda env: slice(*items(env)))
  if key in ("dtype", "layout", "memory_format"):
    value = getattr(torch, val, None) if isinstance(val, str) and not val.startswith("_") else None
    if not isinstance(value, getattr(torch, key)):
      raise ValueError(f"invalid custom loss {key} {val!r}")
  elif key == "device":
    value = torch.device(val)
  elif key == "ellipsis":
    value = Ellipsis
  elif key == "float":
    value = float(val)
  else:
    raise ValueError(f"unsupported custom loss argument encoding {key!r}")
  return lambda env: value


def custom_objective(spec, data=()):
  """Build a tensor program from validated operations. Graph names are data, never Python source."""
  inputs, calls = {}, []
  for node in validate_custom_loss(spec):
    op, name, target = node["op"], node["name"], node["target"]
    if op == "placeholder":
      inputs[name] = target
      continue
    args = _argument(node.get("args", []))
    if op == "output":
      output = args
      break
    key = f"Tensor.{target}" if op == "call_method" else target.removeprefix("_")
    if key not in OPERATIONS:
      raise ValueError(f"invalid custom loss operation {target!r}")
    calls.append((name, OPERATIONS[key], args, _argument({"dict": node.get("kwargs", {})})))

  for declared in spec["inputs"]:
    key = "target_tokens" if declared["name"] == "logprobs" else declared["name"]
    if any(key not in d.inputs or d.inputs[key].ndim != declared["rank"] for d in data):
      raise ValueError(f"custom loss requires {key!r} with rank {declared['rank']}")

  def compute(logprobs, data):
    env = {
      name: logprobs if key == "logprobs" else torch.tensor(data[key], device=logprobs.device)
      for name, key in inputs.items()
    }
    for name, func, args, kwargs in calls:
      env[name] = func(*args(env), **kwargs(env))
    result = output(env)[0]
    if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[1], dict):
      raise ValueError("custom loss must return (scalar_loss, metrics_dict)")
    loss, metrics = result
    if not isinstance(loss, torch.Tensor) or loss.ndim:
      raise ValueError("custom loss must return a scalar tensor")
    return loss, {k: float(v.detach() if isinstance(v, torch.Tensor) else v) for k, v in metrics.items()}

  return compute
