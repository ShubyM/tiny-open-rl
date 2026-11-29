"""The model a trainer serves: the losses, token budget batching, and one base model with its LoRA adapters or full fine-tune, which park in host memory between turns."""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import operator
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as dist
import transformers
from peft import LoraConfig
from peft.helpers import disable_input_dtype_casting
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from tinyrl.api import wire
from tinyrl.helpers import getenv
from tinyrl.storage import models
from tinyrl.storage.store import nbytes, pinned_bytes
from tinyrl.types import CUSTOM_LOSS_HOST_METHODS, validate_custom_loss_fn

LigerFusedLinearCrossEntropyLoss = apply_liger = None
with contextlib.suppress(ImportError):
  logging.getLogger("liger_kernel").setLevel(logging.ERROR)
  from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
  from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance as apply_liger

TOKEN_BUDGET = getenv("TOKEN_BUDGET", 0)  # padded tokens per forward/backward pass. 0 fits it to free GPU memory
MAX_TOKEN_BUDGET = 16384  # past this, bigger passes stop getting faster and only use more memory
CHUNK = getenv("CHUNK", 1024)  # positions per output head chunk when computing logprobs
GRAD_CKPT = getenv("GRAD_CKPT", -1)  # gradient checkpointing (-1 leaves LoRA uncheckpointed on >=64 GiB GPUs)

# ***** losses *****
#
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


def _safe_getattr(obj, name: str):
  if (
    not isinstance(obj, (torch.Tensor, torch.Size))
    or not isinstance(name, str)
    or name.startswith("_")
    or name in CUSTOM_LOSS_HOST_METHODS
  ):
    raise ValueError(f"disallowed custom loss getattr {name!r}")
  return getattr(obj, name)


def _resolve_custom_fn(target: str):
  if target == "builtins.getattr":
    return _safe_getattr
  validate_custom_loss_fn(target)
  head, *parts = target.split(".")
  obj = _CUSTOM_ROOTS[head]
  for p in parts:
    obj = getattr(obj, p)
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
    val = getattr(torch, v, None) if isinstance(v, str) and not v.startswith("_") else None
    if not isinstance(val, getattr(torch, k)):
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
    raw_args, raw_kwargs = node.get("args", ()), node.get("kwargs", {})
    args = [_decode_custom_arg(a, env) for a in raw_args]
    kwargs = {k: _decode_custom_arg(v, env) for k, v in raw_kwargs.items()}
    if op == "placeholder":
      env[name] = logprobs if target == "logprobs" else datum_inputs[target]
    elif op == "call_function":
      validate_custom_loss_fn(target, raw_args, raw_kwargs)
      env[name] = _resolve_custom_fn(target)(*args, **kwargs)
    elif op == "call_method":
      if target in CUSTOM_LOSS_HOST_METHODS or target.startswith("_") or not hasattr(torch.Tensor, target):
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


# ***** forward pass *****


def free_memory(device: torch.device | None = None) -> int:
  """GPU bytes available to allocate, counting PyTorch's unused caching-allocator reserve."""
  return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def should_checkpoint_layers(lm: PreTrainedModel, lora: bool) -> bool:
  if GRAD_CKPT >= 0:
    return bool(GRAD_CKPT)
  return not (lora and lm.device.type == "cuda" and torch.cuda.get_device_properties(lm.device).total_memory >= 2**36)


def token_budget(lm: PreTrainedModel) -> int:
  """How many padded tokens one forward/backward pass can hold: TOKEN_BUDGET if it's set, otherwise as many as fit in half of the free GPU memory. It's measured on every call, since memory use changes as runs come and go, and an optimizer allocates its state on its first step."""
  if TOKEN_BUDGET:
    return TOKEN_BUDGET
  if lm.device.type != "cuda":
    return MAX_TOKEN_BUDGET

  # with gradient checkpointing, a token keeps about one hidden vector per layer. 6x that covers the layer being recomputed in the backward pass, and leaves a margin.
  config = lm.config.get_text_config()
  scale = 6 if getattr(lm, "is_gradient_checkpointing", False) else 64
  bytes_per_token = scale * config.num_hidden_layers * config.hidden_size * lm.dtype.itemsize
  return min(MAX_TOKEN_BUDGET, int(free_memory(lm.device) / 2 / bytes_per_token))


def batches(lengths: list[int], budget: int) -> list[list[int]]:
  """Group sequences into passes, shortest first so a pass pads little. A sequence starts a new pass if joining the current one would go over the token budget, or make the pass more than 25% padding."""
  passes: list[list[int]] = []
  for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
    if passes:
      current = passes[-1]
      padded = lengths[i] * (len(current) + 1)  # sequence i is the pass's longest, since they're sorted
      real = lengths[i] + sum(lengths[j] for j in current)
      if padded <= budget and padded - real <= padded / 4:
        current.append(i)
        continue
    passes.append([i])
  return passes


def pad(rows: list[np.ndarray], lengths: list[int], dtype, device: torch.device, fill=0) -> torch.Tensor:
  """Right-pad rows into one [rows, max(lengths), *tail] tensor, keeping the first lengths[i] values of row i."""
  width = -(-max(lengths) // 128) * 128 if device.type == "cuda" else max(lengths)
  out = np.full((len(rows), width, *rows[0].shape[1:]), fill, dtype)
  for i, (row, n) in enumerate(zip(rows, lengths)):
    out[i, :n] = row[:n]
  return torch.from_numpy(out).to(device)


def align_stability(
  data: list[wire.Datum], lengths: list[int], stability: dict[str, bytes] | None
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
  """Validate StableReinforce provenance spans and build per-datum (topk_ids, topk_lps, sampled_mask)."""
  unpacked = {sid: wire.unpack_stability(raw) for sid, raw in (stability or {}).items()}
  k = max((ids.shape[1] for ids, _ in unpacked.values()), default=1)
  all_ids, all_lps, all_mask = [], [], []
  for d, n in zip(data, lengths):
    if not d.model_spans or not d.loss_spans:
      raise ValueError("stable_reinforce requires both model_input_spans and loss_fn_input_spans on every datum")
    if not any(s.kind == "sampled" for s in d.loss_spans):
      raise ValueError("stable_reinforce requires at least one SampledProvenanceSpan in loss_fn_input_spans")
    ids = np.zeros((n, k), np.int64)
    lps = np.full((n, k), wire.MASK_LOGPROB, np.float32)
    mask = np.zeros(n, np.float32)
    pos = 0
    for s in d.loss_spans:
      end = min(pos + s.length, n)
      if s.kind == "sampled":
        if s.offset != 0:
          raise ValueError(f"SampledProvenanceSpan in loss_fn_input_spans must have offset=0, got {s.offset}")
        if (rec := unpacked.get(s.sequence_id)) is None:
          raise ValueError(
            f"no stability info for sequence_id {s.sequence_id!r}; sample with record_stability_info=True"
          )
        s_ids, s_lps = rec
        if s.length != len(s_ids):
          raise ValueError(
            f"SampledProvenanceSpan length {s.length} does not match sequence {s.sequence_id!r} length {len(s_ids)}"
          )
        if (take := max(0, end - pos)) > 0:
          ids[pos:end, : s_ids.shape[1]] = s_ids[:take]
          lps[pos:end, : s_lps.shape[1]] = s_lps[:take]
          mask[pos:end] = 1.0
      pos += s.length
    adv = d.inputs.get("advantages")
    if adv is not None and np.any((adv[:n] != 0) & (mask == 0)):
      raise ValueError("every token with nonzero advantage must fall under a SampledProvenanceSpan")
    all_ids.append(ids)
    all_lps.append(lps)
    all_mask.append(mask)
  return all_ids, all_lps, all_mask


def batch_tensors(data: list[wire.Datum], lengths: list[int], device: torch.device) -> dict[str, torch.Tensor]:
  """Pad one pass's sequences into the tensors the model and the losses take."""

  def column(name: str, default: float, dtype) -> torch.Tensor:
    return pad([d.inputs.get(name, np.full(n, default)) for d, n in zip(data, lengths)], lengths, dtype, device)

  out = {
    "ids": pad([d.tokens for d in data], lengths, np.int64, device),
    "targets": column("target_tokens", 0, np.int64),
    "weights": column("weights", 1.0, np.float32),
    "sampler_logprobs": column("logprobs", 0.0, np.float32),
    "advantages": column("advantages", 0.0, np.float32),
  }
  if any("sequence_ratio_mask" in d.inputs for d in data):
    out["sequence_ratio_mask"] = column("sequence_ratio_mask", 0.0, np.float32)
  return out


def target_logprobs(
  lm: PreTrainedModel, ids: torch.Tensor, targets: torch.Tensor, topk_ids: torch.Tensor | None = None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
  """The logprob of each target token (and optionally the top-k head tokens for score centering).

  The model returns its hidden states instead of logits. The output head and the logsumexp then run CHUNK positions at a time under checkpointing, so the [tokens, vocab] logits never exist all at once.

  The model gets no padding mask. Rows are padded on the right and attention is causal, so no token sees the padding, and without a mask the model's attention can run on a kernel that takes none."""
  out = lm(ids, use_cache=False, logits_to_keep=1, output_hidden_states=True)
  hidden = out.hidden_states[-1].flatten(0, 1)
  head = lm.get_output_embeddings()
  softcap = getattr(lm.config.get_text_config(), "final_logit_softcapping", None)  # gemma caps its logits

  if (
    topk_ids is None
    and targets.ndim == 2
    and lm.device.type == "cuda"
    and type(head) is torch.nn.Linear
    and LigerFusedLinearCrossEntropyLoss
  ):
    w, b = head.weight.to(hidden.dtype), head.bias.to(hidden.dtype) if head.bias is not None else None
    loss = LigerFusedLinearCrossEntropyLoss(reduction="none", softcap=softcap)(w, hidden, targets.flatten(), b)
    return -loss.view(targets.shape)

  def chunk_lp(h: torch.Tensor, t: torch.Tensor, tk: torch.Tensor | None = None):
    logits = head(h)
    if softcap:
      logits = torch.tanh(logits / softcap) * softcap
    logits = logits.float()
    lse = logits.logsumexp(-1)
    lp = logits.gather(-1, t[:, None])[:, 0] - lse
    return lp if tk is None else (lp, logits.gather(-1, tk) - lse[:, None])

  if topk_ids is None and targets.ndim == 2:
    chunks = zip(hidden.split(CHUNK), targets.flatten().split(CHUNK))
    return torch.cat([checkpoint(chunk_lp, h, t, use_reentrant=False) for h, t in chunks]).view(targets.shape)
  if topk_ids is None:
    k = targets.shape[-1]
    chunks = zip(hidden.split(CHUNK), targets.reshape(-1, k).split(CHUNK))
    return torch.cat([checkpoint(chunk_lp, h, tk[:, 0], tk, use_reentrant=False)[1] for h, tk in chunks]).view(
      targets.shape
    )
  k = topk_ids.shape[-1]
  chunks = zip(hidden.split(CHUNK), targets.flatten().split(CHUNK), topk_ids.reshape(-1, k).split(CHUNK))
  pairs = [checkpoint(chunk_lp, h, t, tk, use_reentrant=False) for h, t, tk in chunks]
  return torch.cat([p[0] for p in pairs]).view(targets.shape), torch.cat([p[1] for p in pairs]).view(*targets.shape, k)


# ***** model *****


def local_tensor(t: torch.Tensor) -> torch.Tensor:
  return t._local_tensor if isinstance(t, DTensor) else t


def full_tensor(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
  if not isinstance(t, DTensor):
    return t.to(dtype) if dtype else t
  if not t._local_tensor.is_cuda:
    # Parked shards and host-offloaded AdamW moments gather over gloo without touching the GPU.
    local = t._local_tensor.to(dtype) if dtype else t._local_tensor
    mesh = DeviceMesh.from_group(t.device_mesh.get_group(), "cpu")
    return DTensor.from_local(local, mesh, t.placements, shape=t.shape, stride=t.stride()).full_tensor()
  return (t.to(dtype) if dtype else t).full_tensor()


def like_param(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
  return distribute_tensor(t.to(p.device), p.device_mesh, p.placements) if isinstance(p, DTensor) else t.to(p.device)


def load(name: str) -> PreTrainedModel:
  """The class the checkpoint names in its config, which is the one vLLM serves, so the weights and adapters a trainer saves carry the checkpoint's parameter names and vLLM maps them like the checkpoint's own. A multimodal checkpoint's causal LM class names its layers differently (Qwen3.5: model.layers.* for model.language_model.*), and vLLM drops an adapter whose names it can't map, without an error."""
  name = models.local(name)
  arch = (AutoConfig.from_pretrained(name).architectures or [""])[0]
  cls = getattr(transformers, arch, AutoModelForCausalLM)
  # bf16 on the gpu, where a LoRA run's frozen base model stays. A full fine-tune upcasts to fp32 in Model.create_run
  if torch.cuda.is_available() and not dist.is_initialized():
    lm = cls.from_pretrained(name, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()})
  else:
    lm = cls.from_pretrained(name, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
  # FlashAttention 4 where transformers finds it installed, on a GPU it has kernels for, for a model that takes it: otherwise
  # this raises and the model keeps PyTorch's attention. It takes a sliding layer's window, as Gemma has, where PyTorch's
  # gets an [n, n] mask and computes every pair of a long row
  with contextlib.suppress(ImportError, ValueError):
    text = getattr(lm, "language_model", None) or getattr(getattr(lm, "model", None), "language_model", None) or lm
    text.set_attn_implementation("flash_attention_4")
    # its kernels are for a head dimension up to 128, and for 256. A layer with another, as Gemma 4's full layers, stays
    for layer in [m for m in text.modules() if getattr(m, "head_dim", 0) > 128 and m.head_dim != 256]:
      layer.config = copy.copy(layer.config)
      layer.config._attn_implementation = "sdpa"
  return lm


def lora_targets(lm: PreTrainedModel, config: dict) -> list[str]:
  targets = ["q_proj", "k_proj", "v_proj", "o_proj"] if config.get("train_attn", True) else []
  targets += ["gate_proj", "up_proj", "down_proj"] if config.get("train_mlp", True) else []

  # vLLM can't load an adapter on an output head that is tied to the embeddings
  tied = getattr(lm.config.get_text_config(), "tie_word_embeddings", False)
  if config.get("train_unembed", True) and not tied:
    targets.append("lm_head")
  mods = ((n, getattr(m, "base_layer", m)) for n, m in lm.named_modules())
  return [n for n, m in mods if n.rsplit(".", 1)[-1] in targets and isinstance(m, torch.nn.Linear)]


class GradientRecoveryError(RuntimeError):
  """Every rank consumed the same pending warning before entering the optimizer step."""


class Model:
  """A base model and the runs training on it: a LoRA adapter per run, or the whole model for one full fine-tune."""

  def __init__(self, load: Callable[[str], PreTrainedModel] = load):
    self.load, self.lm, self.base, self.lora, self.dtype = load, None, "", True, torch.float32
    self.params: dict[str, dict[str, torch.nn.Parameter]] = {}  # canonical name -> trainable parameter
    self.optimizers: dict[str, torch.optim.AdamW] = {}
    self.pinned: dict[int, torch.Tensor] = {}
    self.dirty, self.needs_recovery = set(), set()
    self.state_revision = 0  # local to this synchronous worker, to detect writes even when a command raises

  def create_run(self, run: str, base: str, rank: int, config: dict) -> None:
    if self.lm is None:  # the first run loads the base model
      self.lm, self.base, self.lora = self.load(base), base, rank > 0
      if hasattr(inner := getattr(self.lm, "model", None), "language_model"):
        for child in [c for c, _ in inner.named_children() if c != "language_model"]:
          setattr(inner, child, None)
      self.dtype = self.lm.dtype
      if not self.lora:
        self.lm.float()  # a full fine-tune updates fp32 master weights. Its forward pass runs in bf16, under autocast
      if should_checkpoint_layers(self.lm, self.lora):
        self.lm.gradient_checkpointing_enable()
        if self.lora:
          self.lm.enable_input_require_grads()  # with the embeddings frozen, checkpointed layers need a gradient path
      if dist.is_initialized() and self.lora:
        # a LoRA run's base model is frozen, so each rank keeps a whole copy: sharded, every pass would gather every layer's
        # weights again, and the ranks would wait on each other layer by layer. Only the adapters' gradients cross ranks
        if torch.cuda.is_available():
          self.lm.to(torch.cuda.current_device())
      elif dist.is_initialized():  # FSDP2 over its default unnamed mesh
        mp = MixedPrecisionPolicy(reduce_dtype=torch.float32)
        for layer in [m for m in self.lm.modules() if type(m).__name__ in (self.lm._no_split_modules or ())]:
          fully_shard(layer, mp_policy=mp)
        fully_shard(self.lm, mp_policy=mp)
      if self.lm.device.type == "cuda" and apply_liger:  # after FSDP, which moves a host-loaded model to the GPU
        apply_liger(model=self.lm, cross_entropy=False, fused_linear_cross_entropy=False)

    if base != self.base or (rank > 0) != self.lora:
      raise ValueError(f"this trainer does {'lora' if self.lora else 'full'} fine-tuning of {self.base}")
    if config.get("seed") is not None:
      torch.manual_seed(config["seed"])

    if not self.lora:
      if self.params:
        raise ValueError(f"a full fine-tune has its trainer to itself, and {next(iter(self.params))} is on this one")
      self.params[run] = {name: p.requires_grad_() for name, p in self.lm.named_parameters()}
    else:
      alpha, drop = config.get("lora_alpha", 16), config.get("lora_dropout", 0.05)
      adapter = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=drop, target_modules=lora_targets(self.lm, config))
      with torch.device(self.lm.device):
        self.lm.add_adapter(adapter, adapter_name=run)
      infix = f".{run}."
      self.params[run] = {name.replace(infix, "."): p for name, p in self.lm.named_parameters() if infix in name}
      for p in self.params[run].values():
        p.data = p.data.float()  # PEFT gives an adapter its base model's dtype, but master weights are fp32
        if dist.is_initialized():  # every rank holds the whole adapter, starting from rank 0's
          dist.broadcast(p.data, src=0)
    self.state_revision += 1

  def activate_run(self, run: str) -> PreTrainedModel:
    """The model, with the run's adapter active."""
    if self.lm is None or run not in self.params:
      raise KeyError(f"model {run} is not on this trainer, it was deleted or its trainer restarted")
    if self.lora:
      self.lm.set_adapter(run)
    return self.lm

  def forward_backward(
    self,
    run: str,
    data: list[wire.Datum],
    loss_fn: str,
    config: dict,
    forward_only: bool,
    stability: dict[str, bytes] | None = None,
    custom_loss: dict | None = None,
  ):
    """Run the loss over every datum, accumulating gradients unless forward_only. Returns each datum's target logprobs, and the loss metrics."""
    if loss_fn == "custom":
      if custom_loss is None:
        raise ValueError("custom loss_fn requires a registered loss_id")
    elif loss_fn not in LOSSES:
      raise ValueError(f"unknown loss_fn {loss_fn}, this trainer has {', '.join(LOSSES)}")

    lengths = [min(len(d.tokens), len(d.inputs["target_tokens"])) for d in data]
    if loss_fn == "gspo":
      for d, n in zip(data, lengths):
        if "sequence_ratio_mask" in d.inputs and not np.any(d.inputs["sequence_ratio_mask"][:n] != 0):
          raise ValueError("gspo sequence_ratio_mask must mark at least one token")
    stab = align_stability(data, lengths, stability) if loss_fn == "stable_reinforce" else None
    lm = self.activate_run(run).train(not forward_only)
    logprobs: list[np.ndarray] = [np.zeros(0, np.float32)] * len(data)
    total, custom_metrics, revision = 0.0, {}, self.state_revision
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    mine = sorted(range(len(lengths)), key=lambda i: lengths[i])[rank::world]
    passes = [[mine[j] for j in p] for p in batches([lengths[i] for i in mine], token_budget(lm))]
    if world > 1:
      dist.all_gather_object(counts := [0] * world, len(passes))
    steps = max(counts) if world > 1 else len(passes)

    # on the gpu autocast runs the adapters' matmuls in bf16 anyway, so PEFT's upcast of each layer's input to the fp32 adapter only adds casts
    gpu = lm.device.type == "cuda"
    rank2_targets = bool(data and data[0].inputs["target_tokens"].ndim == 2)
    try:
      with torch.set_grad_enabled(not forward_only), disable_input_dtype_casting(lm, active=gpu):
        for step in range(steps):
          batch = passes[step] if step < len(passes) else []
          if rank2_targets:
            k_tgt = data[0].inputs["target_tokens"].shape[1]
            dummy = wire.Datum(
              np.zeros(1, np.int32),
              {"target_tokens": np.zeros((1, k_tgt), np.int64), "weights": np.zeros(1, np.float32)},
            )
          else:
            dummy = wire.Datum(np.zeros(1, np.int32), {"weights": np.zeros(1, np.float32)})
          seq = [data[i] for i in batch] or [dummy]
          blens = [lengths[i] for i in batch] or [1]
          x = (
            batch_tensors(seq, blens, lm.device)
            if loss_fn != "custom"
            else {
              "ids": pad([d.tokens for d in seq], blens, np.int64, lm.device),
              "targets": pad([d.inputs["target_tokens"] for d in seq], blens, np.int64, lm.device),
            }
          )
          extra: dict[str, torch.Tensor] = {}
          if "sequence_ratio_mask" in x:
            extra["sequence_ratio_mask"] = x["sequence_ratio_mask"]
          topk_ids = None
          if stab is not None:
            k = stab[0][0].shape[1] if stab[0] else 1
            s_ids = [stab[0][i] for i in batch] or [np.zeros((1, k), np.int64)]
            s_lps = [stab[1][i] for i in batch] or [np.full((1, k), wire.MASK_LOGPROB, np.float32)]
            s_msk = [stab[2][i] for i in batch] or [np.zeros(1, np.float32)]
            topk_ids = pad(s_ids, blens, np.int64, lm.device)
            extra["samp_head_logp"] = pad(s_lps, blens, np.float32, lm.device, wire.MASK_LOGPROB)
            extra["sampled_mask"] = pad(s_msk, blens, np.float32, lm.device)
          with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=gpu):
            res = target_logprobs(lm, x["ids"], x["targets"], topk_ids)
          lp, extra["train_head_logp"] = res if topk_ids is not None else (res, None)
          if loss_fn == "custom":
            if batch:
              loss = None
              for row, i in enumerate(batch):
                d_in = {
                  inp["name"]: torch.from_numpy(np.array(data[i].inputs[inp["name"]], copy=True)).to(lm.device)
                  for inp in custom_loss["inputs"]
                  if inp["name"] != "logprobs"
                }
                d_loss, d_metrics = eval_custom_loss(custom_loss, lp[row, : lengths[i]], d_in)
                loss = d_loss if loss is None else loss + d_loss
                for mk, mv in d_metrics.items():
                  custom_metrics[mk] = custom_metrics.get(mk, 0.0) + mv
            else:
              loss = lp.sum() * 0.0
          else:
            loss = LOSSES[loss_fn](lp, x["weights"], x["sampler_logprobs"], x["advantages"], config, **extra).sum()
          if not forward_only:
            self.state_revision += 1
            (loss * world).backward()  # FSDP averages gradients over ranks, and the loss is a sum
          total += loss.item()

          for row, i in enumerate(batch):
            values = lp[row, : lengths[i]].detach().float()
            # keep them finite, so a JSON client can carry them
            logprobs[i] = torch.nan_to_num(values, nan=0.0).clamp(-9999, 9999).cpu().numpy()

      if world > 1:
        for p in self.params[run].values() if self.lora and not forward_only else ():
          if p.grad is not None:  # FSDP doesn't manage adapters added after it wrapped the model
            dist.all_reduce(p.grad.div_(world))
        dist.all_gather_object(gathered := [None] * world, (total, custom_metrics, [(i, logprobs[i]) for i in mine]))
        total = sum(t for t, _, _ in gathered)
        custom_metrics = {}
        for _, cm, items in gathered:
          for mk, mv in cm.items():
            custom_metrics[mk] = custom_metrics.get(mk, 0.0) + mv
          for i, lp_i in items:
            logprobs[i] = lp_i
      metrics = {"loss:sum": total, "loss:mean": total / max(1, len(data))}
      for mk, mv in custom_metrics.items():
        metrics[mk] = mv / max(1, len(data)) if mk.endswith(":mean") else mv
      return logprobs, metrics
    except Exception:
      if self.state_revision != revision:
        self.needs_recovery.add(run)
        for p in self.params[run].values():
          p.grad = None
      raise

  def adam_for_run(self, run: str) -> torch.optim.AdamW:
    if run not in self.optimizers:
      params = list(self.params[run].values())
      self.optimizers[run] = torch.optim.AdamW(params, fused=bool(params and params[0].is_cuda))
    return self.optimizers[run]

  def optim_step(self, run: str, adam: dict) -> dict[str, float]:
    if run in self.needs_recovery:
      self.needs_recovery.remove(run)
      self.state_revision += 1
      raise GradientRecoveryError("a forward_backward failed after it began; accumulated gradients were discarded")
    self.activate_run(run)
    optimizer = self.adam_for_run(run)

    # every step brings its own hyperparameters, so a learning rate schedule just works
    for g in optimizer.param_groups:
      g["lr"], g["eps"] = adam.get("learning_rate", 1e-4), adam.get("eps", 1e-12)
      g["weight_decay"], g["betas"] = adam.get("weight_decay", 0.0), (adam.get("beta1", 0.9), adam.get("beta2", 0.95))

    max_norm = float(adam.get("grad_clip_norm") or math.inf)  # 0 means don't clip
    self.state_revision += 1  # clipping writes gradients in place, even if the subsequent Adam step fails
    grad_norm = torch.nn.utils.clip_grad_norm_(self.params[run].values(), max_norm).item()
    # moments on the host come back to the GPU, after freeing torch's cache to make room
    if not self.lora and torch.cuda.is_available() and any(not t.is_cuda for t in self.adam_moments()):
      torch.cuda.empty_cache()
      self.move_tensors(self.adam_moments(), "cuda")
    optimizer.step()
    optimizer.zero_grad()
    if not self.lora and not self.moments_fit():
      self.move_tensors(self.adam_moments(), "cpu")
    self.dirty.add(run)
    return {"grad_norm:mean": grad_norm}

  def training_state(self, run: str) -> tuple[dict[str, torch.Tensor], dict]:
    """A run's portable training checkpoint: fp32 master weights and named AdamW state, with no pickle."""
    self.activate_run(run)
    tensors, optim = {}, self.optimizers.get(run)
    for name, p in self.params[run].items():
      tensors[name] = full_tensor(p.detach())
      if p.grad is not None:
        tensors[f"{name}.grad"] = full_tensor(p.grad.detach())
      if optim and p in optim.state:
        for k in ("exp_avg", "exp_avg_sq", "step"):
          tensors[f"{name}.{k}"] = full_tensor(optim.state[p][k].detach())
    # the base model and the adapter's shape, for a client that resumes from this after its run is gone
    adapter = self.lm.peft_config[run] if self.lora else None
    made = sorted({t.rsplit(".", 1)[-1] for t in adapter.target_modules}) if adapter else []
    shape = {"base": self.base, "rank": adapter.r if adapter else 0, "targets": made}
    return tensors, {"optimizer": True, "needs_recovery": run in self.needs_recovery} | shape

  def sampler_weights(self, run: str) -> tuple[dict[str, torch.Tensor], dict]:
    """Sampler weights in the base model's compute dtype (bf16 on GPU), plus the config vLLM or PEFT reads."""
    lm = self.activate_run(run)
    prefix = "base_model.model." if self.lora else ""
    tensors = {f"{prefix}{name}": full_tensor(p.detach(), self.dtype) for name, p in self.params[run].items()}
    if self.lora:
      cfg = {k: sorted(v) if isinstance(v, set) else v for k, v in lm.peft_config[run].to_dict().items()}
    else:
      cfg = lm.config.to_dict()
    untouched = not self.lora and run not in self.dirty
    return tensors, {"base": self.base, "lora": self.lora, "optimizer": False, "untouched": untouched, "config": cfg}

  def restore_run(
    self, run: str, tensors: dict[str, torch.Tensor], meta: dict, optimizer: bool, gradients: bool = False
  ) -> None:
    self.activate_run(run)
    if optimizer and not meta.get("optimizer"):
      raise ValueError("checkpoint has no optimizer state")
    suffixes = (".exp_avg", ".exp_avg_sq", ".step", ".grad")
    weights = {k.removeprefix("base_model.model."): v for k, v in tensors.items() if not k.endswith(suffixes)}
    if not self.lora and "lm_head.weight" not in self.params[run]:
      weights.pop("lm_head.weight", None)  # tied to embed_tokens
    if weights.keys() != self.params[run].keys():
      raise ValueError("checkpoint does not fit this model")
    req_opt = optimizer and any(k.endswith(".step") for k in tensors)
    reqs = ("exp_avg", "exp_avg_sq", "step")
    for n, p in self.params[run].items():
      if weights[n].shape != p.shape or (req_opt and not all(f"{n}.{s}" in tensors for s in reqs)):
        raise ValueError(f"bad: {n}")
    self.state_revision += 1
    for name, p in self.params[run].items():
      p.data.copy_(like_param(weights[name], p))
      has_grad = gradients and f"{name}.grad" in tensors
      p.grad = like_param(tensors[f"{name}.grad"], p) if has_grad else None

    if gradients and meta.get("needs_recovery"):
      self.needs_recovery.add(run)
    else:
      self.needs_recovery.discard(run)
    self.pinned.clear()
    self.optimizers.pop(run, None)
    if req_opt:
      opt = self.adam_for_run(run)
      for name, p in self.params[run].items():
        opt.state[p] = {
          "exp_avg": like_param(tensors[f"{name}.exp_avg"].float(), p),
          "exp_avg_sq": like_param(tensors[f"{name}.exp_avg_sq"].float(), p),
          "step": tensors[f"{name}.step"].to(p.device if opt.defaults.get("fused") else "cpu", torch.float32),
        }
      if not self.lora:
        self.move_tensors(self.adam_moments(), "cpu")
    self.dirty.add(run)

  def moments_fit(self) -> bool:
    """Whether a full fine-tune's AdamW moments stay on the GPU between steps: when what's left free is at least as big as they are, so forward_backward keeps room. Otherwise they cross PCIe twice a step, 2.7 of a 2.8 s step for Gemma E2B."""
    if not torch.cuda.is_available():
      return True
    return free_memory() >= sum(nbytes(t) for t in self.adam_moments() if t.is_cuda)

  def adam_moments(self):
    states = (s for o in self.optimizers.values() for s in o.state.values())
    return (local_tensor(v) for s in states for v in s.values() if torch.is_tensor(v))

  def gpu_tensors(self, optim: bool = True):
    """Every tensor on the GPU: weights, buffers, gradients between forward_backward and optim_step, AdamW moments."""
    if self.lm is None:
      return
    yield from (local_tensor(p) for p in self.lm.parameters())
    yield from (local_tensor(b) for b in self.lm.buffers())
    yield from (local_tensor(p.grad) for p in self.lm.parameters() if p.grad is not None)
    if optim:
      yield from self.adam_moments()

  def move_tensors(self, tensors, device: str) -> None:
    tensors = list(tensors)
    if device == "cpu":
      cuda = [t for t in tensors if t.is_cuda]
      if need := [t for t in cuda if (b := self.pinned.get(id(t))) is None or (b.shape, b.dtype) != (t.shape, t.dtype)]:
        # 8-byte aligned so any dtype view starts clean
        slab, at = pinned_bytes(sum((nbytes(t) + 7) & ~7 for t in need)), 0
        for t in need:
          self.pinned[id(t)] = slab[at : at + nbytes(t)].view(t.dtype).view(t.shape)
          at += (nbytes(t) + 7) & ~7
    for t in tensors:
      if device == "cpu" and t.is_cuda:
        buf = self.pinned[id(t)]
        buf.copy_(t, non_blocking=True)
        t.data = buf
      elif device == "cuda" and (t.is_pinned() or id(t) in self.pinned):
        t.data = t.data.to("cuda", non_blocking=True)
    if self.lm is not None and dist.is_initialized():
      self.lm._apply(lambda t: t)

    if torch.cuda.is_available():
      torch.cuda.synchronize()
      if device == "cpu":
        torch.cuda.empty_cache()
        for k in set(self.pinned) - {id(x) for x in self.gpu_tensors()}:
          del self.pinned[k]

  def park_on_host(self) -> None:
    """Copy every GPU tensor to pinned host memory and free the GPU, for another trainer's turn. resume_on_gpu() undoes it."""
    self.move_tensors(self.gpu_tensors(), "cpu")
    if dist.is_initialized():
      dist.barrier()  # every rank has freed its GPU before rank 0 tells the node

  def resume_on_gpu(self) -> None:
    self.move_tensors(self.gpu_tensors(optim=self.lora), "cuda")

  def delete_run(self, run: str) -> None:
    lm = self.activate_run(run)
    self.dirty.discard(run)
    self.needs_recovery.discard(run)
    if self.lora:
      lm.delete_adapter(run)
    else:
      self.lm = None
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del self.params[run]
    self.optimizers.pop(run, None)
    for k in set(self.pinned) - {id(x) for x in self.gpu_tensors()}:
      del self.pinned[k]
