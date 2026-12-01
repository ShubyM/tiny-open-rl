"""Synchronous PyTorch/PEFT/FSDP2 trainer process: RL losses, FX custom losses, Model, and Trainer IPC loop."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import operator
import os
import sys
import time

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

from tinyrl import store as store_mod
from tinyrl import types as T
from tinyrl import wire
from tinyrl.store import Store, nbytes, pinned_bytes
from tinyrl.types import Checkpoint, Cmd, Effect, Op, Reply, check, getenv, safe_getattr, span

LigerFusedLinearCrossEntropyLoss = apply_liger = None
with contextlib.suppress(ImportError):
  logging.getLogger("liger_kernel").setLevel(logging.ERROR)
  from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
  from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance as apply_liger

TOKEN_BUDGET, MAX_TOKEN_BUDGET = getenv("TOKEN_BUDGET", 0), 16384
CHUNK, GRAD_CKPT = getenv("CHUNK", 1024), getenv("GRAD_CKPT", -1)


def _check_keys(cfg: dict, allowed: set[str]) -> None:
  check(not (bad := set(cfg) - allowed), f"unknown config keys: {bad}")


def _zero_bad(t: torch.Tensor) -> torch.Tensor:
  return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def cross_entropy(lp, w, slp, adv, cfg, **_):
  return -lp * w


def importance_sampling(lp, w, slp, adv, cfg, **_):
  return _zero_bad(-(lp - slp).clamp(-20, 20).exp() * adv * w)


def ppo(lp, w, slp, adv, cfg, **_):
  _check_keys(cfg, {"clip_range", "kl_coeff", "clip_low_threshold", "clip_high_threshold"})
  c, kl = cfg.get("clip_range", 0.2), cfg.get("kl_coeff", 0.0)
  lo, hi = cfg.get("clip_low_threshold", 1 - c), cfg.get("clip_high_threshold", 1 + c)
  lr = (lp - slp).clamp(-20, 20)
  r = lr.exp()
  return -(torch.min(r * adv, r.clamp(lo, hi) * adv) - kl * ((r - 1) - lr)) * w


def cispo(lp, w, slp, adv, cfg, **_):
  _check_keys(cfg, {"clip_low_threshold", "clip_high_threshold"})
  lo, hi = float(cfg.get("clip_low_threshold", 0.0)), float(cfg.get("clip_high_threshold", 4.0))
  return _zero_bad(-(lp - slp).clamp(-20, 20).exp().clamp(lo, hi).detach() * adv * lp * w)


def dro(lp, w, slp, adv, cfg, **_):
  _check_keys(cfg, {"beta"})
  return -(lp * adv - 0.5 * float(cfg.get("beta", 0.05)) * (lp - slp) ** 2) * w


def gspo(lp, w, slp, adv, cfg, *, sequence_ratio_mask=None, **_):
  _check_keys(cfg, {"clip_low_threshold", "clip_high_threshold"})
  lo, hi = float(cfg.get("clip_low_threshold", 1 - 3e-4)), float(cfg.get("clip_high_threshold", 1 + 4e-4))
  mask = (w != 0 if sequence_ratio_mask is None else sequence_ratio_mask != 0).float()
  mean_lr = ((lp - slp) * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1.0)
  sr = (mean_lr.detach() + (lp - lp.detach())).clamp(-20, 20).exp()
  return _zero_bad(-torch.min(sr * adv, sr.clamp(lo, hi) * adv) * w)


def stable_reinforce(lp, w, slp, adv, cfg, *, train_head_logp=None, samp_head_logp=None, sampled_mask=None, **_):
  _check_keys(cfg, {"kl_coeff", "kl_estimator", "tis_cap"})
  kl_c, kl_est, cap = float(cfg.get("kl_coeff", 0.01)), cfg.get("kl_estimator", "k1"), float(cfg.get("tis_cap", 2.0))
  check(math.isfinite(kl_c) and kl_c >= 0, f"kl_coeff must be finite and >= 0, got {kl_c}")
  check(kl_est in ("k1", "k3"), f"unknown kl_estimator {kl_est!r}, expected 'k1' or 'k3'")
  check(math.isfinite(cap) and cap > 0, f"tis_cap must be finite and > 0, got {cap}")
  lr = (lp - slp).clamp(-20, 20)
  r, mask, corr = lr.exp(), (torch.ones_like(lp) if sampled_mask is None else sampled_mask), 0.0
  if train_head_logp is not None and samp_head_logp is not None:
    valid = samp_head_logp > (wire.MASK_LOGPROB + 1.0)
    qh, ph = torch.where(valid, samp_head_logp.exp(), 0.0), torch.where(valid, train_head_logp.detach().exp(), 0.0)
    diff = train_head_logp.detach() - torch.where(valid, samp_head_logp, 0.0)
    hw = torch.where(valid, diff.clamp(-20, 20).exp().clamp(max=cap), 0.0)
    qt, pt = (1.0 - qh.sum(-1, keepdim=True)).clamp(min=0.0), (1.0 - ph.sum(-1, keepdim=True)).clamp(min=0.0)
    tscale = torch.where(pt > 1e-12, (cap * qt / pt.clamp(min=1e-12)).clamp(max=1.0), (qt > 1e-12).to(qt.dtype))
    corr = ((qh * hw - tscale * ph).detach() * torch.where(valid, train_head_logp, 0.0)).sum(-1) * mask
  pg, kl = -adv * (r.clamp(max=cap).detach() * lp - corr), (-lr if kl_est == "k1" else (r - 1.0) - lr) * mask
  return _zero_bad((pg + kl_c * kl) * w)


LOSSES = {f.__name__: f for f in (cross_entropy, importance_sampling, ppo, cispo, dro, gspo, stable_reinforce)}
_CUSTOM_ROOTS = {"torch": torch, "math": math, "operator": operator, "_operator": operator}
_TORCH_ENUMS = (torch.dtype, torch.layout, torch.memory_format)


def _resolve_custom_fn(target: str):
  T.validate_custom_loss_fn(target)
  if target == "builtins.getattr":
    return safe_getattr
  head, *parts = target.split(".")
  obj = _CUSTOM_ROOTS[head]
  for part in parts:
    obj = getattr(obj, part)
  check(callable(obj), f"custom loss target {target!r} is not callable")
  return obj


def _torch_enum(kind: str, name: str):
  val = safe_getattr(torch, name)
  check(isinstance(val, _TORCH_ENUMS), f"invalid custom loss {kind} {name!r}")
  return val


def _decode_arg(arg, env: dict):
  if isinstance(arg, list):
    return [_decode_arg(a, env) for a in arg]
  if not isinstance(arg, dict) or len(arg) != 1:
    return arg
  k, v = next(iter(arg.items()))
  if k == "ref":
    return env[v]
  if k in ("tuple", "slice"):
    items = [_decode_arg(a, env) for a in v]
    return tuple(items) if k == "tuple" else slice(*items)
  if k == "dict":
    return {dk: _decode_arg(dv, env) for dk, dv in v.items()}
  if k in ("dtype", "layout", "memory_format"):
    return _torch_enum(k, v)
  if k in ("ellipsis", "float", "device"):
    return Ellipsis if k == "ellipsis" else (float(v) if k == "float" else torch.device(v))
  raise ValueError(f"unsupported custom loss argument encoding {k!r}")


def eval_custom_loss(spec: dict, logprobs: torch.Tensor, datum_inputs: dict[str, torch.Tensor]):
  env: dict = {}
  for node in spec["graph"]["nodes"]:
    op, name, target = node["op"], node["name"], node["target"]
    args = [_decode_arg(a, env) for a in node.get("args", ())]
    kwargs = {k: _decode_arg(v, env) for k, v in node.get("kwargs", {}).items()}
    if op == "placeholder":
      env[name] = logprobs if target == "logprobs" else datum_inputs[target]
    elif op == "call_function":
      env[name] = _resolve_custom_fn(target)(*args, **kwargs)
    elif op == "call_method":
      T.validate_custom_loss_method(target)
      check(hasattr(torch.Tensor, target), f"disallowed custom loss method {target!r}")
      env[name] = getattr(args[0], target)(*args[1:], **kwargs)
    elif op == "output":
      res = args[0]
      ok_t = isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict)
      check(ok_t, "custom loss must return (scalar_loss, metrics_dict)")
      loss, metrics = res
      check(
        isinstance(loss, torch.Tensor) and loss.ndim == 0,
        f"custom loss must return a scalar tensor, got {type(loss).__name__}",
      )
      return loss, {k: float(v.detach().item() if isinstance(v, torch.Tensor) else v) for k, v in metrics.items()}
    else:
      raise ValueError(f"disallowed custom loss op {op!r}")
  raise ValueError("custom loss graph missing output node")


def free_memory(device: torch.device | None = None) -> int:
  return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def token_budget(lm: PreTrainedModel) -> int:
  if TOKEN_BUDGET or lm.device.type != "cuda":
    return TOKEN_BUDGET or MAX_TOKEN_BUDGET
  cfg, scale = lm.config.get_text_config(), 6 if getattr(lm, "is_gradient_checkpointing", False) else 64
  per_tok = scale * cfg.num_hidden_layers * cfg.hidden_size * lm.dtype.itemsize
  return min(MAX_TOKEN_BUDGET, int(free_memory(lm.device) / 2 / per_tok))


def batches(lengths: list[int], budget: int) -> list[list[int]]:
  passes: list[list[int]] = []
  for i in sorted(range(len(lengths)), key=lengths.__getitem__):
    if passes:
      cur = passes[-1]
      padded, real = lengths[i] * (len(cur) + 1), lengths[i] + sum(lengths[j] for j in cur)
      if padded <= budget and padded - real <= padded / 4:
        cur.append(i)
        continue
    passes.append([i])
  return passes


def pad(rows: list[np.ndarray], lengths: list[int], dtype, device: torch.device, fill=0) -> torch.Tensor:
  width = -(-max(lengths) // 128) * 128 if device.type == "cuda" else max(lengths)
  out = np.full((len(rows), width, *rows[0].shape[1:]), fill, dtype)
  for i, (row, n) in enumerate(zip(rows, lengths)):
    out[i, :n] = row[:n]
  return torch.from_numpy(out).to(device)


def align_stability(data: list[wire.Datum], lengths: list[int], stability: dict[str, bytes] | None):
  unpacked = {sid: wire.unpack_stability(raw) for sid, raw in (stability or {}).items()}
  k = max((ids.shape[1] for ids, _ in unpacked.values()), default=1)
  all_ids, all_lps, all_mask = [], [], []
  for d, n in zip(data, lengths):
    has_samp = d.model_spans and d.loss_spans and any(s.kind == "sampled" for s in d.loss_spans)
    check(has_samp, "stable_reinforce requires model_input_spans and at least one SampledProvenanceSpan")
    ids, lps = np.zeros((n, k), np.int64), np.full((n, k), wire.MASK_LOGPROB, np.float32)
    mask, pos = np.zeros(n, np.float32), 0
    for s in d.loss_spans:
      end = min(pos + s.length, n)
      if s.kind == "sampled":
        check(s.offset == 0, f"SampledProvenanceSpan offset must be 0, got {s.offset}")
        rec = unpacked.get(s.sequence_id)
        check(
          rec is not None,
          f"no stability info for sequence_id {s.sequence_id!r}; sample with record_stability_info=True",
        )
        s_ids, s_lps = rec
        check(
          s.length == len(s_ids),
          f"SampledProvenanceSpan length {s.length} != sequence {s.sequence_id!r} length {len(s_ids)}",
        )
        if (take := max(0, end - pos)) > 0:
          ids[pos:end, : s_ids.shape[1]], lps[pos:end, : s_lps.shape[1]] = s_ids[:take], s_lps[:take]
          mask[pos:end] = 1.0
      pos += s.length
    adv = d.inputs.get("advantages")
    ok_adv = adv is None or not np.any((adv[:n] != 0) & (mask == 0))
    check(ok_adv, "every token with nonzero advantage must fall under a SampledProvenanceSpan")
    all_ids.append(ids)
    all_lps.append(lps)
    all_mask.append(mask)
  return all_ids, all_lps, all_mask


def target_logprobs(lm: PreTrainedModel, ids: torch.Tensor, targets: torch.Tensor, topk_ids=None):
  hidden = lm(ids, use_cache=False, logits_to_keep=1, output_hidden_states=True).hidden_states[-1].flatten(0, 1)
  head = lm.get_output_embeddings()
  softcap = getattr(lm.config.get_text_config(), "final_logit_softcapping", None)
  use_liger = topk_ids is None and targets.ndim == 2 and lm.device.type == "cuda"
  if use_liger and type(head) is torch.nn.Linear and LigerFusedLinearCrossEntropyLoss:
    b = head.bias.to(hidden.dtype) if head.bias is not None else None
    fn = LigerFusedLinearCrossEntropyLoss(reduction="none", softcap=softcap)
    return -fn(head.weight.to(hidden.dtype), hidden, targets.flatten(), b).view(targets.shape)

  def chunk_lp(h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    logits = head(h)
    logits = (torch.tanh(logits / softcap) * softcap if softcap else logits).float()
    return logits.gather(-1, g) - logits.logsumexp(-1, keepdim=True)

  flat_t = targets.reshape(-1, 1 if targets.ndim == 2 else targets.shape[-1])
  gather = flat_t if topk_ids is None else torch.cat([flat_t, topk_ids.reshape(-1, topk_ids.shape[-1])], dim=-1)
  pairs = zip(hidden.split(CHUNK), gather.split(CHUNK))
  out = torch.cat([checkpoint(chunk_lp, h, g, use_reentrant=False) for h, g in pairs])
  if topk_ids is None:
    return out.view(targets.shape)
  return out[:, 0].view(targets.shape), out[:, 1:].view(*targets.shape, topk_ids.shape[-1])


def local_tensor(t: torch.Tensor) -> torch.Tensor:
  return t._local_tensor if isinstance(t, DTensor) else t


def full_tensor(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
  if not isinstance(t, DTensor):
    return t.to(dtype) if dtype else t
  if not t._local_tensor.is_cuda:
    loc = t._local_tensor.to(dtype) if dtype else t._local_tensor
    mesh = DeviceMesh.from_group(t.device_mesh.get_group(), "cpu")
    return DTensor.from_local(loc, mesh, t.placements, shape=t.shape, stride=t.stride()).full_tensor()
  return (t.to(dtype) if dtype else t).full_tensor()


def like_param(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
  return distribute_tensor(t.to(p.device), p.device_mesh, p.placements) if isinstance(p, DTensor) else t.to(p.device)


def load(name: str) -> PreTrainedModel:
  name = store_mod.local(name)
  cls = getattr(transformers, (AutoConfig.from_pretrained(name).architectures or [""])[0], AutoModelForCausalLM)
  cuda = torch.cuda.is_available()
  kw = {"dtype": torch.bfloat16 if cuda else torch.float32}
  if cuda and not dist.is_initialized():
    kw["device_map"] = {"": torch.cuda.current_device()}
  lm = cls.from_pretrained(name, **kw)
  with contextlib.suppress(ImportError, ValueError):
    text = getattr(lm, "language_model", None) or getattr(getattr(lm, "model", None), "language_model", None) or lm
    text.set_attn_implementation("flash_attention_4")
    for layer in [m for m in text.modules() if getattr(m, "head_dim", 0) > 128 and m.head_dim != 256]:
      layer.config = copy.copy(layer.config)
      layer.config._attn_implementation = "sdpa"
  return lm


def lora_targets(lm: PreTrainedModel, config: dict) -> list[str]:
  targets = ["q_proj", "k_proj", "v_proj", "o_proj"] if config.get("train_attn", True) else []
  if config.get("train_mlp", True):
    targets += ["gate_proj", "up_proj", "down_proj"]
  if config.get("train_unembed", True) and not getattr(lm.config.get_text_config(), "tie_word_embeddings", False):
    targets.append("lm_head")
  mods = lm.named_modules()
  return [
    n for n, m in mods if n.rsplit(".", 1)[-1] in targets and isinstance(getattr(m, "base_layer", m), torch.nn.Linear)
  ]


class GradientRecoveryError(RuntimeError):
  pass


class Model:
  def __init__(self, load_fn=load):
    self.load, self.lm, self.base, self.lora, self.dtype = load_fn, None, "", True, torch.float32
    self.params, self.optimizers, self.pinned = {}, {}, {}
    self.dirty, self.needs_recovery, self.state_revision = set(), set(), 0

  def create_run(self, run: str, base: str, rank: int, config: dict) -> None:
    if self.lm is None:
      self.lm, self.base, self.lora = self.load(base), base, rank > 0
      if hasattr(inner := getattr(self.lm, "model", None), "language_model"):
        for c in [c for c, _ in inner.named_children() if c != "language_model"]:
          setattr(inner, c, None)
      self.dtype = self.lm.dtype
      if not self.lora:
        self.lm.float()
      cuda = self.lm.device.type == "cuda"
      big_gpu = self.lora and cuda and torch.cuda.get_device_properties(self.lm.device).total_memory >= 2**36
      if bool(GRAD_CKPT) if GRAD_CKPT >= 0 else not big_gpu:
        self.lm.gradient_checkpointing_enable()
        if self.lora:
          self.lm.enable_input_require_grads()
      if dist.is_initialized() and self.lora:
        if torch.cuda.is_available():
          self.lm.to(torch.cuda.current_device())
      elif dist.is_initialized():
        mp = MixedPrecisionPolicy(reduce_dtype=torch.float32)
        for layer in [m for m in self.lm.modules() if type(m).__name__ in (self.lm._no_split_modules or ())]:
          fully_shard(layer, mp_policy=mp)
        fully_shard(self.lm, mp_policy=mp)
      if cuda and apply_liger:
        apply_liger(model=self.lm, cross_entropy=False, fused_linear_cross_entropy=False)
    same = base == self.base and (rank > 0) == self.lora
    check(same, f"this trainer does {'lora' if self.lora else 'full'} fine-tuning of {self.base}")
    if config.get("seed") is not None:
      torch.manual_seed(config["seed"])
    if not self.lora:
      first = next(iter(self.params), "")
      check(not self.params, f"a full fine-tune has its trainer to itself, and {first} is on this one")
      self.params[run] = {n: p.requires_grad_() for n, p in self.lm.named_parameters()}
    else:
      alpha, drop = config.get("lora_alpha", 16), config.get("lora_dropout", 0.05)
      cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=drop, target_modules=lora_targets(self.lm, config))
      with torch.device(self.lm.device):
        self.lm.add_adapter(cfg, adapter_name=run)
      infix = f".{run}."
      self.params[run] = {n.replace(infix, "."): p for n, p in self.lm.named_parameters() if infix in n}
      for p in self.params[run].values():
        p.data = p.data.float()
        if dist.is_initialized():
          dist.broadcast(p.data, src=0)
    self.state_revision += 1

  def activate_run(self, run: str) -> PreTrainedModel:
    if self.lm is None or run not in self.params:
      raise KeyError(f"model {run} is not on this trainer, it was deleted or its trainer restarted")
    if self.lora:
      self.lm.set_adapter(run)
    return self.lm

  def forward_backward(self, run, data, loss_fn, config, forward_only, stability=None, custom_loss=None):
    check(loss_fn != "custom" or custom_loss is not None, "custom loss_fn requires a registered loss_id")
    check(loss_fn == "custom" or loss_fn in LOSSES, f"unknown loss_fn {loss_fn}, this trainer has {', '.join(LOSSES)}")
    lengths = [min(len(d.tokens), len(d.inputs["target_tokens"])) for d in data]
    if loss_fn == "gspo":
      for d, n in zip(data, lengths):
        m = d.inputs.get("sequence_ratio_mask")
        check(m is None or np.any(m[:n] != 0), "gspo sequence_ratio_mask must mark at least one token")
    stab = align_stability(data, lengths, stability) if loss_fn == "stable_reinforce" else None
    lm = self.activate_run(run).train(not forward_only)
    logprobs, total, custom_metrics, rev = [np.zeros(0, np.float32)] * len(data), 0.0, {}, self.state_revision
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    mine = sorted(range(len(lengths)), key=lengths.__getitem__)[rank::world]
    passes = [[mine[j] for j in p] for p in batches([lengths[i] for i in mine], token_budget(lm))]
    if world > 1:
      dist.all_gather_object(counts := [0] * world, len(passes))
    steps, gpu = (max(counts) if world > 1 else len(passes)), lm.device.type == "cuda"
    d_in0 = {"weights": np.zeros(1, np.float32)}
    if data and data[0].inputs["target_tokens"].ndim == 2:
      d_in0["target_tokens"] = np.zeros((1, data[0].inputs["target_tokens"].shape[1]), np.int64)
    dummy = wire.Datum(np.zeros(1, np.int32), d_in0)

    def add_metrics(src: dict) -> None:
      for mk, mv in src.items():
        custom_metrics[mk] = custom_metrics.get(mk, 0.0) + mv

    try:
      with torch.set_grad_enabled(not forward_only), disable_input_dtype_casting(lm, active=gpu):
        for step in range(steps):
          batch = passes[step] if step < len(passes) else []
          seq, blens = [data[i] for i in batch] or [dummy], [lengths[i] for i in batch] or [1]

          def _pad(rows, dt=np.float32, fill=0, bl=blens):
            return pad(rows, bl, dt, lm.device, fill)

          def col(name, default, dt=np.float32, sq=seq, bl=blens):
            return pad([d.inputs.get(name, np.full(n, default)) for d, n in zip(sq, bl)], bl, dt, lm.device)

          ids = _pad([d.tokens for d in seq], np.int64)
          is_c = loss_fn == "custom"
          targets = (
            _pad([d.inputs["target_tokens"] for d in seq], np.int64) if is_c else col("target_tokens", 0, np.int64)
          )
          extra = {}
          if not is_c and any("sequence_ratio_mask" in d.inputs for d in seq):
            extra["sequence_ratio_mask"] = col("sequence_ratio_mask", 0.0)
          topk_ids = None
          if stab is not None:
            k = stab[0][0].shape[1] if stab[0] else 1
            topk_ids = _pad([stab[0][i] for i in batch] or [np.zeros((1, k), np.int64)], np.int64)
            z_lp = np.full((1, k), wire.MASK_LOGPROB, np.float32)
            extra["samp_head_logp"] = _pad([stab[1][i] for i in batch] or [z_lp], np.float32, wire.MASK_LOGPROB)
            extra["sampled_mask"] = _pad([stab[2][i] for i in batch] or [np.zeros(1, np.float32)])
          with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=gpu):
            res = target_logprobs(lm, ids, targets, topk_ids)
          lp, extra["train_head_logp"] = res if topk_ids is not None else (res, None)
          if is_c:
            loss = lp.sum() * 0.0
            in_names = [inp["name"] for inp in custom_loss["inputs"] if inp["name"] != "logprobs"]
            for row, i in enumerate(batch):
              d_in = {nm: torch.from_numpy(np.array(data[i].inputs[nm], copy=True)).to(lm.device) for nm in in_names}
              d_loss, dm = eval_custom_loss(custom_loss, lp[row, : lengths[i]], d_in)
              loss = d_loss if row == 0 else loss + d_loss
              add_metrics(dm)
          else:
            w_t, slp_t, adv_t = col("weights", 1.0), col("logprobs", 0.0), col("advantages", 0.0)
            loss = LOSSES[loss_fn](lp, w_t, slp_t, adv_t, config, **extra).sum()
          if not forward_only:
            self.state_revision += 1
            (loss * world).backward()
          total += loss.item()
          for row, i in enumerate(batch):
            row_lp = lp[row, : lengths[i]].detach().float()
            logprobs[i] = torch.nan_to_num(row_lp, nan=0.0).clamp(-9999, 9999).cpu().numpy()
      if world > 1:
        for p in self.params[run].values() if self.lora and not forward_only else ():
          if p.grad is not None:
            dist.all_reduce(p.grad.div_(world))
        payload = (total, custom_metrics, [(i, logprobs[i]) for i in mine])
        dist.all_gather_object(gathered := [None] * world, payload)
        total, custom_metrics = sum(t for t, _, _ in gathered), {}
        for _, cm, items in gathered:
          add_metrics(cm)
          for i, lp_i in items:
            logprobs[i] = lp_i
      n_dat = max(1, len(data))
      cm_out = {mk: mv / n_dat if mk.endswith(":mean") else mv for mk, mv in custom_metrics.items()}
      return logprobs, {"loss:sum": total, "loss:mean": total / n_dat} | cm_out
    except Exception:
      if self.state_revision != rev:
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
    opt = self.adam_for_run(run)
    for g in opt.param_groups:
      g["lr"], g["eps"] = adam.get("learning_rate", 1e-4), adam.get("eps", 1e-12)
      g["weight_decay"] = adam.get("weight_decay", 0.0)
      g["betas"] = (adam.get("beta1", 0.9), adam.get("beta2", 0.95))
    self.state_revision += 1
    clip = float(adam.get("grad_clip_norm") or math.inf)
    grad_norm = torch.nn.utils.clip_grad_norm_(self.params[run].values(), clip).item()
    if not self.lora and torch.cuda.is_available() and any(not t.is_cuda for t in self.adam_moments()):
      torch.cuda.empty_cache()
      self.move_tensors(self.adam_moments(), "cuda")
    opt.step()
    opt.zero_grad()
    if not self.lora and torch.cuda.is_available():
      if free_memory() < sum(nbytes(t) for t in self.adam_moments() if t.is_cuda):
        self.move_tensors(self.adam_moments(), "cpu")
    self.dirty.add(run)
    return {"grad_norm:mean": grad_norm}

  def training_state(self, run: str):
    self.activate_run(run)
    tensors, opt = {}, self.optimizers.get(run)
    for name, p in self.params[run].items():
      tensors[name] = full_tensor(p.detach())
      if p.grad is not None:
        tensors[f"{name}.grad"] = full_tensor(p.grad.detach())
      if opt and p in opt.state:
        for k in ("exp_avg", "exp_avg_sq", "step"):
          tensors[f"{name}.{k}"] = full_tensor(opt.state[p][k].detach())
    adapter = self.lm.peft_config[run] if self.lora else None
    made = sorted({t.rsplit(".", 1)[-1] for t in adapter.target_modules}) if adapter else []
    meta = {"optimizer": True, "needs_recovery": run in self.needs_recovery, "base": self.base}
    return tensors, meta | {"rank": adapter.r if adapter else 0, "targets": made}

  def sampler_weights(self, run: str):
    lm = self.activate_run(run)
    prefix = "base_model.model." if self.lora else ""
    tensors = {f"{prefix}{n}": full_tensor(p.detach(), self.dtype) for n, p in self.params[run].items()}
    if self.lora:
      cfg = {k: sorted(v) if isinstance(v, set) else v for k, v in lm.peft_config[run].to_dict().items()}
    else:
      cfg = lm.config.to_dict()
    meta = {"base": self.base, "lora": self.lora, "optimizer": False}
    return tensors, meta | {"untouched": not self.lora and run not in self.dirty, "config": cfg}

  def restore_run(self, run: str, tensors: dict, meta: dict, optimizer: bool, gradients: bool = False) -> None:
    self.activate_run(run)
    check(not optimizer or meta.get("optimizer"), "checkpoint has no optimizer state")
    suffixes = (".exp_avg", ".exp_avg_sq", ".step", ".grad")
    weights = {k.removeprefix("base_model.model."): v for k, v in tensors.items() if not k.endswith(suffixes)}
    if not self.lora and "lm_head.weight" not in self.params[run]:
      weights.pop("lm_head.weight", None)
    check(weights.keys() == self.params[run].keys(), "checkpoint does not fit this model")
    req_opt, reqs = optimizer and any(k.endswith(".step") for k in tensors), ("exp_avg", "exp_avg_sq", "step")
    for n, p in self.params[run].items():
      check(weights[n].shape == p.shape and (not req_opt or all(f"{n}.{s}" in tensors for s in reqs)), f"bad: {n}")
    self.state_revision += 1
    for n, p in self.params[run].items():
      p.data.copy_(like_param(weights[n], p))
      p.grad = like_param(tensors[f"{n}.grad"], p) if (gradients and f"{n}.grad" in tensors) else None
    (self.needs_recovery.add if (gradients and meta.get("needs_recovery")) else self.needs_recovery.discard)(run)
    self.pinned.clear()
    self.optimizers.pop(run, None)
    if req_opt:
      opt = self.adam_for_run(run)
      for n, p in self.params[run].items():
        sdev = p.device if opt.defaults.get("fused") else "cpu"
        m1, m2 = like_param(tensors[f"{n}.exp_avg"].float(), p), like_param(tensors[f"{n}.exp_avg_sq"].float(), p)
        opt.state[p] = {"exp_avg": m1, "exp_avg_sq": m2, "step": tensors[f"{n}.step"].to(sdev, torch.float32)}
      if not self.lora:
        self.move_tensors(self.adam_moments(), "cpu")
    self.dirty.add(run)

  def adam_moments(self):
    for o in self.optimizers.values():
      for s in o.state.values():
        for v in s.values():
          if torch.is_tensor(v):
            yield local_tensor(v)

  def gpu_tensors(self, optim: bool = True):
    if self.lm is None:
      return
    yield from (local_tensor(p) for p in self.lm.parameters())
    yield from (local_tensor(b) for b in self.lm.buffers())
    yield from (local_tensor(p.grad) for p in self.lm.parameters() if p.grad is not None)
    if optim:
      yield from self.adam_moments()

  def _prune_pinned(self) -> None:
    for k in set(self.pinned) - {id(x) for x in self.gpu_tensors()}:
      del self.pinned[k]

  def move_tensors(self, tensors, device: str) -> None:
    tensors = list(tensors)
    if device == "cpu":

      def stale(t):
        return t.is_cuda and ((b := self.pinned.get(id(t))) is None or (b.shape, b.dtype) != (t.shape, t.dtype))

      if need := [t for t in tensors if stale(t)]:
        slab, at = pinned_bytes(sum((nbytes(t) + 7) & ~7 for t in need)), 0
        for t in need:
          self.pinned[id(t)] = slab[at : at + nbytes(t)].view(t.dtype).view(t.shape)
          at += (nbytes(t) + 7) & ~7
    for t in tensors:
      if device == "cpu" and t.is_cuda:
        self.pinned[id(t)].copy_(t, non_blocking=True)
        t.data = self.pinned[id(t)]
      elif device == "cuda" and (t.is_pinned() or id(t) in self.pinned):
        t.data = t.data.to("cuda", non_blocking=True)
    if self.lm is not None and dist.is_initialized():
      self.lm._apply(lambda t: t)
    if torch.cuda.is_available():
      torch.cuda.synchronize()
      if device == "cpu":
        torch.cuda.empty_cache()
        self._prune_pinned()

  def park_on_host(self) -> None:
    self.move_tensors(self.gpu_tensors(), "cpu")
    if dist.is_initialized():
      dist.barrier()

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
    self._prune_pinned()


RECOVERABLE_ERRORS = (ValueError, KeyError, GradientRecoveryError)


def ok(body: dict) -> Reply:
  return Reply(True, wire.JSON, json.dumps(body).encode())


def serve_follower(model: Model) -> None:
  while True:
    dist.broadcast_object_list(msg := [None], src=0)
    with contextlib.suppress(*RECOVERABLE_ERRORS):
      getattr(model, msg[0][0])(*msg[0][1])


class Trainer:
  def __init__(self, model: Model | None = None, store: Store | None = None):
    self.model, self.store = Model() if model is None else model, Store() if store is None else store
    self.world_size = int(os.environ.get("WORLD_SIZE", 1))

  def call_model(self, method: str, *args):
    try:
      if self.world_size > 1:
        dist.broadcast_object_list([(method, args)], src=0)
      with span(f"model.{method}"):
        return getattr(self.model, method)(*args)
    except Exception as e:
      if self.world_size > 1 and not isinstance(e, RECOVERABLE_ERRORS):
        os._exit(1)
      raise

  def save(self, run: str, uri: str, sampler=False, ttl_seconds=None, owned=False, version=None) -> Checkpoint:
    tensors, meta = self.call_model("sampler_weights" if sampler else "training_state", run)
    ver, size, now = self.store.put(tensors, meta, version=version), sum(map(nbytes, tensors.values())), time.time()
    exp = now + ttl_seconds if ttl_seconds else None
    return Checkpoint(uri, ver, size, now, exp, bool(owned), Checkpoint.model_info(meta))

  def load_run(self, run: str, version: str | None, optimizer: bool, gradients: bool) -> None:
    self.call_model("restore_run", run, *self.store.get(version), optimizer, gradients)

  def read_stability(self, slices: dict | None) -> dict[str, bytes] | None:
    if not slices:
      return None
    blobs = {ref: self.store.get_blob(ref) for ref in {r for r, _, _ in slices.values()}}
    return {sid: blobs[ref][off : off + ln] for sid, (ref, off, ln) in slices.items()}

  @span("trainer.execute")
  def execute(self, cmd: Cmd, run=None, snapshot=None, version=None) -> tuple[Reply, Effect]:
    reply, ckpt, created, rev = None, None, False, None
    try:
      if cmd.op != Op.CREATE_MODEL and cmd.run not in self.model.params:
        if cmd.op == Op.DELETE_MODEL:
          return ok({"type": cmd.op, "model_id": cmd.run}), Effect()
        if not snapshot and cmd.op != Op.LOAD_WEIGHTS:
          raise KeyError(f"model {cmd.run} lost its unsaved steps when its trainer stopped; call load_state")
        if run is None:
          raise KeyError(f"no training run {cmd.run}")
        self.call_model("create_run", cmd.run, run.base, run.rank, run.lora)
        created = True
        if snapshot and cmd.op != Op.LOAD_WEIGHTS:
          self.load_run(cmd.run, snapshot, optimizer=True, gradients=True)
          created = False
      rev = self.model.state_revision
      if cmd.op == Op.FORWARD_BACKWARD:
        req = wire.parse(cmd.body)
        lfn, lcfg = req.loss_fn or "cross_entropy", wire.loss_config(req)
        stab = self.read_stability(cmd.stability)
        out = self.call_model(
          "forward_backward", cmd.run, wire.datums(req), lfn, lcfg, req.forward_only, stab, cmd.custom_loss
        )
        reply = Reply(True, wire.PROTO, wire.output(*out))
      else:
        args = json.loads(cmd.body)
        if cmd.op == Op.CREATE_MODEL:
          self.call_model("create_run", cmd.run, args["base_model"], args["rank"], args["lora"])
        elif cmd.op == Op.OPTIM_STEP:
          reply = ok({"type": cmd.op, "metrics": self.call_model("optim_step", cmd.run, args["adam_params"])})
        elif cmd.op in (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_FOR_SAMPLER, Op.SAVE_WEIGHTS_EXTERNAL):
          is_s, ttl, own = cmd.op != Op.SAVE_WEIGHTS, args.get("ttl_seconds"), args.get("owned", False)
          ckpt = self.save(cmd.run, args["uri"], is_s, ttl, own, version)
        elif cmd.op == Op.LOAD_WEIGHTS:
          self.load_run(cmd.run, version, optimizer=args["optimizer"], gradients=False)
        elif cmd.op == Op.DELETE_MODEL:
          self.drop_run(cmd.run)
        else:
          raise ValueError(f"unknown op {cmd.op}")
        if reply is None:
          body = {"type": cmd.op, "model_id": cmd.run} | ({"path": args["uri"]} if "uri" in args else {})
          if "sampling_session_id" in args:
            body["sampling_session_id"] = args["sampling_session_id"]
          reply = ok(body)
    except Exception as e:
      if created:
        self.drop_run(cmd.run)
      reply = Reply.error(e)
    loaded = cmd.run in self.model.params
    mut = loaded and rev is not None and self.model.state_revision != rev
    return reply, Effect(loaded, mut, loaded and cmd.op == Op.FORWARD_BACKWARD and reply.ok, ckpt)

  def save_run(self, run: str, version: str) -> str | None:
    if run not in self.model.params:
      return None
    return self.store.put(*self.call_model("training_state", run), version=version)

  def drop_run(self, run: str) -> None:
    if run in self.model.params:
      self.call_model("delete_run", run)

  def park(self) -> None:
    self.call_model("park_on_host")

  def resume(self, gpu: int | None = None) -> None:
    if gpu is not None and torch.cuda.is_available():
      torch.cuda.set_device(gpu)
    self.call_model("resume_on_gpu")


def main(path: str) -> None:
  from tinyrl.process import die_with_parent, serve

  die_with_parent()
  if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
  if int(os.environ.get("WORLD_SIZE", 1)) > 1:
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    dist.init_process_group("cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo", device_id=dev)
  try:
    if dist.is_initialized() and dist.get_rank() > 0:
      serve_follower(Model())
    else:
      trainer = Trainer()
      serve(path, lambda m, *a: getattr(trainer, m)(*a))
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  main(sys.argv[1])
