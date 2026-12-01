"""The model a trainer serves: the losses, token budget batching, and one base model with its LoRA adapters or full fine-tune, which park in host memory between turns."""

from __future__ import annotations

import contextlib
import copy
import logging
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import transformers
from peft import LoraConfig, get_peft_model_state_dict
from peft.helpers import disable_input_dtype_casting
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from tinyrl import wire
from tinyrl.helpers import getenv
from tinyrl.storage import models
from tinyrl.storage.store import nbytes, read_checkpoint
from tinyrl.types import Residency, Run
from tinyrl.workers.losses import LOSSES, custom_objective

LigerFusedLinearCrossEntropyLoss = apply_liger = None
with contextlib.suppress(ImportError):
  logging.getLogger("liger_kernel").setLevel(logging.ERROR)
  from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
  from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance as apply_liger

TOKEN_BUDGET = getenv("TOKEN_BUDGET", 0)  # padded tokens per forward/backward pass. 0 fits it to free GPU memory
MAX_TOKEN_BUDGET = 16384  # past this, bigger passes stop getting faster and only use more memory
CHUNK = getenv("CHUNK", 1024)  # positions per output head chunk when computing logprobs
GRAD_CKPT = getenv("GRAD_CKPT", -1)  # gradient checkpointing (-1 leaves LoRA uncheckpointed on >=64 GiB GPUs)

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
  real = 0
  for i in sorted(range(len(lengths)), key=lengths.__getitem__):
    padded = lengths[i] * (len(passes[-1]) + 1) if passes else 0
    if not passes or padded > budget or real + lengths[i] < 0.75 * padded:
      passes.append([])
      real = 0
    passes[-1].append(i)
    real += lengths[i]
  return passes


def pad(rows, lengths, dtype, device, *, default=0, fill=0) -> torch.Tensor:
  """Right-pad rows into one [rows, max(lengths), *tail] tensor, keeping the first lengths[i] values of row i."""
  width = -(-max(lengths) // 128) * 128 if device.type == "cuda" else max(lengths)
  trailing = next((row.shape[1:] for row in rows if row is not None), ())
  out = np.full((len(rows), width, *trailing), fill, dtype)
  for i, (row, n) in enumerate(zip(rows, lengths)):
    if row is not None:
      out[i, :n] = row[:n]
    elif default != fill:
      out[i, :n] = default
  return torch.from_numpy(out).to(device)


def align_stability(data: list[wire.Datum], lengths: list[int], stability: dict[str, bytes] | None) -> list[wire.Datum]:
  """Attach the sampler head and validity mask to each datum for ordinary minibatching."""
  unpacked = {sid: wire.unpack_stability(raw) for sid, raw in (stability or {}).items()}
  k = max((ids.shape[1] for ids, _ in unpacked.values()), default=1)
  aligned = []
  for d, n in zip(data, lengths):
    if not d.model_spans or not d.loss_spans:
      raise ValueError("stable_reinforce requires both model_input_spans and loss_fn_input_spans on every datum")
    if not any(isinstance(s, wire.SampledSpan) for s in d.loss_spans):
      raise ValueError("stable_reinforce requires at least one SampledProvenanceSpan in loss_fn_input_spans")
    ids = np.zeros((n, k), np.int64)
    lps = np.full((n, k), wire.MASK_LOGPROB, np.float32)
    mask = np.zeros(n, np.float32)
    pos = 0
    for s in d.loss_spans:
      end = min(pos + s.length, n)
      if isinstance(s, wire.SampledSpan):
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
    inputs = d.inputs | {"topk_ids": ids, "samp_head_logp": lps, "sampled_mask": mask}
    aligned.append(replace(d, inputs=inputs))
  return aligned


def batch_tensors(data: list[wire.Datum], lengths: list[int], device: torch.device, loss_fn: str) -> dict:
  """Right-pad only the inputs consumed by this loss. Custom FX graphs get each datum's original inputs."""

  def column(name, default=0, dtype=np.float32):
    rows = [d.inputs.get(name) for d in data]
    fill = wire.MASK_LOGPROB if name == "samp_head_logp" else 0
    return pad(rows, lengths, dtype, device, default=default, fill=fill)

  args = {
    "ids": pad([d.tokens for d in data], lengths, np.int64, device),
    "targets": column("target_tokens", dtype=np.int64),
  }
  if loss_fn == "custom":
    return args
  args["weights"] = column("weights", 1)
  if loss_fn != "cross_entropy":
    args.update(sampler_logprobs=column("logprobs"), advantages=column("advantages"))
  if loss_fn == "gspo" and any("sequence_ratio_mask" in d.inputs for d in data):
    args["sequence_ratio_mask"] = column("sequence_ratio_mask")
  if loss_fn == "stable_reinforce":
    args.update(
      topk_ids=column("topk_ids", dtype=np.int64),
      samp_head_logp=column("samp_head_logp", wire.MASK_LOGPROB),
      sampled_mask=column("sampled_mask"),
    )
  return args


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

  def chunk_lp(h: torch.Tensor, t: torch.Tensor):
    logits = head(h)
    if softcap:
      logits = torch.tanh(logits / softcap) * softcap
    logits = logits.float()
    return logits.gather(-1, t) - logits.logsumexp(-1, keepdim=True)

  selected = targets.reshape(len(hidden), -1)
  if topk_ids is not None:
    selected = torch.cat((selected, topk_ids.reshape(len(hidden), -1)), dim=-1)
  chunks = zip(hidden.split(CHUNK), selected.split(CHUNK))
  lp = torch.cat([checkpoint(chunk_lp, h, t, use_reentrant=False) for h, t in chunks])
  if topk_ids is None:
    return lp.view(targets.shape)
  return lp[:, 0].view(targets.shape), lp[:, 1:].view(topk_ids.shape)


# ***** model *****


def local_tensor(t: torch.Tensor) -> torch.Tensor:
  return t._local_tensor if isinstance(t, DTensor) else t


def full_tensor(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
  if isinstance(t, DTensor) and t.device_mesh.device_type != t._local_tensor.device.type:
    # Host-offloaded shards retain their original CUDA mesh. Rebind before any
    # DTensor operation, including detach, so parked snapshots never touch CUDA.
    mesh = DeviceMesh.from_group(t.device_mesh.get_group(), "cpu")
    t = DTensor.from_local(t._local_tensor, mesh, t.placements, shape=t.shape, stride=t.stride())
  t = t.detach()
  if dtype:
    t = t.to(dtype)
  return t.full_tensor() if isinstance(t, DTensor) else t


def restore_tensor(value: torch.Tensor, p: torch.Tensor, device, *, out=None) -> torch.Tensor:
  """Copy this rank's interval directly from the mapped checkpoint into its final placement."""
  if isinstance(p, DTensor):
    (chunk,) = p.__create_chunk_list__()
    for axis, (start, size) in enumerate(zip(chunk.offsets, chunk.sizes)):
      value = value.narrow(axis, start, size)
  elif out is None:
    return value.to(device=device, dtype=p.dtype)
  if out is None:
    out = torch.empty_like(p, device=device)
  local_tensor(out).copy_(value)
  return out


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


def adapter_name(run: str) -> str:
  """PEFT registers each adapter as a Torch submodule, including for arbitrary client run names."""
  return "r" + run.encode().hex()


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


@dataclass
class TrainableRun:
  params: dict[str, torch.nn.Parameter]
  optimizer: torch.optim.AdamW | None = None
  updated: bool = False
  needs_recovery: bool = False
  receipt: Residency | None = None  # cleared as soon as weights, gradients, or recovery state change

  def observe(self, *, revision=None, snapshot=None):
    self.receipt = Residency(any(p.grad is not None for p in self.params.values()), revision, snapshot)
    return self.receipt

  def adam(self) -> torch.optim.AdamW:
    if self.optimizer is None:
      params = list(self.params.values())
      self.optimizer = torch.optim.AdamW(params, fused=bool(params and params[0].is_cuda))
    return self.optimizer


class Model:
  """A base model and the runs training on it: a LoRA adapter per run, or the whole model for one full fine-tune."""

  def __init__(self, load: Callable[[str], PreTrainedModel] = load):
    self.load, self.lm, self.base, self.lora, self.dtype = load, None, "", True, torch.float32
    self.runs: dict[str, TrainableRun] = {}
    self.cuda_model = False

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
      self.cuda_model = self.lm.device.type == "cuda"
      if self.cuda_model and apply_liger:  # after FSDP, which moves a host-loaded model to the GPU
        apply_liger(model=self.lm, cross_entropy=False, fused_linear_cross_entropy=False)

    if base != self.base or (rank > 0) != self.lora:
      raise ValueError(f"this trainer does {'lora' if self.lora else 'full'} fine-tuning of {self.base}")
    if config.get("seed") is not None:
      torch.manual_seed(config["seed"])

    if not self.lora:
      if self.runs:
        raise ValueError(f"a full fine-tune has its trainer to itself, and {next(iter(self.runs))} is on this one")
      params = {name: p.requires_grad_() for name, p in self.lm.named_parameters()}
    else:
      alpha, drop = config.get("lora_alpha", 16), config.get("lora_dropout", 0.05)
      adapter = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=drop, target_modules=lora_targets(self.lm, config))
      with torch.device(self.lm.device):
        self.lm.add_adapter(adapter, adapter_name=adapter_name(run))
      params = get_peft_model_state_dict(
        self.lm, dict(self.lm.named_parameters()), adapter_name(run), save_embedding_layers=False
      )
      for p in params.values():
        p.data = p.data.float()  # PEFT gives an adapter its base model's dtype, but master weights are fp32
        if dist.is_initialized():  # every rank holds the whole adapter, starting from rank 0's
          dist.broadcast(p.data, src=0)
    self.runs[run] = TrainableRun(params)

  def activate_run(self, run: str) -> PreTrainedModel:
    """The model, with the run's adapter active."""
    if self.lm is None or run not in self.runs:
      raise KeyError(f"model {run} is not on this trainer, it was deleted or its trainer restarted")
    if self.lora:
      name = adapter_name(run)
      if self.lm.active_adapters() != [name]:
        self.lm.set_adapter(name)
    return self.lm

  def forward_request(self, cmd, stability):
    req = wire.parse(cmd.body)
    args = (cmd.run, wire.datums(req), req.loss_fn or "cross_entropy", wire.loss_config(req), req.forward_only)
    return self.forward_backward(*args, stability, cmd.custom_loss)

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
      objective = custom_objective(custom_loss, data)
    elif loss_fn not in LOSSES:
      raise ValueError(f"unknown loss_fn {loss_fn}, this trainer has {', '.join(LOSSES)}")

    lengths = [min(len(d.tokens), len(d.inputs["target_tokens"])) for d in data]
    if loss_fn == "gspo":
      for d, n in zip(data, lengths):
        if "sequence_ratio_mask" in d.inputs and not np.any(d.inputs["sequence_ratio_mask"][:n] != 0):
          raise ValueError("gspo sequence_ratio_mask must mark at least one token")
    if loss_fn == "stable_reinforce":
      data = align_stability(data, lengths, stability)
    lm = self.activate_run(run).train(not forward_only)
    logprobs: list[np.ndarray] = [np.zeros(0, np.float32)] * len(data)
    total, custom_metrics, backward_started = 0.0, Counter(), False
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    mine = sorted(range(len(lengths)), key=lambda i: lengths[i])[rank::world]
    passes = [[mine[j] for j in p] for p in batches([lengths[i] for i in mine], token_budget(lm))]
    if world > 1:
      dist.all_gather_object(counts := [0] * world, len(passes))
    steps = max(counts) if world > 1 else len(passes)

    # on the gpu autocast runs the adapters' matmuls in bf16 anyway, so PEFT's upcast of each layer's input to the fp32 adapter only adds casts
    gpu = lm.device.type == "cuda"
    # A short rank uses a single real token to participate in the remaining collectives.
    # Its empty loss carries gradients through the same head with zero contribution.
    fallback = max(range(len(lengths)), key=lengths.__getitem__) if len(passes) < steps else None
    try:
      with torch.set_grad_enabled(not forward_only), disable_input_dtype_casting(lm, active=gpu):
        for step in range(steps):
          batch = passes[step] if step < len(passes) else []
          seq = [data[i] for i in batch] or [data[fallback]]
          blens = [lengths[i] for i in batch] or [min(1, lengths[fallback])]
          args = batch_tensors(seq, blens, lm.device, loss_fn)
          topk_ids = args.pop("topk_ids", None)
          with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=gpu):
            lp = target_logprobs(lm, args.pop("ids"), args.pop("targets"), topk_ids)
          if topk_ids is not None:
            lp, args["train_head_logp"] = lp
          if not batch:
            loss = lp.flatten()[:0].sum()
          elif loss_fn == "custom":
            values = []
            for row, i in enumerate(batch):
              value, metrics = objective(lp[row, : lengths[i]], data[i].inputs)
              values.append(value)
              custom_metrics.update(metrics)
            loss = sum(values[1:], values[0])
          else:
            loss = LOSSES[loss_fn](lp, config=config, **args).sum()
          if not forward_only:
            backward_started = True
            self.runs[run].receipt = None
            (loss * world).backward()  # FSDP averages gradients over ranks, and the loss is a sum
          total += loss.item()

          if batch:
            # Transfer the batch once. JSON clients need finite values.
            values = torch.nan_to_num(lp.detach().float(), nan=0.0).clamp(-9999, 9999).cpu().numpy()
            for row, i in enumerate(batch):
              logprobs[i] = values[row, : lengths[i]].copy()

      if world > 1:
        for p in self.runs[run].params.values() if self.lora and not forward_only else ():
          if p.grad is not None:  # FSDP doesn't manage adapters added after it wrapped the model
            dist.all_reduce(p.grad.div_(world))
        dist.all_gather_object(gathered := [None] * world, (total, custom_metrics, [(i, logprobs[i]) for i in mine]))
        total = sum(t for t, _, _ in gathered)
        custom_metrics = Counter()
        for _, cm, items in gathered:
          custom_metrics.update(cm)
          for i, lp_i in items:
            logprobs[i] = lp_i
      metrics = {"loss:sum": total, "loss:mean": total / max(1, len(data))}
      metrics.update({k: v / max(1, len(data)) if k.endswith(":mean") else v for k, v in custom_metrics.items()})
      return logprobs, metrics
    except Exception:
      if backward_started:
        self.runs[run].needs_recovery = True
        for p in self.runs[run].params.values():
          p.grad = None
      raise

  def optim_step(self, run: str, adam: dict) -> dict[str, float]:
    state = self.runs[run]
    if state.needs_recovery:
      state.needs_recovery = False
      state.receipt = None
      raise GradientRecoveryError("a forward_backward failed after it began; accumulated gradients were discarded")
    optimizer = state.adam()

    # every step brings its own hyperparameters, so a learning rate schedule just works
    for g in optimizer.param_groups:
      g["lr"], g["eps"] = adam.get("learning_rate", 1e-4), adam.get("eps", 1e-12)
      g["weight_decay"], g["betas"] = adam.get("weight_decay", 0.0), (adam.get("beta1", 0.9), adam.get("beta2", 0.95))

    max_norm = float(adam.get("grad_clip_norm") or math.inf)  # 0 means don't clip
    state.receipt = None  # clipping writes gradients in place, even if the subsequent Adam step fails
    grad_norm = torch.nn.utils.clip_grad_norm_(state.params.values(), max_norm).item()
    # moments on the host come back to the GPU, after freeing torch's cache to make room
    if not self.lora and self.cuda_model and any(not t.is_cuda for t in self.adam_moments()):
      torch.cuda.empty_cache()
      self.move_optimizer("cuda")
    optimizer.step()
    optimizer.zero_grad()
    if not self.lora and not self.moments_fit():
      self.move_optimizer("cpu")
    state.updated = True
    return {"grad_norm:mean": grad_norm}

  def state_dict(self, run: str, sampler: bool = False) -> tuple[dict[str, torch.Tensor], dict]:
    """A portable parameter namespace for training checkpoints and sampler exports."""
    lm, state = self.lm, self.runs[run]
    adapter = lm.peft_config[adapter_name(run)] if self.lora else None
    prefix = "base_model.model." if sampler and self.lora else ""
    tensors = {}
    writer = not dist.is_initialized() or dist.get_rank() == 0

    def collect(name, value, dtype=None):
      if writer or isinstance(value, DTensor):
        full = full_tensor(value, dtype)
        if writer:
          # Release each full GPU gather after the CPU copy. Followers only participate in the collective.
          tensors[name] = full.cpu() if isinstance(value, DTensor) else full

    for name, p in state.params.items():
      collect(prefix + name, p, self.dtype if sampler and isinstance(p, DTensor) else None)
      if not sampler:
        if p.grad is not None:
          collect(f"{name}.grad", p.grad)
        for field, value in state.optimizer.state.get(p, {}).items() if state.optimizer else ():
          collect(f"{name}.{field}", value)
    if sampler:
      config = {k: sorted(v) if isinstance(v, set) else v for k, v in (adapter or lm.config).to_dict().items()}
      info = {"lora": self.lora, "untouched": not self.lora and not state.updated, "config": config}
      info["export_dtype"] = str(self.dtype).removeprefix("torch.")
    else:
      targets = sorted({n.rsplit(".", 1)[-1] for n in adapter.target_modules}) if adapter else []
      info = {"rank": adapter.r if adapter else 0, "targets": targets, "needs_recovery": state.needs_recovery}
    return tensors, {"base": self.base, "optimizer": not sampler, **info}

  def restore_checkpoint(self, target: Run | str, paths: list[Path], optimizer: bool, gradients: bool) -> None:
    # Validate the files before allocating a cold run. Each rank maps its own local slices.
    tensors, meta = read_checkpoint(paths)
    run = target.id if isinstance(target, Run) else target
    fresh = run not in self.runs
    if fresh:
      if not isinstance(target, Run):
        raise KeyError(f"no training run {run}")
      self.create_run(run, target.base, target.rank, target.lora)
    try:
      self.restore_run(run, tensors, meta, optimizer, gradients)
    except Exception:
      if fresh:
        self.delete_run(run)
      raise

  def restore_run(
    self, run: str, tensors: dict[str, torch.Tensor], meta: dict, optimizer: bool, gradients: bool = False
  ) -> None:
    state = self.runs[run]
    if optimizer and not meta.get("optimizer"):
      raise ValueError("checkpoint has no optimizer state")
    suffixes = (".exp_avg", ".exp_avg_sq", ".step", ".grad")
    weights = {k.removeprefix("base_model.model."): v for k, v in tensors.items() if not k.endswith(suffixes)}
    if not self.lora and "lm_head.weight" not in state.params:
      weights.pop("lm_head.weight", None)  # tied to embed_tokens
    if weights.keys() != state.params.keys():
      raise ValueError("checkpoint does not fit this model")
    rows = []
    fields = {"exp_avg", "exp_avg_sq", "step"}
    for name, p in state.params.items():
      moments = {f: tensors[f"{name}.{f}"] for f in fields if optimizer and f"{name}.{f}" in tensors}
      grad = tensors.get(f"{name}.grad") if gradients else None
      if moments and (moments.keys() != fields or moments["step"].numel() != 1):
        raise ValueError(f"bad: {name}, incomplete Adam state")
      shaped = (weights[name], grad, moments.get("exp_avg"), moments.get("exp_avg_sq"))
      if any(t is not None and t.shape != p.shape for t in shaped):
        raise ValueError(f"bad: {name}, incompatible shape")
      rows.append((p, weights[name], grad, moments))

    state.receipt = None
    state.optimizer = None
    for p, weight, grad, moments in rows:
      restore_tensor(weight, p, p.device, out=p.data)
      p.grad = restore_tensor(grad, p, p.device) if grad is not None else None
      if moments:  # AdamW only materializes state for parameters that have received gradients.
        opt = state.adam()
        device = p.device if self.lora else "cpu"
        opt.state[p] = {
          "exp_avg": restore_tensor(moments["exp_avg"], p, device),
          "exp_avg_sq": restore_tensor(moments["exp_avg_sq"], p, device),
          "step": moments["step"].to(device if opt.defaults["fused"] else "cpu", torch.float32),
        }
    state.needs_recovery = bool(gradients and meta.get("needs_recovery"))
    state.updated = True

  def moments_fit(self) -> bool:
    """Whether a full fine-tune's AdamW moments stay on the GPU between steps: when what's left free is at least as big as they are, so forward_backward keeps room. Otherwise they cross PCIe twice a step, 2.7 of a 2.8 s step for Gemma E2B."""
    if not torch.cuda.is_available():
      return True
    return free_memory() >= sum(nbytes(t) for t in self.adam_moments() if t.is_cuda)

  def adam_moments(self):
    states = (s for run in self.runs.values() if run.optimizer for s in run.optimizer.state.values())
    return (local_tensor(v) for s in states for v in s.values() if torch.is_tensor(v))

  def move_optimizer(self, device: str) -> None:
    for run in self.runs.values():
      for state in run.optimizer.state.values() if run.optimizer else ():
        for k, value in state.items():
          state[k] = value.to(device, non_blocking=True)
    if self.cuda_model:
      torch.cuda.synchronize()
      if device == "cpu":
        torch.cuda.empty_cache()

  def place(self, device: str) -> None:
    """Move module parameters, buffers and gradients together. Full-model Adam can stay on the host until its step."""
    parking = device == "cpu"
    if self.lm is not None and self.cuda_model:
      uneven = (
        parking
        and not self.lora
        and dist.is_initialized()
        and any(p.ndim and p.shape[0] % dist.get_world_size() for p in self.lm.parameters())
      )
      self.lm.to(device, non_blocking=not uneven)  # on CPU, FSDP may immediately re-pad an uneven shard
      if parking or self.lora:
        self.move_optimizer(device)
      else:
        torch.cuda.synchronize()
    if parking and dist.is_initialized():
      dist.barrier()

  def delete_run(self, run: str) -> None:
    self.activate_run(run)
    if self.lora:
      self.lm.delete_adapter(adapter_name(run))
    else:
      self.lm = None
    del self.runs[run]
    if self.cuda_model:
      torch.cuda.empty_cache()
      with contextlib.suppress(AttributeError):
        torch.accelerator.memory.empty_host_cache()
