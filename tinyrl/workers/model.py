"""One base model shared by LoRA runs or dedicated to a full fine-tune."""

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
from torch import Tensor, cuda
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from tinyrl import wire
from tinyrl.helpers import getenv
from tinyrl.storage import models
from tinyrl.storage.store import Store, nbytes, read_checkpoint
from tinyrl.types import LORA_TARGETS, Residency, Run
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
  return cuda.mem_get_info(device)[0] + cuda.memory_reserved(device) - cuda.memory_allocated(device)


def should_checkpoint_layers(lm: PreTrainedModel, lora: bool) -> bool:
  if GRAD_CKPT >= 0:
    return bool(GRAD_CKPT)
  return not (lora and lm.device.type == "cuda" and cuda.get_device_properties(lm.device).total_memory >= 2**36)


def token_budget(lm: PreTrainedModel) -> int:
  """Budget half the free GPU memory per pass. Adam allocates its state on the first step, so recheck each call."""
  if TOKEN_BUDGET:
    return TOKEN_BUDGET
  if lm.device.type != "cuda":
    return MAX_TOKEN_BUDGET

  # Checkpointing retains one hidden vector per layer. Allow space for backward recomputation.
  config = lm.config.get_text_config()
  scale = 6 if getattr(lm, "is_gradient_checkpointing", False) else 64
  bytes_per_token = scale * config.num_hidden_layers * config.hidden_size * lm.dtype.itemsize
  return min(MAX_TOKEN_BUDGET, int(free_memory(lm.device) / 2 / bytes_per_token))


def batches(lengths: list[int], budget: int, workers: int = 1, target_shapes=None) -> list[list[int]]:
  """Partition one sorted batch across all ranks. Each rank must fit its share of padded rows."""
  passes, real = [], 0
  shapes = target_shapes or [()] * len(lengths)
  for i in sorted(range(len(lengths)), key=lambda i: (shapes[i], lengths[i])):
    count = len(passes[-1]) + 1 if passes else 1
    n = lengths[i]
    too_big = count > workers and (math.ceil(count / workers) * n > budget or real + n < 0.75 * n * count)
    if not passes or shapes[i] != shapes[passes[-1][-1]] or too_big:
      passes.append([])
      real = 0
    passes[-1].append(i)
    real += n
  return passes


def pad(rows, lengths, dtype, device, *, default=0) -> Tensor:
  """Right-pad rows into one [rows, max(lengths), *tail] tensor, keeping the first lengths[i] values of row i."""
  width = max(lengths)
  if device.type == "cuda":
    width = math.ceil(width / 128) * 128
  trailing = next((row.shape[1:] for row in rows if row is not None), ())
  out = np.zeros((len(rows), width, *trailing), dtype)
  for i, (row, n) in enumerate(zip(rows, lengths)):
    out[i, :n] = row[:n] if row is not None else default
  return torch.from_numpy(out).to(device)


def bind_stability(data, lengths, stability):
  """Validate the complete request up front. Keep views into the sampler's bytes until a batch runs."""
  heads = {sid: wire.unpack_stability(raw) for sid, raw in (stability or {}).items()}
  rows = []
  for d, n in zip(data, lengths):
    if not d.model_spans or not d.loss_spans:
      raise ValueError("stable_reinforce requires both model_input_spans and loss_fn_input_spans on every datum")
    spans, pos = [], 0
    sampled = np.zeros(n, dtype=bool)
    for span in d.loss_spans:
      end = pos + span.length
      if isinstance(span, wire.SampledSpan):
        if span.offset:
          raise ValueError(f"SampledProvenanceSpan in loss_fn_input_spans must have offset=0, got {span.offset}")
        sid = span.sequence_id
        if (head := heads.get(sid)) is None:
          raise ValueError(f"no stability info for sequence_id {sid!r}; sample with record_stability_info=True")
        if span.length != (length := len(head[0])):
          raise ValueError(
            f"SampledProvenanceSpan length {span.length} does not match sequence {sid!r} length {length}"
          )
        spans.append((pos, *head))
        sampled[pos:end] = True
      pos = end
    if not spans:
      raise ValueError("stable_reinforce requires at least one SampledProvenanceSpan in loss_fn_input_spans")
    if (adv := d.inputs.get("advantages")) is not None and np.any((adv[:n] != 0) & ~sampled):
      raise ValueError("every token with nonzero advantage must fall under a SampledProvenanceSpan")
    rows.append(replace(d, sampled_heads=tuple(spans)))
  return rows


def stability_batch(data, lengths, shape, device):
  k = max((ids.shape[1] for datum in data for _, ids, _ in datum.sampled_heads), default=1)
  tokens, scores = wire.empty_scores((*shape, k), np.int64)
  mask = np.zeros(shape, np.float32)
  for i, (datum, length) in enumerate(zip(data, lengths)):
    for pos, ids, lps in datum.sampled_heads:
      if (count := min(len(ids), length - pos)) > 0:
        window, width = slice(pos, pos + count), ids.shape[1]
        tokens[i, window, :width] = ids[:count]
        scores[i, window, :width] = lps[:count]
        mask[i, window] = 1
  arrays = {"topk_ids": tokens, "samp_head_logp": scores, "sampled_mask": mask}
  return {key: torch.from_numpy(v).to(device) for key, v in arrays.items()}


def prepare_request(data, loss_fn, stability, custom_loss):
  """Validate every datum before any rank can accumulate gradients."""
  objective = None
  if loss_fn == "custom":
    if custom_loss is None:
      raise ValueError("custom loss_fn requires a registered loss_id")
    objective = custom_objective(custom_loss, data)
  elif loss_fn not in LOSSES:
    raise ValueError(f"unknown loss_fn {loss_fn}, this trainer has {', '.join(LOSSES)}")

  lengths = [min(len(d.tokens), len(d.inputs["target_tokens"])) for d in data]
  if loss_fn == "gspo":
    for d, n in zip(data, lengths):
      if (mask := d.inputs.get("sequence_ratio_mask")) is not None and not mask[:n].any():
        raise ValueError("gspo sequence_ratio_mask must mark at least one token")
  if loss_fn == "stable_reinforce":
    data = bind_stability(data, lengths, stability)
  return data, lengths, objective


def batch_tensors(data: list[wire.Datum], lengths: list[int], device: torch.device, loss_fn: str) -> dict:
  """Right-pad only the inputs consumed by this loss. Custom FX graphs get each datum's original inputs."""

  def column(name, default=0, dtype=np.float32):
    rows = [d.inputs.get(name) for d in data]
    return pad(rows, lengths, dtype, device, default=default)

  ids = pad([d.tokens for d in data], lengths, np.int64, device)
  args = {"ids": ids, "targets": column("target_tokens", dtype=np.int64)}
  if loss_fn == "custom":
    return args
  args["weights"] = column("weights", 1)
  if loss_fn != "cross_entropy":
    args.update(sampler_logprobs=column("logprobs"), advantages=column("advantages"))
  if loss_fn == "gspo" and any("sequence_ratio_mask" in d.inputs for d in data):
    masks = [d.inputs.get("sequence_ratio_mask", d.inputs.get("weights")) for d in data]
    args["sequence_ratio_mask"] = pad(masks, lengths, np.float32, device, default=1)
  if loss_fn == "stable_reinforce":
    args.update(stability_batch(data, lengths, ids.shape, device))
  return args


@contextlib.contextmanager
def agree_on_result(error_type=ValueError):
  """A rank-local operation must succeed everywhere before any rank advances."""
  world = dist.get_world_size() if dist.is_initialized() else 1
  try:
    yield
    error = None
  except Exception as exc:
    if world == 1:
      raise
    error = f"{type(exc).__name__}: {exc}"
  if world > 1:
    dist.all_gather_object(errors := [None] * world, error)
    if message := next((e for e in errors if e), None):
      raise error_type(message)


def target_logprobs(
  lm: PreTrainedModel, ids: Tensor, targets: Tensor, topk_ids: Tensor | None = None
) -> Tensor | tuple[Tensor, Tensor]:
  """Score targets and optional sampler heads without materializing the full [tokens, vocab] logits.

  Causal attention cannot see right padding. Recompute each output chunk during backward.
  """
  out = lm(ids, use_cache=False, logits_to_keep=1, output_hidden_states=True)
  hidden = out.hidden_states[-1].flatten(0, 1)
  head = lm.get_output_embeddings()
  softcap = getattr(lm.config.get_text_config(), "final_logit_softcapping", None)  # gemma caps its logits

  fused = lm.device.type == "cuda" and type(head) is torch.nn.Linear and LigerFusedLinearCrossEntropyLoss
  if fused and topk_ids is None and targets.ndim == 2:
    w, b = head.weight.to(hidden.dtype), head.bias.to(hidden.dtype) if head.bias is not None else None
    loss = fused(reduction="none", softcap=softcap)(w, hidden, targets.flatten(), b)
    return -loss.view(targets.shape)

  def chunk_lp(h, t):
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


def gather_output(total, metrics, logprobs, count, rank, world):
  """Merge rank-local contributions on rank zero in the original request order."""
  if world > 1:
    gathered = [None] * world if rank == 0 else None
    dist.gather_object((total, metrics, logprobs), gathered)
    if rank:
      return [], {}
    for contribution, partial, rows in gathered[1:]:
      total += contribution
      metrics.update(partial)
      logprobs.update(rows)
  totals = {"loss:sum": total, "loss:mean": total, **metrics}
  means = {k: v / max(1, count) if k.endswith(":mean") else v for k, v in totals.items()}
  return [logprobs[i] for i in range(count)], means


# ***** model *****


def local_tensor(t: Tensor) -> Tensor:
  return t._local_tensor if isinstance(t, DTensor) else t


def restore_tensor(value: Tensor, p: Tensor, device, *, out=None) -> Tensor:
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
  """Use the checkpoint's architecture so multimodal parameter names match vLLM's adapter targets."""
  name = models.local(name)
  arch = (AutoConfig.from_pretrained(name).architectures or [""])[0]
  cls = getattr(transformers, arch, AutoModelForCausalLM)
  on_gpu = cuda.is_available()
  placement = {"device_map": {"": cuda.current_device()}} if on_gpu and not dist.is_initialized() else {}
  lm = cls.from_pretrained(name, dtype=torch.bfloat16 if on_gpu else torch.float32, **placement)
  # FlashAttention avoids a quadratic sliding-window mask. Leave unsupported heads on SDPA.
  with contextlib.suppress(ImportError, ValueError):
    text = getattr(lm, "language_model", None) or getattr(getattr(lm, "model", None), "language_model", None) or lm
    text.set_attn_implementation("flash_attention_4")
    for layer in [m for m in text.modules() if getattr(m, "head_dim", 0) > 128 and m.head_dim != 256]:
      layer.config = copy.copy(layer.config)
      layer.config._attn_implementation = "sdpa"
  return lm


def adapter_name(run: str) -> str:
  """Encode client IDs as legal Torch submodule names."""
  return "r" + run.encode().hex()


def lora_targets(lm: PreTrainedModel, config: dict) -> list[str]:
  targets = {name for flag, names in LORA_TARGETS.items() if config.get(flag, True) for name in names}
  # vLLM can't load an adapter on an output head that is tied to the embeddings.
  if getattr(lm.config.get_text_config(), "tie_word_embeddings", False):
    targets.discard("lm_head")
  mods = ((n, getattr(m, "base_layer", m)) for n, m in lm.named_modules())
  return [n for n, m in mods if n.rsplit(".", 1)[-1] in targets and isinstance(m, torch.nn.Linear)]


class CheckpointWriteError(RuntimeError):
  """A rank failed to write its part of a checkpoint."""


class GradientRecoveryError(RuntimeError):
  """Every rank consumed the same pending warning before entering the optimizer step."""


@dataclass
class TrainableRun:
  params: dict[str, torch.nn.Parameter]
  updated: bool = False
  needs_recovery: bool = False
  receipt: Residency | None = None  # cleared as soon as weights, gradients, or recovery state change

  def __post_init__(self):
    sample = next(iter(self.params.values()))
    self.optimizer = torch.optim.AdamW(self.params.values(), fused=sample.is_cuda)

  def observe(self, *, revision=None, snapshot=None):
    self.receipt = Residency(any(p.grad is not None for p in self.params.values()), revision, snapshot)
    return self.receipt

  def sync_gradients(self, world):
    """Average gradients across replicated LoRA adapters."""
    for param in self.params.values():
      if param.grad is not None:
        dist.all_reduce(param.grad.div_(world))

  def named_tensors(self, weights_only):
    """The same parameter namespace is used for the portable weights, gradients and Adam slots."""
    for name, p in self.params.items():
      yield name, p
      if not weights_only:
        if p.grad is not None:
          yield name + ".grad", p.grad
        for slot, t in self.optimizer.state.get(p, {}).items():
          yield f"{name}.{slot}", t


class Model:
  def __init__(self, load: Callable[[str], PreTrainedModel] = load):
    self.load, self.lm, self.base, self.lora, self.dtype = load, None, "", True, torch.float32
    self.runs: dict[str, TrainableRun] = {}
    self.cuda_model = False

  def load_base(self, base: str, lora: bool):
    """Only cache the model once every setup step has succeeded."""
    lm = self.load(base)
    if hasattr(inner := getattr(lm, "model", None), "language_model"):
      for name, _ in list(inner.named_children()):
        if name != "language_model":
          setattr(inner, name, None)
    dtype = lm.dtype
    if not lora:
      lm.float()  # fp32 master weights, bf16 forward pass
    if should_checkpoint_layers(lm, lora):
      lm.gradient_checkpointing_enable()
      if lora:
        lm.enable_input_require_grads()  # Frozen embeddings still need a gradient path.
    if dist.is_initialized():
      if lora:
        # Replicate the frozen base. Only adapter gradients cross ranks.
        if cuda.is_available():
          lm.to(cuda.current_device())
      else:
        policy = MixedPrecisionPolicy(reduce_dtype=torch.float32)
        layers = [m for m in lm.modules() if type(m).__name__ in (lm._no_split_modules or ())]
        for layer in (*layers, lm):
          fully_shard(layer, mp_policy=policy)
    gpu = lm.device.type == "cuda"
    if gpu and apply_liger:
      apply_liger(model=lm, cross_entropy=False, fused_linear_cross_entropy=False)
    self.lm, self.base, self.lora = lm, base, lora
    self.dtype, self.cuda_model = dtype, gpu

  def create_run(self, run: str, base: str, rank: int, config: dict) -> None:
    if self.lm is None:
      self.load_base(base, rank > 0)
    lm = self.lm
    if base != self.base or (rank > 0) != self.lora:
      raise ValueError(f"this trainer does {'lora' if self.lora else 'full'} fine-tuning of {self.base}")
    if (seed := config.get("seed")) is not None:
      torch.manual_seed(seed)

    if not self.lora:
      if self.runs:
        raise ValueError(f"a full fine-tune has its trainer to itself, and {next(iter(self.runs))} is on this one")
      params = {name: p.requires_grad_() for name, p in lm.named_parameters()}
    else:
      name = adapter_name(run)
      adapter = LoraConfig(
        r=rank,
        lora_alpha=config.get("lora_alpha", 16),
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=lora_targets(lm, config),
      )
      with torch.device(lm.device):
        lm.add_adapter(adapter, adapter_name=name)
      params = get_peft_model_state_dict(lm, dict(lm.named_parameters()), name, save_embedding_layers=False)
      for p in params.values():
        p.data = p.data.float()  # Use fp32 master weights even for a bf16 base.
        if dist.is_initialized():
          dist.broadcast(p.data, src=0)
    self.runs[run] = TrainableRun(params)

  def activate_run(self, run: str) -> PreTrainedModel:
    if run not in self.runs:
      raise KeyError(f"model {run} is not on this trainer, it was deleted or its trainer restarted")
    if self.lora:
      name = adapter_name(run)
      if self.lm.active_adapters() != [name]:
        self.lm.set_adapter(name)
    return self.lm

  def forward_request(self, cmd, root, cache):
    stability = None
    if cmd.stability:
      # All torchrun ranks on this node share the cache. Send the slice references with the command.
      with agree_on_result():
        stability = Store(root, cache).read_stability(cmd.stability)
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
    stability: dict[str, bytes | np.ndarray] | None = None,
    custom_loss: dict | None = None,
  ):
    """Accumulate gradients over length-sorted batches and return logprobs in request order."""
    data, lengths, objective = prepare_request(data, loss_fn, stability, custom_loss)
    lm = self.activate_run(run).train(not forward_only)
    state = self.runs[run]
    logprobs, metrics, total = {}, Counter(), 0.0
    backward_started = False
    world, rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
    budget = token_budget(lm)
    if world > 1:
      dist.all_gather_object(budgets := [0] * world, budget)
      budget = min(budgets)
    gpu = lm.device.type == "cuda"
    try:
      with torch.set_grad_enabled(not forward_only), disable_input_dtype_casting(lm, active=gpu):
        target_shapes = [d.inputs["target_tokens"].shape[1:] for d in data]
        for group in batches(lengths, budget, world, target_shapes):
          batch = group[rank::world]
          # A rank without a datum participates with one token and zero loss.
          seq = [data[i] for i in batch] or [data[group[-1]]]
          blens = [lengths[i] for i in batch] or [min(1, lengths[group[-1]])]
          args = batch_tensors(seq, blens, lm.device, loss_fn)
          topk_ids = args.pop("topk_ids", None)
          with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=gpu):
            lp = target_logprobs(lm, args.pop("ids"), args.pop("targets"), topk_ids)
          if topk_ids is not None:
            lp, args["train_head_logp"] = lp
          if objective is not None:
            with agree_on_result():
              values = []
              for row, i in enumerate(batch):
                value, extra = objective(lp[row, : lengths[i]], data[i].inputs)
                values.append(value)
                metrics.update(extra)
              loss = sum(values) if batch else lp.flatten()[:0].sum()
          else:
            loss = LOSSES[loss_fn](lp, config=config, **args)
            loss = loss.sum() if batch else loss.flatten()[:0].sum()
          if not forward_only:
            backward_started = True
            state.receipt = None
            (loss * world).backward()  # FSDP averages gradients over ranks, and the loss is a sum
          total += loss.item()

          if batch:
            # Transfer the batch once. JSON clients need finite values.
            values = lp.detach().float().nan_to_num().clamp(-9999, 9999).cpu().numpy()
            for row, i in enumerate(batch):
              logprobs[i] = values[row, : lengths[i]].copy()

      if world > 1 and self.lora and not forward_only:
        state.sync_gradients(world)
      return gather_output(total, metrics, logprobs, len(data), rank, world)
    except Exception:
      if backward_started:
        state.needs_recovery = True
        state.optimizer.zero_grad(set_to_none=True)
      raise

  def optim_step(self, run: str, adam: dict) -> dict[str, float]:
    state = self.runs[run]
    if state.needs_recovery:
      state.needs_recovery = False
      state.receipt = None
      raise GradientRecoveryError("a forward_backward failed after it began; accumulated gradients were discarded")
    optimizer = state.optimizer

    # Each step can supply a new learning rate.
    for g in optimizer.param_groups:
      g["lr"], g["eps"] = adam.get("learning_rate", 1e-4), adam.get("eps", 1e-12)
      g["weight_decay"], g["betas"] = adam.get("weight_decay", 0.0), (adam.get("beta1", 0.9), adam.get("beta2", 0.95))

    max_norm = float(adam.get("grad_clip_norm") or math.inf)  # 0 means don't clip
    state.receipt = None  # clipping writes gradients in place, even if the subsequent Adam step fails
    grad_norm = torch.nn.utils.clip_grad_norm_(state.params.values(), max_norm).item()
    # Bring offloaded Adam moments back for this step.
    offload = not self.lora and self.cuda_model
    if offload and any(not t.is_cuda for t in self.adam_moments()):
      cuda.empty_cache()
      self.move_optimizer("cuda")
    optimizer.step()
    optimizer.zero_grad()
    if offload and sum(nbytes(t) for t in self.adam_moments() if t.is_cuda) > free_memory():
      self.move_optimizer("cpu")
    state.updated = True
    return {"grad_norm:mean": grad_norm}

  def state_dict(self, run: str, sampler: bool = False) -> tuple[dict[str, Tensor], dict]:
    """A portable parameter namespace for training checkpoints and sampler exports."""
    lm, state = self.lm, self.runs[run]
    adapter = lm.peft_config[adapter_name(run)] if self.lora else None
    prefix = "base_model.model." if sampler and self.lora else ""
    tensors = {
      prefix + name: value if isinstance(value, DTensor) else value.detach()
      for name, value in state.named_tensors(weights_only=sampler)
    }
    info = {"base": self.base, "rank": adapter.r if adapter else 0, "optimizer": not sampler}
    targets = {name.rsplit(".", 1)[-1] for name in adapter.target_modules} if adapter else set()
    if adapter:
      info["flags"] = {flag: bool(targets & modules) for flag, modules in LORA_TARGETS.items()}
    if sampler:
      config = {k: sorted(v) if isinstance(v, set) else v for k, v in (adapter or lm.config).to_dict().items()}
      info.update(
        lora=self.lora,
        config=config,
        untouched=not self.lora and not state.updated,
        export_dtype=str(self.dtype).removeprefix("torch."),
      )
    else:
      info.update(targets=sorted(targets), needs_recovery=state.needs_recovery)
    return tensors, info

  def write_checkpoint(self, run, folder, sampler):
    """The ranks share the node's checkpoint directory. Each writes its own interval of the portable file."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    with agree_on_result(CheckpointWriteError):
      tensors, meta = self.state_dict(run, sampler)
      size = Store.write_checkpoint_files(folder, tensors, meta, rank)
    return size, meta

  def restore_checkpoint(self, target: Run | str, paths: list[Path], optimizer: bool, gradients: bool) -> None:
    # Validate the files before allocating a cold run. Each rank maps its own local slices.
    with agree_on_result():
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
    self, run: str, tensors: dict[str, Tensor], meta: dict, optimizer: bool, gradients: bool = False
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
    state.optimizer.state.clear()
    for p, weight, grad, moments in rows:
      restore_tensor(weight, p, p.device, out=p.data)
      p.grad = restore_tensor(grad, p, p.device) if grad is not None else None
      if moments:  # AdamW only materializes state for parameters that have received gradients.
        opt = state.optimizer
        device = p.device if self.lora else "cpu"
        opt.state[p] = {
          "exp_avg": restore_tensor(moments["exp_avg"], p, device),
          "exp_avg_sq": restore_tensor(moments["exp_avg_sq"], p, device),
          "step": moments["step"].to(device if opt.defaults["fused"] else "cpu", torch.float32),
        }
    state.needs_recovery = bool(gradients and meta.get("needs_recovery"))
    state.updated = True

  def optimizer_states(self):
    return (state for run in self.runs.values() for state in run.optimizer.state.values())

  def adam_moments(self):
    return (local_tensor(v) for state in self.optimizer_states() for v in state.values())

  def move_optimizer(self, device: str) -> None:
    for state in self.optimizer_states():
      state.update({name: value.to(device, non_blocking=True) for name, value in state.items()})
    if self.cuda_model:
      cuda.synchronize()
      if device == "cpu":
        cuda.empty_cache()

  def place(self, device: str) -> None:
    """Move module parameters, buffers and gradients together. Full-model Adam can stay on the host until its step."""
    parking = device == "cpu"
    if self.lm is not None and self.cuda_model:
      sharded = not self.lora and dist.is_initialized()
      uneven = parking and sharded and any(p.ndim and p.shape[0] % dist.get_world_size() for p in self.lm.parameters())
      self.lm.to(device, non_blocking=not uneven)  # on CPU, FSDP may immediately re-pad an uneven shard
      if parking or self.lora:
        self.move_optimizer(device)
      else:
        cuda.synchronize()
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
      cuda.empty_cache()
      with contextlib.suppress(AttributeError):
        torch.accelerator.memory.empty_host_cache()
