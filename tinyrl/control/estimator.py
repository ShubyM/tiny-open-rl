"""Estimates memory needs and GPU width before placement without importing PyTorch or transformers.

Activations are left to the dynamic token_budget in model.py. No static reserve is added here.
"""

import functools
import json
import os
import re

OVERHEAD = int(0.75 * 1024**3)  # measured: 529 MiB CUDA context + ~210 MiB cuBLAS, H100


@functools.lru_cache
def estimate(repo: str, mode: str) -> tuple[int, int | None]:
  budget, max_model_len = 80 * 1024**3, 4096
  from huggingface_hub import get_safetensors_metadata, hf_hub_download

  meta = get_safetensors_metadata(repo).parameter_count
  if mode == "full":
    tot = sum(meta.values()) * 16 + OVERHEAD
  elif mode == "vllm":
    base = sum(c * (1 if k == "BOOL" else int(re.search(r"\d+", k).group()) // 8) for k, c in meta.items())
    with open(hf_hub_download(repo, "config.json")) as f:
      raw = json.load(f)
    cfg = raw.get("text_config") or raw
    dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    heads = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    tot = base + cfg["num_hidden_layers"] * 2 * max_model_len * heads * dim * 2 + OVERHEAD
  else:
    raise ValueError(f"unknown mode {mode}")
  return tot, next((n for n in (1, 2, 4, 8) if (tot - OVERHEAD) / n + OVERHEAD <= budget), None)


def gpus(repo: str, mode: str) -> int:
  if "/" not in repo or "://" in repo or os.path.exists(repo):
    return 1
  try:
    _, width = estimate(repo, mode)
  except Exception:
    return 1
  if width is None:
    raise ValueError(f"{repo} does not fit on 8 GPUs for {mode}")
  return width
