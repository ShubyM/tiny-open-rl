"""Stdlib-only domain types, level-triggered wire frames, helpers, GPU Wave accounting, and FX loss validation."""

from __future__ import annotations

import functools
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic_ns, time_ns
from typing import Any

try:
  import nvtx
except ImportError:
  nvtx = None


def check(cond: Any, msg: str) -> None:
  """Raise `ValueError(msg)` when `cond` is falsy."""
  if not cond:
    raise ValueError(msg)


@functools.cache
def getenv(key: str, default: Any = 0):
  return type(default)(os.getenv(key, default))


def atomic_dir(folder: str, fill) -> str:
  """Populate `folder` atomically via a sibling tempdir if absent."""
  if os.path.isdir(folder):
    return folder
  os.makedirs(parent := os.path.dirname(folder), exist_ok=True)
  tmp = tempfile.mkdtemp(dir=parent)
  try:
    fill(tmp)
    try:
      os.rename(tmp, folder)
    except OSError:
      if not os.path.isdir(folder):
        raise
  finally:
    shutil.rmtree(tmp, ignore_errors=True)
  return folder


@contextmanager
def span(name: str):
  tok = nvtx.start_range(name, domain="tinyrl") if nvtx else None
  try:
    yield
  finally:
    if tok is not None:
      nvtx.end_range(tok)


DEBUG = getenv("DEBUG")
LEASE_MS, SWEEP_S = getenv("LEASE_MS", 10000), getenv("SWEEP_S", 60.0)
MAX_LORAS, MAX_SEQS = 16, 256
COUNTERS = ("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms")
Role = StrEnum("Role", "TRAINER SAMPLER")
Ev = StrEnum("Ev", "RUN_CREATED RUN_DELETED NODE_UP NODE_LOST PLACED UNPLACED")
RunStatus = StrEnum("RunStatus", "FRESH LIVE SAVED LOST DELETED")
Op = StrEnum(
  "Op",
  "CREATE_MODEL FORWARD_BACKWARD OPTIM_STEP SAVE_WEIGHTS SAVE_WEIGHTS_FOR_SAMPLER SAVE_WEIGHTS_EXTERNAL LOAD_WEIGHTS DELETE_MODEL SAMPLE",
)
Owner = tuple[str, str, str]  # (worker, node, boot_id)
StabSlice = tuple[str, int, int]  # (store_ref, byte_offset, byte_length)


class FencedError(RuntimeError):
  pass


class RequestGoneError(LookupError):
  pass


class QueueFullError(RuntimeError):
  pass


@dataclass
class Charge:
  started_ms: int = field(default_factory=lambda: time_ns() // 1_000_000)
  busy_ms: int = 0
  gpu_ms: float = 0.0


@dataclass
class Wave:
  """Splits GPU-ms equally across overlapping model calls on one worker."""

  gpus: int
  active: int = 0
  last_ns: int = 0
  service_ms: float = 0.0

  def _change_active(self, delta: int) -> tuple[int, float]:
    now = monotonic_ns()
    if self.active:
      self.service_ms += (now - self.last_ns) * self.gpus / (1_000_000 * self.active)
    self.last_ns, self.active = now, self.active + delta
    return now, self.service_ms

  async def run(self, call, charge: Charge):
    start, initial_ms = self._change_active(1)
    try:
      return await call
    finally:
      end, final_ms = self._change_active(-1)
      charge.busy_ms += (end - start) // 1_000_000
      charge.gpu_ms += final_ms - initial_ms


@dataclass(frozen=True)
class WorkerSpec:
  role: Role = Role.TRAINER
  base: str = ""
  lora: bool = False
  exclusive: bool = False
  train_run: str | None = None
  gpus: int = 1
  shareable = property(lambda s: s.role == Role.SAMPLER or (s.lora and not s.exclusive))
  movable = property(lambda s: s.role == Role.TRAINER and s.gpus == 1 and s.lora)
  elastic = property(lambda s: s.role == Role.SAMPLER and not s.exclusive)


@dataclass(frozen=True)
class Run:
  id: str
  base: str
  rank: int
  session: str = ""
  model_path: str | None = None
  lora: dict = field(default_factory=dict)
  exclusive: bool = False
  role: Role = Role.TRAINER
  train_run: str | None = None
  gpus: int = 1
  account: str = ""
  spec = property(
    lambda s: WorkerSpec(s.role, s.base, s.rank > 0, s.exclusive, s.train_run if s.exclusive else None, s.gpus)
  )


@dataclass(frozen=True)
class TrainingRun:
  run: Run
  created: float
  status: RunStatus = RunStatus.FRESH
  owner: Owner | None = None
  snapshot: str | None = None
  deleted_at: float = 0.0
  counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))
  live = property(lambda s: s.status != RunStatus.DELETED)


@dataclass(frozen=True)
class Cmd:
  run: str
  entry_id: str
  op: Op
  body: bytes
  cost: int = 1
  stability: dict[str, StabSlice] | None = None
  custom_loss: dict | None = None
  request_id = property(lambda s: f"{s.run}/{s.entry_id}")


@dataclass(frozen=True)
class TrainCmd:
  seq: int
  cmd: Cmd
  uri: str | None = None
  owner: Owner | None = None
  claimed_at: float = 0.0
  gpus: tuple[int, ...] = ()
  snapshot: str | None = None
  version: str | None = None


@dataclass(frozen=True)
class Reply:
  ok: bool
  content_type: str
  body: bytes
  stability: dict[str, StabSlice] | None = None

  @classmethod
  def error(cls, exc: Exception) -> Reply:
    cat = "user" if isinstance(exc, (ValueError, KeyError)) else "server"
    return cls(
      False, "application/json", json.dumps({"error": f"{type(exc).__name__}: {exc}", "category": cat}).encode()
    )


@dataclass(frozen=True)
class Checkpoint:
  uri: str
  version: str
  size: int
  time: float = 0.0
  expires_at: float | None = None
  owned: bool = False
  meta: dict = field(default_factory=dict)

  @staticmethod
  def model_info(meta: dict) -> dict:
    info = {k: meta[k] for k in ("base", "rank", "lora") if k in meta}
    if info.get("rank"):
      t = meta.get("targets", ())
      info["flags"] = {"train_unembed": "lm_head" in t, "train_mlp": "gate_proj" in t, "train_attn": "q_proj" in t}
    return info


@dataclass(frozen=True)
class Effect:
  loaded: bool = False
  mutated: bool = False
  open_grad: bool = False
  checkpoint: Checkpoint | None = None


@dataclass(frozen=True)
class Event:
  id: str
  t: float
  kind: str
  body: dict


@dataclass(frozen=True)
class WorkerView:
  id: str
  spec: WorkerSpec
  gpus: tuple[int, ...] = ()
  bound: tuple[int, ...] = ()
  loaded: dict[str, bool] = field(default_factory=dict)  # run_id -> open_grad
  dirty: tuple[str, ...] = ()
  pid: int | None = None


@dataclass(frozen=True)
class WorkerGoal:
  spec: WorkerSpec
  gpus: tuple[int, ...] = ()
  keep_runs: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainCall:
  req_id: str
  worker: str
  spec: WorkerSpec
  gpus: tuple[int, ...]
  cmd: Cmd
  run: Run
  snapshot: str | None = None
  version: str | None = None


@dataclass(frozen=True)
class SampleCall:
  req_id: str
  worker: str
  spec: WorkerSpec
  gpus: tuple[int, ...]
  cmd: Cmd
  version: str | None = None
  attempt: int = 0


@dataclass(frozen=True)
class TrainDone:
  req_id: str
  worker: str
  ok: bool = True
  reply: Reply | None = None
  charge: Charge | None = None
  effect: Effect | None = None
  duration_s: float = 0.0
  dead: bool = False
  pid: int | None = None


@dataclass(frozen=True)
class SampleDone:
  req_id: str
  worker: str
  attempt: int = 0
  ok: bool = True
  reply: Reply | None = None
  charge: Charge | None = None
  duration_s: float = 0.0
  dead: bool = False
  pid: int | None = None


@dataclass(frozen=True)
class SavedSnap:
  worker: str
  run_id: str
  version: str | None


@dataclass(frozen=True)
class NodeSnapshot:
  node: str
  boot_id: str
  gpus: int = 0
  gpu_mib: int = 0
  draining: bool = False
  lag: float = 0.0
  want_sweep: bool = False
  workers: tuple[WorkerView, ...] = ()
  staged: tuple[str, ...] = ()
  active: tuple[str, ...] = ()
  train_done: tuple[TrainDone, ...] = ()
  sample_done: tuple[SampleDone, ...] = ()
  saved: tuple[SavedSnap, ...] = ()
  parked: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class NodePlan:
  workers: dict[str, WorkerGoal] = field(default_factory=dict)
  train: tuple[TrainCall, ...] = ()
  sample: tuple[SampleCall, ...] = ()
  want_samples: tuple[str, ...] = ()
  stage: tuple[str, ...] = ()
  sweep: tuple[str, ...] | None = None
  ack: tuple[str, ...] = ()
  reset: bool = False


def entry_sort_key(entry_id: str) -> tuple[int, int]:
  ms, seq = entry_id.split("-", 1)
  return int(ms), int(seq)


def parse_uri(uri: str) -> tuple[str, str]:
  run, sep, cid = uri.removeprefix("tinker://").partition("/")
  parts = f"{run}/{cid}".split("/")
  check(uri.startswith("tinker://") and sep and "" not in parts and ".." not in parts, f"bad checkpoint URI {uri}")
  return run, cid


CUSTOM_LOSS_ROOTS = frozenset({"torch", "math", "operator", "_operator"})
CUSTOM_LOSS_BLOCKED_METHODS = frozenset({"item", "numpy", "tolist", "backward"})


def safe_getattr(obj, attr, *default):
  check(isinstance(attr, str) and attr and not attr.startswith("_"), f"disallowed custom loss attribute {attr!r}")
  return getattr(obj, attr, *default)


def validate_custom_loss_fn(target: str, args=None) -> None:
  if target == "builtins.getattr":
    if args is not None and len(args) >= 2:
      a = args[1]
      check(isinstance(a, str) and a and not a.startswith("_"), f"disallowed custom loss attribute {a!r}")
    return
  head, *parts = target.split(".")
  check(
    head in CUSTOM_LOSS_ROOTS and parts and not any(p.startswith("_") for p in parts),
    f"disallowed custom loss function {target!r}",
  )


def validate_custom_loss_method(target: str) -> None:
  check(
    target not in CUSTOM_LOSS_BLOCKED_METHODS and not target.startswith("_"),
    f"disallowed custom loss method {target!r}",
  )


def validate_custom_loss(spec: dict) -> None:
  inputs = spec.get("inputs") or []
  check(
    inputs and inputs[0].get("name") == "logprobs" and inputs[0].get("rank") in (1, 2),
    "custom loss must declare 'logprobs' first with rank 1 or 2",
  )
  check(all(i.get("rank") in (0, 1, 2) and i.get("name") for i in inputs), "invalid custom loss input")
  graph = spec.get("graph") or {}
  nodes = graph.get("nodes") or []
  check(graph.get("format") == 1 and nodes and nodes[-1].get("op") == "output", "invalid custom loss graph")
  for node in nodes:
    op, target = node.get("op"), str(node.get("target") or "")
    if op == "call_function":
      validate_custom_loss_fn(target, node.get("args"))
    elif op == "call_method":
      validate_custom_loss_method(target)
    else:
      check(op in ("placeholder", "output"), f"disallowed custom loss op {op!r}")
