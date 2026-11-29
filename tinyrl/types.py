"""Domain and node-wire types shared by gateway, controller, node daemon, and workers (stdlib only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from time import time_ns

MAX_LORAS, MAX_SEQS = 16, 256  # vLLM engine limits: --max-loras and max captured CUDA-graph batch size
Role = StrEnum("Role", "TRAINER SAMPLER")
Ev = StrEnum("Ev", "RUN_CREATED RUN_DELETED NODE_UP NODE_LOST PLACED UNPLACED")
RunStatus = StrEnum("RunStatus", "FRESH LIVE SAVED LOST DELETED")
Op = StrEnum(
  "Op",
  "CREATE_MODEL FORWARD_BACKWARD OPTIM_STEP SAVE_WEIGHTS SAVE_WEIGHTS_FOR_SAMPLER SAVE_WEIGHTS_EXTERNAL LOAD_WEIGHTS DELETE_MODEL SAMPLE",
)
TaskKind = StrEnum("TaskKind", "TRAIN SAMPLE PARK SAVE DROP STOP")
Owner = tuple[str, str, str]  # (worker, node, boot_id)
StabSlice = tuple[str, int, int]  # (store_reference, byte_offset, byte_length)

CUSTOM_LOSS_ROOTS = frozenset({"torch", "math", "operator", "_operator"})
CUSTOM_LOSS_HOST_METHODS = frozenset({"item", "numpy", "tolist", "backward"})
CUSTOM_LOSS_BLOCKED_TORCH = frozenset(
  {
    "load",
    "save",
    "hub",
    "serialization",
    "package",
    "jit",
    "onnx",
    "export",
    "compile",
    "utils",
    "distributed",
    "library",
    "compiler",
    "fx",
  }
)
CUSTOM_LOSS_BLOCKED_OPERATOR = frozenset({"attrgetter", "methodcaller"})


@dataclass
class Charge:
  started_ms: int = field(default_factory=lambda: time_ns() // 1_000_000)  # entry ids start with Unix time
  busy_ms: int = 0
  gpu_ms: float = 0.0


class FencedError(RuntimeError):
  pass


class RequestGoneError(LookupError):
  pass


class QueueFullError(RuntimeError):
  pass


@dataclass(frozen=True)
class WorkerSpec:
  role: Role = Role.TRAINER
  base: str = ""
  lora: bool = False
  exclusive: bool = False
  train_run: str | None = None
  gpus: int = 1

  @property
  def shareable(self) -> bool:
    return self.role == Role.SAMPLER or (self.lora and not self.exclusive)

  @property
  def movable(self) -> bool:
    return self.role == Role.TRAINER and self.gpus == 1 and self.lora

  @property
  def elastic(self) -> bool:
    return self.role == Role.SAMPLER and not self.exclusive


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

  @property
  def spec(self) -> WorkerSpec:
    return WorkerSpec(
      self.role, self.base, self.rank > 0, self.exclusive, self.train_run if self.exclusive else None, self.gpus
    )


@dataclass(frozen=True)
class Cmd:
  run: str
  entry_id: str
  op: Op
  body: bytes
  cost: int = 1
  stability: dict[str, StabSlice] | None = None
  custom_loss: dict | None = None

  @property
  def request_id(self) -> str:
    return f"{self.run}/{self.entry_id}"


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
      targets = meta.get("targets", ())
      info["flags"] = {
        "train_unembed": "lm_head" in targets,
        "train_mlp": "gate_proj" in targets,
        "train_attn": "q_proj" in targets,
      }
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
class Task:
  id: str
  kind: TaskKind
  worker: str = ""
  spec: WorkerSpec = WorkerSpec()
  gpus: tuple[int, ...] = ()
  cmd: Cmd | None = None
  run: Run | None = None
  run_id: str = ""
  snapshot: str | None = None
  version: str | None = None
  attempt: int = 0


@dataclass(frozen=True)
class Done:
  id: str
  ok: bool = True
  reply: Reply | None = None
  charge: Charge | None = None
  effect: Effect | None = None
  saved: str | None = None
  duration_s: float = 0.0
  dead: bool = False
  pid: int | None = None


@dataclass(frozen=True)
class WorkerInfo:
  worker: str
  spec: WorkerSpec
  gpus: tuple[int, ...] = ()
  bound: tuple[int, ...] = ()
  loaded: dict[str, bool] = field(default_factory=dict)
  pid: int | None = None


@dataclass(frozen=True)
class NodeMsg:
  kind: str  # "hello" | "events"
  node: str
  boot_id: str
  gpus: int = 0
  gpu_mib: int = 0
  draining: bool = False
  lag: float = 0.0
  want_sweep: bool = False
  workers: tuple[WorkerInfo, ...] = ()
  staged: tuple[str, ...] | None = None
  exited: tuple[str, ...] = ()
  active: tuple[str, ...] = ()
  done: tuple[Done, ...] = ()


@dataclass(frozen=True)
class ControlMsg:
  ack: tuple[str, ...] = ()
  tasks: tuple[Task, ...] = ()
  cancel: tuple[str, ...] = ()
  stage: tuple[str, ...] = ()
  sweep: tuple[str, ...] | None = None
  reset: bool = False


def entry_sort_key(entry_id: str) -> tuple[int, int]:
  ms, seq = entry_id.split("-", 1)
  return int(ms), int(seq)


def parse_uri(uri: str) -> tuple[str, str]:
  if not uri.startswith("tinker://"):
    raise ValueError(f"bad checkpoint URI {uri}")
  run, sep, checkpoint_id = uri.removeprefix("tinker://").partition("/")
  parts = f"{run}/{checkpoint_id}".split("/")
  if not sep or "" in parts or ".." in parts:
    raise ValueError(f"bad checkpoint URI {uri}")
  return run, checkpoint_id


def validate_custom_loss_fn(target: str, args=(), kwargs=None) -> None:
  if target == "builtins.getattr":
    if (
      kwargs
      or len(args) != 2
      or not isinstance(args[1], str)
      or args[1].startswith("_")
      or args[1] in CUSTOM_LOSS_HOST_METHODS
    ):
      raise ValueError(f"disallowed custom loss getattr {args!r}")
    return
  head, *parts = target.split(".")
  if head not in CUSTOM_LOSS_ROOTS or not parts or any(not p or p.startswith("_") for p in parts):
    raise ValueError(f"disallowed custom loss function {target!r}")
  if head == "torch" and parts[0] in CUSTOM_LOSS_BLOCKED_TORCH:
    raise ValueError(f"disallowed custom loss function {target!r}")
  if head in ("operator", "_operator") and parts[0] in CUSTOM_LOSS_BLOCKED_OPERATOR:
    raise ValueError(f"disallowed custom loss function {target!r}")


def validate_custom_loss(spec: dict) -> None:
  inputs = spec.get("inputs") or []
  if not inputs or inputs[0].get("name") != "logprobs" or inputs[0].get("rank") not in (1, 2):
    raise ValueError("custom loss must declare 'logprobs' first with rank 1 or 2")
  for inp in inputs:
    if inp.get("rank") not in (0, 1, 2) or not inp.get("name"):
      raise ValueError(f"invalid custom loss input {inp!r}")
  graph = spec.get("graph") or {}
  nodes = graph.get("nodes") or []
  if graph.get("format") != 1 or not nodes or nodes[-1].get("op") != "output":
    raise ValueError("invalid custom loss graph")
  for n in nodes:
    op, target = n.get("op"), str(n.get("target") or "")
    if op == "call_function":
      validate_custom_loss_fn(target, n.get("args") or (), n.get("kwargs") or {})
    elif op == "call_method":
      if target in CUSTOM_LOSS_HOST_METHODS or target.startswith("_"):
        raise ValueError(f"disallowed custom loss method {target!r}")
    elif op not in ("placeholder", "output"):
      raise ValueError(f"disallowed custom loss op {op!r}")
