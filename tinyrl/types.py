"""Domain and RPC contract types shared by gateway, controller, node daemon, and workers (stdlib only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from time import time_ns

MAX_LORAS, MAX_SEQS = 16, 256  # vLLM engine limits: --max-loras and max captured CUDA-graph batch size

Role = StrEnum("Role", "TRAINER SAMPLER")
Ev = StrEnum("Ev", "RUN_CREATED ASSIGNED RUN_DELETED NODE_UP NODE_LOST PLACED UNPLACED")
RunStatus = StrEnum("RunStatus", "FRESH LIVE SAVED LOST DELETED")  # fresh -> live <-> saved, live -> lost, * -> deleted
OPS = "CREATE_MODEL FORWARD_BACKWARD OPTIM_STEP SAVE_WEIGHTS SAVE_WEIGHTS_FOR_SAMPLER SAVE_WEIGHTS_EXTERNAL LOAD_WEIGHTS DELETE_MODEL SAMPLE"
Op = StrEnum("Op", OPS)
SAVE_KINDS = {
  Op.SAVE_WEIGHTS: "weights",
  Op.SAVE_WEIGHTS_FOR_SAMPLER: "sampler_weights",
  Op.SAVE_WEIGHTS_EXTERNAL: "external_weights",
}

StabSlice = tuple[str, int, int]
Owner = tuple[str, str, str]  # (worker, node, boot_id)


class FencedError(RuntimeError):
  """Raised when a stale or expired node incarnation calls the controller (maps to HTTP 409)."""


class DisplacedError(FencedError):
  """A different process took this node name; this daemon must exit."""


def lost_model(run: str) -> KeyError:
  return KeyError(f"model {run} lost its unsaved steps when its trainer stopped. Restore from a saved checkpoint.")


def boot_epoch(boot: str) -> tuple[str, int]:
  """A normal process starts at zero; lease resets advance that same process's counter."""
  process, slash, counter = boot.rpartition("/")
  return (process, int(counter)) if slash and counter.isascii() and counter.isdecimal() else (boot, 0)


@dataclass
class Charge:
  started_ms: int = field(default_factory=lambda: time_ns() // 1_000_000)  # entry ids start with Unix time
  busy_ms: int = 0
  gpu_ms: float = 0.0


def blocks(total: int, width: int) -> list[tuple[int, ...]]:
  step = width if width > 0 and total % width == 0 else 1
  return [tuple(range(i, i + width)) for i in range(0, total - width + 1, step)] if 1 <= width <= total else []


@dataclass(frozen=True)
class WorkerSpec:
  role: Role = Role.TRAINER
  base: str = ""
  lora: bool = False
  exclusive: bool = False
  train_run: str | None = None
  gpus: int = 1

  @property
  def sampler(self) -> bool:
    return self.role == Role.SAMPLER

  @property
  def shareable(self) -> bool:
    return self.sampler or (self.lora and not self.exclusive)

  @property
  def movable(self) -> bool:
    return self.role == Role.TRAINER and self.gpus == 1 and self.lora

  @property
  def elastic(self) -> bool:
    return self.sampler and not self.exclusive


LORA_TARGETS = {
  "train_attn": {"q_proj", "k_proj", "v_proj", "o_proj"},
  "train_mlp": {"gate_proj", "up_proj", "down_proj"},
  "train_unembed": {"lm_head"},
}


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

  def billing_account(self, lookup):
    owner = (lookup(self.train_run) or self) if self.train_run and not self.account else self
    return owner.account or owner.session or owner.id

  @cached_property
  def spec(self) -> WorkerSpec:
    tr = self.train_run if self.exclusive else None
    return WorkerSpec(self.role, self.base, self.rank > 0, self.exclusive, tr, self.gpus)


@dataclass(frozen=True)
class Cmd:
  run: str
  entry_id: str
  op: Op
  body: bytes
  cost: int = 1
  stability: dict[str, StabSlice | bytes] | None = None
  custom_loss: dict | None = None
  model: Run | None = None
  snapshot: str | None = None
  version: str | None = None
  attempt: int = 0

  @property
  def request_id(self) -> str:
    return f"{self.run}/{self.entry_id}"


@dataclass(frozen=True)
class Reply:
  ok: bool
  content_type: str
  body: bytes
  stability: dict[str, StabSlice | bytes] | None = None

  @classmethod
  def json(cls, **fields) -> Reply:
    return cls(True, "application/json", json.dumps(fields).encode())

  @classmethod
  def error(cls, exc: Exception) -> Reply:
    cat = "user" if isinstance(exc, (ValueError, KeyError)) else "server"
    msg = json.dumps({"error": f"{type(exc).__name__}: {exc}", "category": cat}).encode()
    return cls(False, "application/json", msg)


@dataclass(frozen=True)
class Checkpoint:
  uri: str
  version: str
  size: int
  time: float = 0.0
  expires_at: float | None = None
  owned: bool = False
  meta: dict = field(default_factory=dict)

  def for_run(self, run: Run) -> Checkpoint:
    """Keep the effective adapter configuration with the immutable weights, independent of the source run's lifetime."""
    definition = {"base": run.base, "rank": run.rank, "lora": run.rank > 0, "lora_config": run.lora}
    return replace(self, meta=definition | self.meta)

  def definition(self, source: Run | None = None) -> tuple[str, int | None, dict]:
    """Older published checkpoints can fill their missing definition from their source run."""
    base = self.meta.get("base") or (source.base if source else "")
    rank = self.meta.get("rank", source.rank if source else None)
    config = self.meta.get("lora_config", source.lora if source else {}) | self.meta.get("flags", {})
    if rank is not None:
      rank = int(rank)
      config = config | {"rank": rank}
    return base, rank, config

  def sampling_model(self, base, lora):
    """The physical worker configuration named by this version. Older checkpoints can omit either field."""
    return self.meta.get("base") or base, self.meta.get("lora", bool(int(self.meta.get("rank", lora) or 0)))


@dataclass(frozen=True)
class Residency:
  open_grad: bool = False
  revision: str | None = None
  snapshot: str | None = None


@dataclass(frozen=True)
class Event:
  id: str
  t: float
  kind: str
  body: dict


@dataclass(frozen=True)
class LocalWorker:
  """One observation from a node. Durations are relative to its observation time."""

  current: tuple[int, ...] = ()
  bound: tuple[int, ...] = ()
  holding: tuple[str, ...] | dict[str, int] = ()  # samplers report the exact delivery attempt
  busy: bool = False
  resident_s: float | None = None
  switch_s: float = 0.0
  idle_s: float | None = None
  gpu_ms: float = 0.0
  loaded: dict[str, Residency] = field(default_factory=dict)
  pid: int | None = None
  spec: WorkerSpec | None = None
  offering: str | None = None  # The loaded run whose snapshot is ready for the controller to take.

  def holds(self, call):
    """Trainers and older samplers report IDs. Current samplers also identify the delivery."""
    if isinstance(self.holding, dict):
      return self.holding.get(call.id) == call.attempt
    return call.id in self.holding


@dataclass(frozen=True)
class Completion:
  reply: Reply
  charge: Charge | None = None
  attempt: int = 0
  residency: Residency | None = None
  checkpoint: Checkpoint | None = None
  dead: bool = False


@dataclass(frozen=True)
class NodeStatus:
  gpus: int
  draining: bool = False
  lag: float = 0.0
  workers: dict[str, LocalWorker] = field(default_factory=dict)
  staged: tuple[str, ...] = ()
  want_sweep: bool = False
  completed: tuple[tuple[str, str, Completion], ...] = ()


@dataclass(frozen=True)
class Grant:
  """Calls assigned to a single physical worker and GPU block."""

  worker: str
  spec: WorkerSpec
  gpus: tuple[int, ...]
  work: tuple[Cmd, ...]


class Release(StrEnum):
  PARK = "park"
  STOP = "stop"


@dataclass(frozen=True)
class DetachRun:
  run: str
  discard: Residency | None = None  # Authorizes dropping this exact physical revision.


@dataclass(frozen=True)
class NodePlan:
  grants: list[Grant] = field(default_factory=list)
  release: dict[str, Release | DetachRun] = field(default_factory=dict)
  stage: tuple[str, ...] = ()
  sweep: list[str] | None = None
  wake_after: float | None = None
  cancel: tuple[tuple[str, str, int], ...] = ()

  def actionable(self, status):
    if self.sweep is not None or status.draining:
      return True
    return bool(self.release or self.grants or self.cancel or set(self.stage).difference(status.staged))


def entry_sort_key(entry_id: str) -> tuple[int, int]:
  ms, seq = entry_id.split("-", 1)
  return int(ms), int(seq)


def parse_uri(uri: str) -> tuple[str, str]:
  scheme, _, path = uri.partition("://")
  run, sep, cid = path.partition("/")
  if scheme != "tinker" or not sep or {"", ".."}.intersection(path.split("/")):
    raise ValueError(f"bad checkpoint URI {uri}")
  return run, cid


# A custom loss reads numeric tensor values and their shape. Request data never names a Python module to import.
CUSTOM_NAMESPACES = "torch torch.functional torch.nn.functional torch.special torch.linalg torch.fft math".split()
CUSTOM_OPERATORS = set(
  "abs add and_ contains eq floordiv ge getitem gt invert is_ is_not le lshift lt matmul mod mul ne neg not_ or_ pos pow rshift sub truediv xor".split()
)
TENSOR_ATTRIBUTES = set(
  "T mT H mH shape ndim dtype device layout real imag values indices is_cuda requires_grad".split()
)


def validate_custom_loss(spec: dict) -> list[dict]:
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
  names = {inp["name"] for inp in inputs}
  for node in nodes:
    op, target = node.get("op"), str(node.get("target") or "")
    if op == "call_function":
      if target == "builtins.getattr":
        args = node.get("args", ())
        if len(args) != 2 or not isinstance(args[1], str) or args[1] not in TENSOR_ATTRIBUTES:
          raise ValueError("custom loss getattr requires a public literal attribute")
      else:
        namespace, _, field = target.rpartition(".")
        numeric = namespace in CUSTOM_NAMESPACES or (
          namespace in ("operator", "_operator") and field in CUSTOM_OPERATORS
        )
        if not numeric or not field or field.startswith("_"):
          raise ValueError(f"disallowed custom loss function {target!r}")
    elif op == "call_method":
      if not target or target in {"item", "numpy", "tolist", "backward"} or target.startswith("_"):
        raise ValueError(f"disallowed custom loss method {target!r}")
    elif op == "placeholder" and target not in names:
      raise ValueError(f"undeclared custom loss input {target!r}")
    elif op not in ("placeholder", "output"):
      raise ValueError(f"disallowed custom loss op {op!r}")
  return nodes
