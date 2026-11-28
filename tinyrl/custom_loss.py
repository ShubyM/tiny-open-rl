"""Stdlib-only validation and allowlist for Tinker FX custom-loss graphs (shared by controller and trainer)."""

from __future__ import annotations

from collections.abc import Sequence

ALLOWED_ROOTS = frozenset({"torch", "math", "operator", "_operator"})
DISALLOWED_METHODS = frozenset({"item", "numpy", "tolist", "backward"})


def validate_call_function(target: str, args: Sequence | None = None) -> None:
  if target == "builtins.getattr":
    if args is not None and len(args) >= 2:
      attr = args[1]
      if not isinstance(attr, str) or not attr or attr.startswith("_"):
        raise ValueError(f"disallowed custom loss attribute {attr!r}")
    return
  head, *parts = target.split(".")
  if head not in ALLOWED_ROOTS or not parts or any(p.startswith("_") for p in parts):
    raise ValueError(f"disallowed custom loss function {target!r}")


def validate_call_method(target: str) -> None:
  if target in DISALLOWED_METHODS or target.startswith("_"):
    raise ValueError(f"disallowed custom loss method {target!r}")


def safe_getattr(obj, attr, *default):
  if not isinstance(attr, str) or not attr or attr.startswith("_"):
    raise ValueError(f"disallowed custom loss attribute {attr!r}")
  return getattr(obj, attr, *default)


def validate_spec(spec: dict) -> None:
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
  for node in nodes:
    op, target = node.get("op"), str(node.get("target") or "")
    if op == "call_function":
      validate_call_function(target, node.get("args"))
    elif op == "call_method":
      validate_call_method(target)
    elif op not in ("placeholder", "output"):
      raise ValueError(f"disallowed custom loss op {op!r}")
