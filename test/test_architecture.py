"""Enforces the one-way package DAG, SQL isolation, and structural regression invariants."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path

import msgspec

from tinyrl import custom_loss
from tinyrl.api.catalog import ExternalTransfers
from tinyrl.control.controller import Controller
from tinyrl.control.db import DB, SessionRecord
from tinyrl.types import Op, Reply, Role, Run

ROOT = Path(__file__).resolve().parents[1] / "tinyrl"

# Allowed outgoing package/module edges (anything outside this table fails the test).
ALLOWED_EDGES: dict[str, set[str]] = {
  "core": {"core"},
  "proto": {"proto"},
  "wire": {"core", "proto"},
  "storage": {"core", "storage"},
  "control": {"core", "control"},
  "workers": {"core", "wire", "storage", "workers"},
  "node": {"core", "storage", "workers"},
  "api": {"core", "wire", "control", "api"},  # storage only allowed lazily in api/catalog.py
}


def layer_of(module: str) -> str:
  parts = module.split(".")
  if len(parts) == 1:
    return "core"
  sub = parts[1]
  if sub in ("helpers", "trace", "types", "custom_loss"):
    return "core"
  if sub in ("proto", "wire", "storage", "control", "workers", "node", "api"):
    return sub
  raise AssertionError(f"unclassified tinyrl module: {module}")


def iter_source_files():
  for directory, _, files in os.walk(ROOT):
    if "tinyrl/proto" in directory.replace("\\", "/"):
      continue
    for name in sorted(files):
      if name.endswith(".py"):
        path = Path(directory, name)
        rel = path.relative_to(ROOT.parent).with_suffix("")
        mod = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        yield path, mod


class TestArchitecture(unittest.TestCase):
  def test_strict_one_way_layer_dag(self):
    violations = []
    for path, mod in iter_source_files():
      src_layer = layer_of(mod)
      allowed = ALLOWED_EDGES[src_layer]
      tree = ast.parse(path.read_text(), str(path))
      for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Import):
          targets = [a.name for a in node.names if a.name.startswith("tinyrl")]
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tinyrl"):
          targets = [node.module]
          if node.module == "tinyrl":
            targets = [f"tinyrl.{a.name}" for a in node.names if a.name not in ("Cmd", "Reply", "Run")]
        for target in targets:
          dst_layer = layer_of(target)
          if mod == "tinyrl.api.catalog" and dst_layer == "storage" and node.col_offset > 0:
            continue  # lazy Store import solely for external-weight transfers
          if dst_layer not in allowed:
            violations.append(f"{mod} ({src_layer}) -> {target} ({dst_layer})")
    self.assertEqual(violations, [], f"layer boundary violations: {violations}")

  def test_types_module_is_stdlib_only(self):
    tree = ast.parse((ROOT / "types.py").read_text())
    internal = [
      node.module
      for node in ast.walk(tree)
      if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tinyrl")
    ]
    self.assertEqual(internal, [])

  def test_db_is_sole_module_speaking_sql(self):
    offenders = []
    for path, mod in iter_source_files():
      if mod == "tinyrl.control.db":
        continue
      tree = ast.parse(path.read_text(), str(path))
      for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "sqlite3" for a in node.names):
          offenders.append(f"{mod}: imports sqlite3")
        elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
          offenders.append(f"{mod}: imports sqlite3")
        elif (
          isinstance(node, ast.Call)
          and isinstance(node.func, ast.Attribute)
          and node.func.attr in ("execute", "executescript", "one")
          and isinstance(node.func.value, ast.Attribute)
          and node.func.value.attr == "db"
        ):
          offenders.append(f"{mod}:{node.lineno}: calls .db.{node.func.attr}()")
    self.assertEqual(offenders, [])

  def test_api_does_not_touch_ctrl_db_or_mutate_runs(self):
    offenders = []
    for path, mod in iter_source_files():
      if layer_of(mod) != "api":
        continue
      tree = ast.parse(path.read_text(), str(path))
      for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "db" and isinstance(node.value, ast.Name):
          offenders.append(f"{mod}:{node.lineno}: accesses {node.value.id}.db")
        if (
          isinstance(node, ast.Subscript)
          and isinstance(node.ctx, (ast.Store, ast.Del))
          and isinstance(node.value, ast.Attribute)
          and node.value.attr == "runs"
        ):
          offenders.append(f"{mod}:{node.lineno}: mutates .runs[...]")
    self.assertEqual(offenders, [])

  def test_legacy_two_tuple_session_row_decodes_via_struct(self):
    with tempfile.TemporaryDirectory() as tmp:
      db = DB(f"{tmp}/tinyrl.db")
      try:
        legacy_blob = msgspec.msgpack.encode((123.0, {"k": "v"}))
        with db:
          db.execute("INSERT INTO sessions VALUES (?,?,?,?)", ("s-legacy", 1, 125.0, legacy_blob))
        loaded = db.load_session("s-legacy")
        self.assertEqual(loaded, (123.0, 125.0, {"k": "v"}, {}, True))
        rec = msgspec.msgpack.decode(legacy_blob, type=SessionRecord)
        self.assertEqual((rec.created, rec.meta, rec.extra), (123.0, {"k": "v"}, {}))
      finally:
        db.close()

  def test_custom_loss_blocks_dunder_and_dynamic_getattr(self):
    base_inputs = [{"name": "logprobs", "rank": 1}]
    for bad_attr in ("__class__", "_private", {"ref": "logprobs"}):
      spec = {
        "inputs": base_inputs,
        "graph": {
          "format": 1,
          "nodes": [
            {"op": "placeholder", "name": "lp", "target": "logprobs"},
            {"op": "call_function", "name": "g", "target": "builtins.getattr", "args": [{"ref": "lp"}, bad_attr]},
            {"op": "output", "name": "out", "target": "output", "args": [{"ref": "g"}]},
          ],
        },
      }
      with self.assertRaises(ValueError):
        custom_loss.validate_spec(spec)
    with self.assertRaises(ValueError):
      custom_loss.safe_getattr(object(), "__class__")
    self.assertEqual(custom_loss.safe_getattr("abc", "upper")(), "ABC")

  def test_external_transfers_purge_expired_removes_tempdir(self):
    transfers = ExternalTransfers()
    stage = tempfile.mkdtemp(prefix="tinyrl-ext-test-")
    transfers.downloads["tok"] = (stage, 10.0)
    transfers.uploads["up"] = {"dir": stage, "expires": 10.0}
    transfers.purge_expired(now=11.0)
    self.assertEqual(transfers.downloads, {})
    self.assertEqual(transfers.uploads, {})
    self.assertFalse(os.path.exists(stage))

  def test_sample_completions_pruned_on_delete_run(self):
    ctrl = Controller(":memory:")
    try:
      ctrl.create_run(Run("samp-gc", "tiny", 1, role=Role.SAMPLER))
      req_id = ctrl.submit_command("samp-gc", Op.SAMPLE, b"{}", schedule=False)
      ctrl.finish_sample(req_id, None, Reply(True, "application/octet-stream", b"ok"), None, 0)
      self.assertIn(("samp-gc", 0), ctrl.samples.completions)
      ctrl.delete_run("samp-gc")
      self.assertNotIn(("samp-gc", 0), ctrl.samples.completions)
      self.assertNotIn(("samp-gc", 0), ctrl.samples.completion_events)
    finally:
      ctrl.db.close()

  def test_sample_completions_pruned_on_maintain_gc(self):
    ctrl = Controller(":memory:")
    try:
      ctrl.samples.completions["samp-orphan", 0] = [(1, "samp-orphan/1-1", True, 2)]
      ctrl.gc_due = 0.0
      ctrl.maintain()
      self.assertNotIn(("samp-orphan", 0), ctrl.samples.completions)
    finally:
      ctrl.db.close()


if __name__ == "__main__":
  unittest.main()
