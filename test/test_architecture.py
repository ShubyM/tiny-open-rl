"""Enforces the one-way package DAG, SQL isolation, and structural regression invariants."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path

from tinyrl import types
from tinyrl.api.gateway import purge_transfers
from tinyrl.control import pager
from tinyrl.control.controller import Controller
from tinyrl.types import (
  Checkpoint,
  NodePlan,
  NodeSnapshot,
  Op,
  Reply,
  Role,
  Run,
  WorkerSpec,
  WorkerView,
  safe_getattr,
  validate_custom_loss,
)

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
  "api": {"core", "wire", "control", "api"},  # storage only allowed lazily in api/gateway.py
}


def layer_of(module: str) -> str:
  parts = module.split(".")
  if len(parts) == 1:
    return "core"
  sub = parts[1]
  if sub in ("helpers", "types"):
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
          if mod == "tinyrl.api.gateway" and dst_layer == "storage" and node.col_offset > 0:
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

  def test_pager_timing_lives_outside_worker_view_and_prunes_on_schedule(self):
    w = WorkerView("w-ephemeral", WorkerSpec())
    for attr in ("resumed_at", "hold_until", "idle_until", "park_s", "gpu_ms"):
      self.assertFalse(hasattr(w, attr))
    key = ("n-ephemeral", "w-ephemeral")
    pager.timing(*key).hold_until = 42.0
    self.assertEqual(pager.timing(*key).hold_until, 42.0)
    self.assertIn(key, pager._TIMING)
    ctrl = Controller(":memory:")
    try:
      ctrl.sync(NodeSnapshot("n-other", "b-other", gpus=1))
      self.assertNotIn(key, pager._TIMING)
      for removed in ("runs", "service", "lag", "seen", "weights", "accounts_dirty"):
        self.assertFalse(hasattr(ctrl, removed), f"Controller must not shadow SQLite via .{removed}")
      for removed in ("NodeMsg", "ControlMsg", "TaskKind", "Task", "Done", "WorkerInfo"):
        self.assertFalse(hasattr(types, removed), f"Legacy delta wire type {removed} should be removed")
      self.assertTrue(hasattr(types, NodeSnapshot.__name__) and hasattr(types, NodePlan.__name__))
    finally:
      ctrl.db.close()

  def test_sql_checkpoint_and_session_search_cursor_pagination(self):
    ctrl = Controller(":memory:")
    try:
      ctrl.heartbeat_session("s1", project_id="p1", display_name="alpha", user_metadata={"team": "rl"})
      ctrl.heartbeat_session("s2", project_id="p2", display_name="beta", user_metadata={"team": "eval"})
      ctrl.create_run(Run("r1", "base-a", 8, session="s1"))
      ctrl.put_checkpoint(Checkpoint("tinker://r1/external_weights/c1", "v1", 10, 100.123456, meta={"base": "base-a"}))
      ctrl.put_checkpoint(Checkpoint("tinker://r1/external_weights/c2", "v2", 20, 200.654321, meta={"base": "base-a"}))
      p1, cur = ctrl.search_checkpoints(limit=1, project_ids=["p1"], checkpoint_type="external")
      self.assertEqual([c.uri for c in p1], ["tinker://r1/external_weights/c2"])
      self.assertIsNotNone(cur)
      p2, cur2 = ctrl.search_checkpoints(limit=1, project_ids=["p1"], checkpoint_type="external", cursor=cur)
      self.assertEqual([c.uri for c in p2], ["tinker://r1/external_weights/c1"])
      self.assertIsNone(cur2)
      sess, _ = ctrl.search_sessions(project_ids=["p1"], user_metadata={"team": "rl"})
      self.assertEqual(len(sess), 1)
      self.assertEqual(
        (sess[0]["session_id"], sess[0]["checkpoints_count"], sess[0]["checkpoint_storage_bytes"]), ("s1", 2, 30)
      )
    finally:
      ctrl.db.close()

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
        validate_custom_loss(spec)
    with self.assertRaises(ValueError):
      safe_getattr(object(), "__class__")
    self.assertEqual(safe_getattr("abc", "upper")(), "ABC")

  def test_purge_transfers_removes_expired_tokens_and_tempdir(self):
    stage = tempfile.mkdtemp(prefix="tinyrl-ext-test-")
    downloads = {"tok": (stage, 10.0)}
    uploads = {"up": {"dir": stage, "expires": 10.0}}
    purge_transfers(downloads, uploads, now=11.0)
    self.assertEqual((downloads, uploads), ({}, {}))
    self.assertFalse(os.path.exists(stage))

  def test_sample_completions_pruned_on_delete_run_and_maintain(self):
    ctrl = Controller(":memory:")
    try:
      ctrl.create_run(Run("samp-gc", "tiny", 1, role=Role.SAMPLER))
      req_id = ctrl.submit_command("samp-gc", Op.SAMPLE, b"{}", schedule=False)
      ctrl.finish_sample(req_id, None, Reply(True, "application/octet-stream", b"ok"), None, 0)
      self.assertIn(("samp-gc", 0), ctrl.samples.completions)
      ctrl.delete_run("samp-gc")
      self.assertNotIn(("samp-gc", 0), ctrl.samples.completions)
      self.assertNotIn(("samp-gc", 0), ctrl.samples.completion_events)
      ctrl.samples.completions["samp-orphan", 0] = [(1, "samp-orphan/1-1", True, 2)]
      ctrl.gc_due = 0.0
      ctrl.maintain()
      self.assertNotIn(("samp-orphan", 0), ctrl.samples.completions)
    finally:
      ctrl.db.close()


if __name__ == "__main__":
  unittest.main()
