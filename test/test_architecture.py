"""Keep the SDK codec, durable controller and node workers independently importable."""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tinyrl"
EDGES = {
  "core": {"core"},
  "proto": {"proto"},
  "wire": {"core", "proto"},
  "control": {"core", "control"},
  "workers": {"core", "wire", "storage", "workers"},
  "storage": {"core", "storage"},
  "node": {"core", "storage", "workers"},
  "api": {"core", "wire", "control", "api"},
}


def layer(module):
  name = module.split(".")[1] if "." in module else ""
  return "core" if name in ("", "helpers", "types") else name


class TestArchitecture(unittest.TestCase):
  def test_package_dependencies_follow_the_data_flow(self):
    for file in ROOT.rglob("*.py"):
      module = ".".join(file.relative_to(ROOT.parent).with_suffix("").parts).removesuffix(".__init__")
      if layer(module) == "proto":
        continue
      for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node, ast.Import):
          targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
          targets = [node.module] if node.module != "tinyrl" else [f"tinyrl.{a.name}" for a in node.names]
        else:
          continue
        for target in targets:
          if not target:
            continue
          if module == "tinyrl.types":
            self.assertIn(target.partition(".")[0], sys.stdlib_module_names, target)
          if target == "sqlite3":
            self.assertIn(module, ("tinyrl.control.db", "tinyrl.control.upgrade"))
          if target.startswith("tinyrl."):
            if module == "tinyrl.api.resources" and layer(target) == "storage" and node.col_offset:
              continue
            self.assertIn(layer(target), EDGES[layer(module)], f"{module} imports {target}")
