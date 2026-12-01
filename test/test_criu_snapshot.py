import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tinyrl.workers import snapshot
from tinyrl.workers.vllm import VLLM


class TestSnapshot(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.enterContext(patch.object(snapshot, "runtime", return_value=("4.2.1", str(self.folder))))

  def executable(self, name, text):
    path = self.folder / name
    path.write_text("#!/bin/sh\nset -eu\n" + text)
    path.chmod(0o700)

  def test_42_plugin_passes_the_map_to_the_real_helper_only_at_restore(self):
    self.enterContext(patch.object(snapshot, "gpu_info", return_value="GPU-B"))
    self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"))
    output = self.folder / "calls"
    self.executable("cuda-checkpoint", 'echo "$@" >> "$LOG"\n')
    self.executable(
      "criu",
      """cuda-checkpoint --get-state --pid 123
cuda-checkpoint --action restore --pid 123
cuda-checkpoint --action unlock --pid 123
""",
    )
    with patch.dict(os.environ, PATH=str(self.folder) + os.pathsep + os.environ["PATH"], LOG=str(output)):
      snapshot.restore_criu(str(self.folder), ("GPU-A", ["123"]))
    self.assertEqual(
      output.read_text().splitlines(),
      [
        "--get-state --pid 123",
        "--action restore --pid 123 --device-map GPU-A=GPU-B",
        "--action unlock --pid 123",
      ],
    )

  def test_native_mapping_and_same_gpu_legacy_restore(self):
    with patch.object(snapshot, "criu") as run:
      snapshot.restore_criu(str(self.folder), None)
      run.assert_called_once_with(
        "restore",
        str(self.folder),
        "--tcp-close",
        "-d",
        "--pidfile",
        f"{snapshot.RUN}/root.pid",
        "--plugin-option=cuda_plugin.device-map=auto",
      )
    with (
      patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-A"),
      patch.object(snapshot, "gpu_info", return_value="GPU-A"),
      patch.object(snapshot, "legacy_criu") as legacy,
    ):
      snapshot.restore_criu(str(self.folder), ("GPU-A", ["123"]))
      self.assertEqual(legacy.call_args.kwargs["mapping"], "")

  def test_42_rejects_a_successful_criu_exit_after_any_cuda_task_was_skipped_or_failed(self):
    self.executable("cuda-checkpoint", '[ "$2" != "restore" ] || exit 2\n')
    for commands in ("cuda-checkpoint --action restore --pid 1 || true\n", "cuda-checkpoint --action unlock --pid 1\n"):
      self.executable("criu", commands)
      with patch.dict(os.environ, PATH=str(self.folder) + os.pathsep + os.environ["PATH"]):
        with self.assertRaisesRegex(RuntimeError, "incomplete CUDA restore|CUDA restore failed"):
          snapshot.legacy_criu("restore", str(self.folder), env=os.environ, expected=["1", "2"])

  def test_namespace_exposes_socket_only_after_restore_and_exits_with_the_saved_server(self):
    (self.folder / "meta.json").write_text(json.dumps({"legacy": None, "sock": "saved.sock"}))
    (self.folder / "root.pid").write_text("31")
    alias = self.folder / "ready.sock"
    self.enterContext(patch.object(snapshot, "RUN", str(self.folder)))
    self.enterContext(patch.object(snapshot, "run"))
    self.enterContext(patch.object(os, "makedirs"))
    self.enterContext(patch.object(os, "scandir"))
    with patch.object(snapshot, "restore_criu", side_effect=RuntimeError("incomplete CUDA restore")):
      with self.assertRaisesRegex(RuntimeError, "incomplete CUDA restore"):
        snapshot.restore_here(str(self.folder), alias.name)
      self.assertFalse(alias.is_symlink())
    with (
      patch.object(snapshot, "restore_criu"),
      patch.object(os, "wait", side_effect=[(27, 0), (31, 13 << 8)]) as wait,
      self.assertRaises(SystemExit) as stopped,
    ):
      snapshot.restore_here(str(self.folder), alias.name)
    self.assertEqual(stopped.exception.code, 13)
    self.assertEqual(wait.call_count, 2)
    self.assertEqual(os.readlink(alias), "saved.sock")

  def test_cache_identity_separates_plugin_images_from_old_cache_and_criu_versions(self):
    self.enterContext(patch.object(os.path, "isdir", return_value=True))
    with (
      patch.object(snapshot, "gpu_info", return_value="600, H100"),
      patch.object(snapshot.importlib.metadata, "version", return_value="0.32"),
    ):
      legacy = hashlib.sha256(json.dumps([["serve"], "0.32", "600, H100"]).encode()).hexdigest()[:16]
      self.assertNotEqual(key := snapshot.key(["serve"], "0"), legacy)
      self.assertEqual(snapshot.key(["serve"], "1"), key)
      with patch.object(snapshot, "runtime", return_value=("4.3.1", "/x")):
        self.assertNotEqual(snapshot.key(["serve"], "0"), key)

  def test_native_dump_requires_a_remappable_cuda_image_before_publication(self):
    cache = self.folder / "cache"
    name = self.folder / "server"
    remap = self.folder / "link_remap.1"
    self.enterContext(patch.object(snapshot.glob, "glob", side_effect=lambda _: [str(remap)] if remap.exists() else []))
    with (
      patch.object(snapshot, "runtime", return_value=("4.3.1", "/lib")),
      patch.object(snapshot, "criu", side_effect=lambda *a, **k: remap.touch()) as run,
    ):
      with self.assertRaisesRegex(RuntimeError, "remappable"):
        snapshot.save(12, str(cache), str(name), dict(os.environ, CUDA_VISIBLE_DEVICES="2"))
    self.assertFalse(remap.exists())
    self.assertFalse(cache.exists())
    self.assertFalse((self.folder / "cache.12").exists())
    self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")

  async def test_missing_criu_cold_starts_vllm(self):
    class Engine(VLLM):
      def __init__(self, url, base, lora, server):
        self.server = server

      async def ready(self):
        return self

    vllm = "tinyrl.workers.vllm"
    with (
      patch(vllm + ".models.local", return_value="/model"),
      patch(vllm + ".launch") as launch,
      patch.object(snapshot, "key", side_effect=FileNotFoundError("criu")),
      patch.object(Engine, "save_image", new_callable=AsyncMock) as save,
    ):
      engine = await Engine.start("base", False, env={"TINYRL_SNAPSHOTS": "/cache"})
    self.assertIs(engine.server, launch.return_value)
    self.assertIn("--uds", launch.call_args.args[0])
    save.assert_not_awaited()
