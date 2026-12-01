import asyncio
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
        snapshot.atomic_dir(
          str(cache), lambda tmp: snapshot.dump_image(12, tmp, str(name), dict(os.environ, CUDA_VISIBLE_DEVICES="2"))
        )
    self.assertFalse(remap.exists())
    self.assertFalse(cache.exists())
    self.assertFalse((self.folder / "cache.12").exists())
    self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")

  async def test_concurrent_captures_with_the_same_namespace_pid_publish_one_complete_image(self):
    parent = self.folder / "cache"
    parent.mkdir()
    folder = str(parent / "image")
    stale = parent / "image.building"
    stale.mkdir()
    (stale / "old").touch()
    source = self.folder / "model"
    source.with_suffix(".log").write_text("source log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    with (
      concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor,
      patch.object(snapshot, "runtime", return_value=("4.3.1", "/lib")),
      patch.object(
        snapshot, "criu", side_effect=lambda _, tmp, *args, **kwargs: Path(tmp, "cuda-gpu-inventory.img").touch()
      ) as dump,
      patch.object(snapshot.glob, "glob", return_value=[]),
    ):

      def fill(tmp):
        snapshot.dump_image(2, tmp, str(source), env)

      captures = [executor.submit(snapshot.atomic_dir, folder, fill) for _ in range(2)]
      for task in captures:
        task.result(timeout=2)
    self.assertEqual(dump.call_count, 1)
    self.assertFalse((Path(folder) / "old").exists())
    self.assertEqual({p.name for p in parent.iterdir()}, {"image", ".publish-im.lock"})
    self.assertEqual((Path(folder) / "keep/model.log").read_text(), "source log")
    self.assertEqual(json.loads((Path(folder) / "meta.json").read_text()), {"legacy": None, "sock": "model.sock"})

  def test_concurrent_cold_starts_launch_only_one_source_sampler(self):
    import threading

    started, both_waiting = threading.Event(), threading.Event()

    def capture(command, **kwargs):
      scratch = Path(command[-2])
      started.set()
      self.assertTrue(both_waiting.wait(timeout=2))
      (scratch / "image").write_bytes(b"complete")

    def launch():
      snapshot.bootstrap(str(self.folder), ["serve"])

    with (
      patch.object(snapshot, "key", return_value="same-image"),
      patch.object(snapshot, "namespace", side_effect=lambda *args: list(args)),
      patch.object(snapshot.subprocess, "run", side_effect=capture) as boot,
      patch.object(snapshot, "restore_here") as restore,
      concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
    ):
      first = pool.submit(launch)
      self.assertTrue(started.wait(timeout=2))
      second = pool.submit(launch)
      both_waiting.set()
      first.result(timeout=2)
      second.result(timeout=2)
    self.assertEqual((boot.call_count, restore.call_count), (1, 2))
    self.assertEqual((self.folder / "same-image/image").read_bytes(), b"complete")

  def fake_vllm(self):
    path = self.folder / "vllm"
    path.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
    path.chmod(0o700)
    return dict(
      os.environ,
      PATH=f"{self.folder}:{os.environ['PATH']}",
      TINYRL_SNAPSHOTS=str(self.folder / "cache"),
      MARKERS=str(self.folder),
    )

  async def test_missing_criu_cold_starts_vllm(self):
    env = self.fake_vllm()
    self.executable("criu", "exit 1\n")
    with patch("tinyrl.workers.vllm.models.local", return_value="/model"):
      engine = await asyncio.wait_for(VLLM.start("base", False, env=env), 15)
    try:
      self.assertEqual(await engine.post("/echo", data=b"served"), b"served")
      # A real cold target, unlike the source of a snapshot, still has its parent-death signal.
      self.assertEqual(json.loads((self.folder / "source").read_text())[1], 9)
    finally:
      await engine.close()

  async def test_cancel_and_hard_node_loss_reap_the_capture_and_detached_cuda_helper(self):
    env = self.fake_vllm()
    self.require_namespaces()
    self.enterContext(patch("tinyrl.workers.vllm.models.local", return_value="/model"))
    self.enterContext(patch("tinyrl.workers.vllm.launch", side_effect=fixture_launch))
    for hard_loss in (False, True):
      with self.subTest(hard_loss=hard_loss):
        marker = self.folder / "capture"
        marker.unlink(missing_ok=True)
        owner = task = None
        if hard_loss:
          owner = subprocess.Popen([sys.executable, "-m", __name__, "owner"], env=env)
        else:
          task = asyncio.create_task(VLLM.start("base", False, env=env))
        try:
          await until(marker.exists)
          self.assertEqual(json.loads((self.folder / "source").read_text()), [int(marker.read_text()), 0])
          locks = self.folder / "source.lock", self.folder / "helper.lock"
          self.assertTrue(all(map(locked, locks)))
          if owner:
            owner.kill()
            await asyncio.to_thread(owner.wait)
          else:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
              await task
          await until(lambda files=locks: not any(map(locked, files)))
        finally:
          if owner and owner.poll() is None:
            owner.kill()
            owner.wait()
          if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

  def require_namespaces(self):
    if subprocess.run([*snapshot.UNSHARE, "true"], capture_output=True).returncode:
      self.skipTest("requires private mount, PID and network namespaces")
    self.enterContext(patch.object(snapshot, "RUN", str(self.folder / "run")))

  async def test_restored_endpoint_and_detached_descendant_belong_to_the_same_namespace(self):
    env = self.fake_vllm()
    self.require_namespaces()
    image = self.folder / "cache" / "image"
    (image / "keep").mkdir(parents=True)
    (image / "meta.json").write_text(json.dumps({"legacy": None, "sock": "saved.sock"}))
    lock = self.folder / "helper.lock"
    with (
      patch("tinyrl.workers.vllm.models.local", return_value="/model"),
      patch("tinyrl.workers.vllm.launch", side_effect=fixture_launch),
    ):
      engine = await asyncio.wait_for(VLLM.start("base", False, env=env), 15)
    try:
      self.assertEqual(await engine.post("/echo", data=b"restored"), b"restored")
      self.assertEqual(
        (self.folder / "routes").read_text().splitlines(),
        ["/wake_up?tags=weights", "/collective_rpc", "/wake_up?tags=kv_cache", "/reset_prefix_cache", "/echo"],
      )
      self.assertTrue(locked(lock))
    finally:
      await engine.close()
    await until(lambda: not locked(lock))


async def until(predicate):
  async with asyncio.timeout(15):
    while not predicate():
      await asyncio.sleep(0.02)


def locked(path):
  with path.open() as f:
    try:
      fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      return True
    return False


def fixture_command(mode, *args):
  return [*snapshot.UNSHARE, sys.executable, "-m", "test.test_criu_snapshot", mode, *args]


def fixture_launch(cmd, env, **options):
  from tinyrl.workers.process import launch

  if options.get("pid_namespace"):
    cmd = fixture_command("boot", *cmd[cmd.index("boot") + 1 :])
  return launch(cmd, env, **options)


def detached_helper(folder):
  with (folder / "helper.lock").open("w") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    return subprocess.Popen(["sleep", "60"], start_new_session=True, pass_fds=(f.fileno(),))


def fixture(mode, *args):
  from tinyrl.workers import vllm

  folder = Path(os.environ["MARKERS"])
  snapshot.RUN = str(folder / "run")
  snapshot.key = lambda *args: "image"
  snapshot.namespace = fixture_command
  snapshot.site = lambda: ""
  # Only these two host directories are needed inside the real mount namespace.
  original = os.scandir

  def scan(path):
    if path in ("/mnt/tinyrl/tmp", "/mnt/tinyrl/dev/shm"):
      return [e for e in original(path) if e.name in (folder.name, Path.cwd().name)]
    return original(path)

  snapshot.os.scandir = scan

  def capture(pid, *args):
    helper = detached_helper(folder)
    marker = folder / "ready"
    marker.write_text(str(pid))
    marker.replace(folder / "capture")
    helper.wait()

  def restore(*args):
    detached_helper(folder)
    server = subprocess.Popen([str(folder / "vllm"), "--uds", snapshot.RUN + "/saved.sock"])
    (Path(snapshot.RUN) / "root.pid").write_text(str(server.pid))

  snapshot.dump_image, snapshot.restore_criu = capture, restore
  if mode == "capture":
    asyncio.run(snapshot.capture(args[0], args[1:]))
  elif mode == "boot":
    snapshot.bootstrap(args[0], args[1:])
  elif mode == "owner":
    vllm.launch, vllm.models.local = fixture_launch, lambda name: name
    asyncio.run(vllm.VLLM.start("base", False))


FAKE_SERVER = """
import ctypes, fcntl, json, os, sys
from pathlib import Path
from aiohttp import web
root = Path(os.environ["MARKERS"])
lock = (root / "source.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)
sig = ctypes.c_int()
ctypes.CDLL(None).prctl(2, ctypes.byref(sig))
(root / "source").write_text(json.dumps([os.getpid(),sig.value]))
async def reply(req):
  if req.path != "/health":
    with (root / "routes").open("a") as f: print(str(req.rel_url), file=f)
  return web.Response(body=await req.read())
app = web.Application()
app.router.add_route("*", "/{path:.*}", reply)
web.run_app(app, path=sys.argv[-1], print=None)
"""


if __name__ == "__main__":
  fixture(*sys.argv[1:])
