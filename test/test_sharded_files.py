import contextlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch.distributed as dist

from test.helpers import tiny
from tinyrl import wire
from tinyrl.storage.store import Store
from tinyrl.types import Run
from tinyrl.workers.model import CheckpointWriteError, Model


def shared_sampler_scores(folder, rank):
  source = Store(f"file://{folder}/bucket", str(folder / "source-cache"))
  cache = Store(source.root, str(folder / "training-cache"))
  version = "b" * 32
  block = wire.pack_stability(np.array([[3, 2]]), np.array([[-0.25, -0.5]]))
  if rank == 0:
    source.put_blob(block * 2, version=version, durable=True)
  dist.barrier()

  transfer_log = folder / "downloaded"
  get = cache.fs.get_file

  def download(*args, **kwargs):
    with transfer_log.open("a") as f:
      f.write(f"{rank}\n")
    return get(*args, **kwargs)

  records = {"second": (version, len(block), len(block)), "inline": block}
  with patch.object(cache.fs, "get_file", download):
    scores = cache.read_stability(records)
  dist.barrier()
  if rank == 0:
    if len(transfer_log.read_text().splitlines()) != 1:
      raise AssertionError("torchrun ranks downloaded the same blob twice")
    with patch("tinyrl.storage.store.CACHE_BYTES", 1):
      cache.trim_cache()
    if cache.cached_folder(version):
      raise AssertionError("test did not evict the mapped file")
  dist.barrier()
  for score in scores.values():
    ids, logprobs = wire.unpack_stability(score)
    np.testing.assert_array_equal(ids, [[3, 2]])
    np.testing.assert_array_equal(logprobs, [[-0.25, -0.5]])


def exercise(folder):
  dist.init_process_group("gloo")
  rank = dist.get_rank()
  try:
    shared_sampler_scores(folder, rank)
    model, store = Model(tiny), Store(str(folder))
    model.create_run("train", "tiny", 0, {})
    version = "a" * 32
    for fail in (True, False):
      # Only rank zero owns publication. Each rank writes using the same path sent to the model process.
      target = store.objects / (version + ".writing")
      publish = store.writing(version) if rank == 0 else contextlib.nullcontext()
      fault = (
        patch.object(Store, "write_safetensors", side_effect=OSError("disk fault"))
        if fail and rank
        else contextlib.nullcontext()
      )
      try:
        with publish, fault:
          dist.barrier()
          model.write_checkpoint("train", target, False)
      except CheckpointWriteError as e:
        if not fail or "disk fault" not in str(e):
          raise
      else:
        if fail:
          raise AssertionError("published an incomplete file")
      dist.barrier()
      if rank == 0 and (target.exists() or (store.objects / version).exists() == fail):
        raise AssertionError("checkpoint publication disagrees with the ranks")
    paths = store.weight_files(version)
    fault = patch("tinyrl.workers.model.read_checkpoint", side_effect=OSError("unreadable shard"))
    with fault if rank else contextlib.nullcontext():
      try:
        model.restore_checkpoint(Run("train", "tiny", 0), paths, optimizer=True, gradients=True)
      except ValueError as exc:
        if "unreadable shard" not in str(exc):
          raise
      else:
        raise AssertionError("one rank accepted a checkpoint its peer could not read")
    model.restore_checkpoint(Run("train", "tiny", 0), paths, optimizer=True, gradients=True)
    tensors, meta = store.get(version)
    if not tensors or meta["base"] != "tiny":
      raise AssertionError("trainer did not save after a peer's disk failure")
  finally:
    dist.destroy_process_group()


class TestShardedFiles(unittest.TestCase):
  def test_follower_write_failure_discards_the_draft_and_the_next_save_succeeds(self):
    with tempfile.TemporaryDirectory() as path:
      command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "-m",
        "test.test_sharded_files",
        path,
      ]
      result = subprocess.run(
        command, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=60
      )
      self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
  exercise(Path(sys.argv[1]))
