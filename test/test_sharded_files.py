import contextlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch.distributed as dist

from test.helpers import tiny
from tinyrl.storage.store import Store
from tinyrl.workers.model import CheckpointWriteError, Model


def exercise(folder):
  dist.init_process_group("gloo")
  rank = dist.get_rank()
  try:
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
