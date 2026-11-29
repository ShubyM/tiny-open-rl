import functools
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Any

try:
  import nvtx
except ImportError:  # macOS, which has no nvtx wheels
  nvtx = None


@functools.cache
def getenv(key: str, default: Any = 0):
  """Read an environment variable, converted to the type of its default."""
  return type(default)(os.getenv(key, default))


def atomic_dir(folder: str, fill) -> str:
  """Populate `folder` atomically via a sibling tempdir if it does not already exist."""
  if not os.path.isdir(folder):
    os.makedirs(parent := os.path.dirname(folder), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent)
    try:
      fill(tmp)
      try:
        os.rename(tmp, folder)
      except OSError:
        if not os.path.isdir(folder):
          raise
    finally:
      shutil.rmtree(tmp, ignore_errors=True)
  return folder


@contextmanager
def span(name: str):
  """NVTX range for Nsight Systems (~1 us overhead when unattached)."""
  if nvtx is None:
    yield
    return
  token = nvtx.start_range(name, domain="tinyrl")
  try:
    yield
  finally:
    nvtx.end_range(token)


DEBUG = getenv("DEBUG")
LEASE_MS, SWEEP_S = getenv("LEASE_MS", 10000), getenv("SWEEP_S", 60.0)
