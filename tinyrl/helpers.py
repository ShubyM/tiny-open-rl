import functools
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock

try:
  import nvtx
except ImportError:  # macOS, which has no nvtx wheels
  nvtx = None


@functools.cache
def getenv(key: str, default: Any = 0):
  """Read an environment variable, converted to the type of its default."""
  return type(default)(os.getenv(key, default))


def directory_lock(folder: Path):
  # Immutable objects use hex identifiers. Sharing locks by prefix bounds the number of lock files.
  folder.parent.mkdir(parents=True, exist_ok=True)
  return FileLock(folder.parent / f".publish-{folder.name[:2]}.lock")


@contextmanager
def publish_directory(dest: Path, scratch: Path, mode=0o777):
  """The completed rename is the publication point for downloaded, captured and newly written objects."""
  scratch.mkdir(mode=mode, parents=True)
  try:
    yield scratch
    scratch.rename(dest)
  finally:
    shutil.rmtree(scratch, ignore_errors=True)


def atomic_dir(folder: str, fill, *, mode=0o700) -> str:
  """Let one producer fill an immutable cache entry, including after a previous producer died."""
  dest = Path(folder)
  if not dest.is_dir():
    with directory_lock(dest):
      if not dest.is_dir():
        scratch = dest.with_name(f"{dest.name}.building")
        shutil.rmtree(scratch, ignore_errors=True)
        try:
          with publish_directory(dest, scratch, mode):
            fill(str(scratch))
        except OSError:
          if not dest.is_dir():  # A publisher using the older cache protocol can win the rename.
            raise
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
