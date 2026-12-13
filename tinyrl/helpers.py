import functools
import hashlib
import logging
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


def cache_key(reference: str) -> str:
  return hashlib.sha256(reference.encode()).hexdigest()[:16]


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


@contextmanager
def cached_directory(dest: Path, fill, *, mode=0o700):
  """Keep an immutable cache directory present while the caller opens its files."""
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
    yield dest


def atomic_dir(folder: str, fill, *, mode=0o700) -> str:
  dest = Path(folder)
  if not dest.is_dir():
    with cached_directory(dest, fill, mode=mode):
      pass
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


logger = logging.getLogger("tinyrl")
DEBUG = getenv("DEBUG")
LEASE_MS, SWEEP_S = getenv("LEASE_MS", 10000), getenv("SWEEP_S", 60.0)
