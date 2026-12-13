"""Resolve hub IDs, local paths and immutable fsspec model directories.

MODEL_MIRROR checks a shared copy before fetching from the hub. Populate it with
`python -m tinyrl.storage.models mirror <id>`.
"""

import os
import sys

import fsspec

from tinyrl.helpers import atomic_dir, cache_key, getenv

MODEL_CACHE = getenv("MODEL_CACHE", "/tmp/tinyrl-models")
MODEL_MIRROR = getenv("MODEL_MIRROR", "")


def exists(url: str) -> bool:
  fs, path = fsspec.core.url_to_fs(url)
  return fs.exists(path)


def local(ref: str) -> str:
  ref = ref.removeprefix("hf://")
  if ref.startswith("file://"):
    return ref.removeprefix("file://")
  if "://" not in ref:
    mirrored = f"{MODEL_MIRROR.rstrip('/')}/{ref}"
    if not MODEL_MIRROR or os.path.isabs(ref) or not exists(f"{mirrored}/config.json"):
      return ref
    ref = mirrored

  def fetch(tmp: str) -> None:
    fs, path = fsspec.core.url_to_fs(ref)
    fs.get(f"{path.rstrip('/')}/", f"{tmp}/", recursive=True)
    if not os.path.exists(f"{tmp}/config.json"):
      raise ValueError(f"no model at {ref}: it has no config.json")

  return atomic_dir(f"{MODEL_CACHE}/{cache_key(ref)}", fetch)


def mirror(model_id: str) -> str:
  """Copy a hub model into MODEL_MIRROR, for nodes without internet. Returns where it went."""
  from huggingface_hub import snapshot_download

  if not MODEL_MIRROR:
    raise ValueError("set MODEL_MIRROR to the folder or bucket to copy models into")
  dest = f"{MODEL_MIRROR.rstrip('/')}/{model_id}"
  fs, path = fsspec.core.url_to_fs(dest)
  fs.put(
    f"{snapshot_download(model_id, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt'])}/",
    f"{path}/",
    recursive=True,
  )
  return dest


if __name__ == "__main__":
  if sys.argv[1:2] != ["mirror"] or len(sys.argv) != 3:
    raise SystemExit("usage: python -m tinyrl.storage.models mirror <hub model id>")
  print(mirror(sys.argv[2]))
