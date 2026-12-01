"""vLLM as a sampling engine: `vllm serve` on an owned local socket, driven through its OpenAI completions API and its dev-mode endpoints for adapters, weight reloads and sleep. Any server with the same endpoints can stand in."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import glob
import json
import os
import shlex
import subprocess
import sys
import tempfile
import traceback

import aiohttp
import msgspec

from tinyrl.helpers import getenv, span
from tinyrl.storage import models
from tinyrl.storage.store import header
from tinyrl.types import MAX_LORAS, MAX_SEQS
from tinyrl.wire import Out, Seq
from tinyrl.workers import snapshot
from tinyrl.workers.process import launch, reap, target_pid

CUDAGRAPH_CONFIG = json.dumps({"cudagraph_capture_sizes": [1 << i for i in range(MAX_SEQS.bit_length())]})
KERNEL_CONFIG = '{"enable_flashinfer_autotune":false}'
STABILITY_TOPK = getenv("STABILITY_TOPK", 20)


def split_stop(stop: str | list | None) -> tuple[list[str], list[int]]:
  stop = [stop] if isinstance(stop, str) else stop or []
  return [s for s in stop if isinstance(s, str)], [s for s in stop if isinstance(s, int)]


def by_id(logprobs: dict) -> dict[int, float]:
  return {int(k.removeprefix("token_id:")): v["logprob"] if isinstance(v, dict) else v for k, v in logprobs.items()}


def parse(body: bytes, keep_top: bool = True) -> Out:
  choices = sorted(msgspec.json.decode(body)["choices"], key=lambda c: c["index"])
  seqs = [
    Seq(
      c["token_ids"],
      c["logprobs"]["token_logprobs"],
      [by_id(d) for d in c["logprobs"]["top_logprobs"]] if keep_top else [],
      c["finish_reason"] == "stop",
    )
    for c in choices
  ]
  return Out(seqs, [by_id(d) if d else None for d in choices[0].get("prompt_logprobs") or []])


class VLLM:
  def __init__(
    self,
    url: str,
    base: str,
    lora: bool,
    server: subprocess.Popen | None = None,
    client: aiohttp.ClientSession | None = None,
  ):
    # vLLM closes an idle connection after 5 s, so reuse one for less than that
    self.socket = url.removeprefix("unix://") if url.startswith("unix://") else None
    if client is None:
      pool = {"limit": 0, "keepalive_timeout": 2}
      connector = aiohttp.UnixConnector(path=self.socket, **pool) if self.socket else aiohttp.TCPConnector(**pool)
      client = aiohttp.ClientSession(
        "http://vllm" if self.socket else url, connector=connector, timeout=aiohttp.ClientTimeout(total=None)
      )
    self.http, self.base, self.lora, self.server = client, base, lora, server
    self.loaded: set[str | None] = set() if lora else {None}  # None names the unchanged base weights

  @classmethod
  async def start(cls, base: str, lora: bool, env: dict[str, str] | None = None) -> VLLM:
    options = dict(os.environ if env is None else env)
    path = await asyncio.to_thread(models.local, base)  # served under the reference's name, which requests use
    flags = ["--enable-sleep-mode", "--language-model-only"]
    if STABILITY_TOPK > 20:
      flags += ["--max-logprobs", str(STABILITY_TOPK)]
    flags += (
      ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(MAX_LORAS), "--max-cpu-loras", "64"] if lora else []
    )
    visible = options.get("CUDA_VISIBLE_DEVICES", "0")
    if (tp := len(visible.split(","))) > 1:
      flags += ["--tensor-parallel-size", str(tp)]
    env = {
      "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",  # its FlashAttention 4 kernels compile at each start unless cached
      "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": os.path.expanduser("~/.cache/flash-attention-cute"),
      **{k: v for k, v in options.items() if k != "TINYRL_KV_BYTES"},
      "VLLM_SERVER_DEV_MODE": "1",
      "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
    }
    extra = shlex.split(options.get("VLLM_ARGS", ""))
    defaults = {
      "--compilation-config": CUDAGRAPH_CONFIG,
      "--kernel-config": KERNEL_CONFIG,
      "--kv-cache-memory-bytes": options.get("TINYRL_KV_BYTES"),
    }
    supplied = {arg.split("=", 1)[0] for arg in extra}
    if any(arg.startswith("-O") for arg in extra):
      supplied.add("--compilation-config")
    for flag, value in defaults.items():
      if value and flag not in supplied:
        extra.extend((flag, value))
    flags += extra

    def serve(*listen: str) -> list[str]:
      return ["vllm", "serve", path, "--served-model-name", base, *listen, *flags]

    # Multi-GPU NCCL communicators currently require a cold boot.
    if (snapshots := options.get("TINYRL_SNAPSHOTS")) and tp == 1:
      try:
        folder = os.path.join(snapshots, await asyncio.to_thread(snapshot.key, serve(), visible))
        assigned = env | {"CUDA_VISIBLE_DEVICES": visible}
        if not os.path.isdir(folder):
          await cls.save_image(folder, serve, base, lora, assigned)
        return await cls.restore(folder, base, lora, assigned)
      except Exception:
        print(f"snapshot cache {snapshots} unavailable; cold booting vLLM", file=sys.stderr, flush=True)
        traceback.print_exc()
    sock = os.path.join(tempfile.gettempdir(), f"tinyrl-vllm-{os.urandom(10).hex()}.sock")
    return await cls.launch_at(sock, serve, base, lora, env)

  @classmethod
  async def launch_at(cls, sock, serve, base, lora, env, **options):
    server = launch(serve("--uds", sock), env=env, **options)
    return await cls(f"unix://{sock}", base, lora, server).ready()

  @classmethod
  async def save_image(cls, folder, serve, base, lora, env) -> None:
    os.makedirs(snapshot.RUN, exist_ok=True)
    name = f"{snapshot.RUN}/{os.urandom(4).hex()}"
    saving = (
      env | snapshot.ENV | {"PYTHONPATH": os.pathsep.join([snapshot.site(), *filter(None, [env.get("PYTHONPATH")])])}
    )
    # CRIU saves the target's parent-death signal, so omit it: restore -d exits before the restored server.
    # The supervisor stays outside the snapshot and still owns the source group until it exits.
    with open(f"{name}.log", "ab") as log:
      engine = await cls.launch_at(
        f"{name}.sock",
        serve,
        base,
        lora,
        saving,
        checkpointable=True,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
      )
    try:
      await engine.post("/sleep", params={"level": 2})
      await engine.http.close()  # a connection into the server would reach outside the snapshot
      await asyncio.to_thread(snapshot.save, await asyncio.to_thread(target_pid, engine.server), folder, name, saving)
      await asyncio.to_thread(engine.server.wait)
    finally:
      await engine.close()

  @classmethod
  async def restore(cls, folder: str, base: str, lora: bool, env: dict[str, str]) -> VLLM:
    """Restore a snapshot of vLLM asleep at level 2, then wake it with its weights read again from the model files."""
    namespaces, sock = await snapshot.restore(folder, env)
    return await cls(f"unix://{sock}", base, lora, namespaces).ready(restore_weights=True)

  async def ready(self, restore_weights: bool = False) -> VLLM:
    try:
      while self.server.poll() is None:
        with contextlib.suppress(aiohttp.ClientError, TimeoutError):
          async with self.http.get("/health", timeout=aiohttp.ClientTimeout(total=1)) as res:
            if res.ok:
              break
        await asyncio.sleep(0.2)
      else:
        raise RuntimeError(f"vllm serve exited with {self.server.returncode}")
      if restore_weights:
        await self.post("/wake_up", params={"tags": "weights"})
        await self.post("/collective_rpc", json={"method": "reload_weights"})
        await self.post("/wake_up", params={"tags": "kv_cache"})
        await self.post("/reset_prefix_cache")
      return self
    except BaseException:
      await self.close()
      raise

  async def close(self) -> None:
    try:
      if self.server:
        reap(self.server)
        await asyncio.to_thread(self.server.wait)
        if self.socket:
          with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket)
        self.server = None
    finally:
      await self.http.close()

  async def post(self, path: str, **kwargs) -> bytes:
    for attempt in range(3):
      try:
        with span(f"vllm{path}"):
          async with self.http.post(path, **kwargs) as res:
            res.raise_for_status()
            return await res.read()
      except aiohttp.ClientConnectionError:
        if attempt == 2 or (self.server and self.server.poll() is not None):
          raise
    raise AssertionError

  async def load_checkpoint(self, name: str | None, path: str) -> None:
    if name in self.loaded or (self.lora and name is None):
      return
    if name is None:
      path = await asyncio.to_thread(models.local, self.base)
    if None in self.loaded and os.path.isdir(path):
      if (files := sorted(glob.glob(f"{path}/*.safetensors"))) and header(files[0]).get("untouched"):
        self.loaded = {None, name}
        return
    if self.lora:
      await self.post("/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
      self.loaded.add(name)
    else:
      await self.post("/collective_rpc", json={"method": "reload_weights", "kwargs": {"weights_path": path}})
      await self.post("/reset_prefix_cache")
      self.loaded = {name}

  async def sleep(self) -> None:
    await self.post("/sleep", params={"level": 1})

  async def wake(self) -> None:
    await self.post("/wake_up")

  async def sample_deferred(self, job: dict, name: str | None):
    strs, ids = split_stop(job["stop"])
    alt_k = int(job.get("prompt_alt_tokens_k") or 0)
    expanded = job.get("target_prompt_logprobs") is not None or alt_k > 0
    scored = job["prompt_logprobs"] or job["topk_prompt"] > 0 or expanded
    prompt_k = max(1, job["topk_prompt"], alt_k, STABILITY_TOPK if expanded else 0)
    req = {k: job[k] for k in ("prompt", "max_tokens", "temperature", "top_k", "top_p", "seed")} | {
      "model": name if self.lora and name else self.base,
      "n": job["num_samples"],
      "stop": strs,
      "stop_token_ids": ids,
      "logprobs": max(1, job["topk_sample"], STABILITY_TOPK if job.get("record_stability_info") else 0),
      "prompt_logprobs": prompt_k if scored else None,
      "return_token_ids": True,
      "return_tokens_as_token_ids": True,  # so logprobs are keyed "token_id:<id>", not by text two tokens can share
    }
    # off the event loop, which every worker on the node shares: a wave's replies are seconds of parsing
    body = await self.post("/v1/completions", json=req)
    return functools.partial(parse, body, bool(job["topk_sample"] or job.get("record_stability_info")))

  async def sample(self, job: dict, name: str | None) -> Out:
    return await asyncio.to_thread(await self.sample_deferred(job, name))

  sample.deferred = sample_deferred  # Subclass overrides of sample keep their own execution semantics.
