"""Sampling driver (coalesced checkpoint loads, protobuf encoding, stability blobs) and vLLM engine."""

from __future__ import annotations

import asyncio
import contextlib
import glob
import importlib
import json
import os
import shlex
import socket
import subprocess
import sys
import traceback
from dataclasses import dataclass

import aiohttp
import msgspec
import numpy as np

from tinyrl import snapshot, store, wire
from tinyrl import types as T
from tinyrl.process import launch, reap, target_pid

CUDAGRAPH_CONFIG = json.dumps({"cudagraph_capture_sizes": [1 << i for i in range(T.MAX_SEQS.bit_length())]})
KERNEL_CONFIG = '{"enable_flashinfer_autotune":false}'
STABILITY_TOPK = T.getenv("STABILITY_TOPK", 20)


@dataclass(frozen=True)
class Seq:
  tokens: list[int]
  logprobs: list[float]
  top: list[dict[int, float]]
  stop: bool


@dataclass(frozen=True)
class Out:
  seqs: list[Seq]
  prompt: list[dict[int, float] | None]


def topk(rows: list[dict[int, float] | None], k: int) -> tuple[np.ndarray, np.ndarray]:
  pad_item = [(0, wire.MASK_LOGPROB)] * k
  padded = [((sorted(r.items(), key=lambda kv: -kv[1])[:k] if r else []) + pad_item)[:k] for r in rows]
  ids = np.array([[t for t, _ in p] for p in padded], np.int32).reshape(len(rows), k)
  return ids, np.array([[lp for _, lp in p] for p in padded], np.float32).reshape(len(rows), k)


def _lookup_lp(prompt_rows, r: int, tid: int) -> float:
  if tid < 0:
    return 0.0
  row = prompt_rows[r + 1] if r + 1 < len(prompt_rows) else None
  return row.get(tid, wire.MASK_LOGPROB) if row else wire.MASK_LOGPROB


def encode_target_prompt(spec: dict, prompt_rows):
  shape, data = [int(d) for d in spec["shape"]], spec["data"]
  crow, col = spec.get("sparse_crow_indices"), spec.get("sparse_col_indices")
  if crow is not None and col is not None:
    vals = [_lookup_lp(prompt_rows, r, int(data[i])) for r in range(shape[0]) for i in range(crow[r], crow[r + 1])]
    return np.array(vals, np.float32), shape, crow, col
  n, k = shape
  vals = [_lookup_lp(prompt_rows, r, int(data[r * k + c])) for r in range(n) for c in range(k)]
  return np.array(vals, np.float32), shape, None, None


def encode_prompt_alt(k: int, prompt_len: int, prompt_rows, seed: int | None):
  n, rng = max(0, prompt_len - 1), np.random.default_rng(seed)
  toks, lps = np.zeros((n, k), np.int32), np.full((n, k), wire.MASK_LOGPROB, np.float32)
  for r in range(n):
    if not (row := prompt_rows[r + 1] if r + 1 < len(prompt_rows) else None):
      continue
    items = sorted(row.items(), key=lambda kv: -kv[1])
    ids, raw_lp = np.array([t for t, _ in items], np.int32), np.array([lp for _, lp in items], np.float64)
    probs = np.exp(raw_lp - raw_lp.max())
    picks = rng.choice(len(ids), size=k, p=probs / probs.sum())
    toks[r], lps[r] = ids[picks], raw_lp[picks].astype(np.float32)
  return toks, lps


def encode(job: dict, out: Out) -> bytes:
  prompt, last_n, k = job["prompt"], job["prompt_logprobs_last_n"], job["topk_sample"]
  start = len(prompt) - last_n if last_n else 1
  rows = [r if i >= start else None for i, r in enumerate(out.prompt)]
  plp = np.array([r[t] if r else np.nan for r, t in zip(rows, prompt)], np.float32) if job["prompt_logprobs"] else None
  seqs = []
  for s in out.seqs:
    tk = topk(s.top, k) if k else None
    seqs.append(wire.SampleOut(s.stop, np.array(s.tokens, np.int32), np.array(s.logprobs, np.float32), tk))
  tplp = encode_target_prompt(job["target_prompt_logprobs"], out.prompt) if job.get("target_prompt_logprobs") else None
  alt_k = int(job.get("prompt_alt_tokens_k") or 0)
  alt = encode_prompt_alt(alt_k, len(prompt), out.prompt, job.get("seed")) if alt_k > 0 else None
  tk_p = topk(rows, job["topk_prompt"]) if job["topk_prompt"] else None
  return wire.sample_output(seqs, plp, tk_p, tplp, alt)


def pack_stability_blob(request_id: str, out: Out, st) -> dict[str, T.StabSlice]:
  k = max((len(row) for seq in out.seqs for row in seq.top if row), default=1)
  chunks = [wire.pack_stability(*topk(seq.top, k)) for seq in out.seqs]
  ref, slices, offset = st.put_blob(b"".join(chunks), durable=True), {}, 0
  for i, chunk in enumerate(chunks):
    slices[f"{request_id}:{i}"] = (ref, offset, len(chunk))
    offset += len(chunk)
  return slices


@dataclass
class SharedLoad:
  task: asyncio.Task
  cost: T.Charge
  waiters: int = 0
  active: int = 0


class Sampler:
  def __init__(self, base: str, lora: bool, env=None, engine=None, store=None):
    self.env = dict(os.environ if env is None else env)
    mod, name = self.env.get("ENGINE", "tinyrl.sampler:VLLM").split(":")
    self.engine_type = engine or getattr(importlib.import_module(mod), name)
    self.base, self.lora, self.store = base, lora, store
    self.running, self.loading, self.loads = None, asyncio.Lock(), {}

  @property
  def proc(self):
    return getattr(self.running, "server", None)

  async def start(self) -> None:
    async with self.loading:
      if self.running is None:
        self.running = await self.engine_type.start(self.base, self.lora, self.env)

  async def load(self, checkpoint: tuple[str, str]) -> None:
    await self.start()
    async with self.loading:
      await self.running.load_checkpoint(checkpoint[1], checkpoint[0])

  async def load_shared(self, checkpoint: tuple[str, str], wave: T.Wave, charge: T.Charge) -> None:
    entry = self.loads.get(checkpoint)
    if entry is None or entry.task.done():
      cost = T.Charge()
      entry = self.loads[checkpoint] = SharedLoad(asyncio.create_task(wave.run(self.load(checkpoint), cost)), cost)
    entry.waiters += 1
    entry.active += 1
    cancelled = False
    try:
      await asyncio.shield(entry.task)
    except asyncio.CancelledError:
      cancelled = True
      entry.waiters -= 1
      if entry.active == 1:
        if self.loads.get(checkpoint) is entry:
          del self.loads[checkpoint]
        entry.task.cancel()
        with contextlib.suppress(BaseException):
          await entry.task
      raise
    finally:
      entry.active -= 1
      if (entry.active == 0 or entry.task.done()) and self.loads.get(checkpoint) is entry:
        del self.loads[checkpoint]
      if not cancelled:
        charge.started_ms = entry.cost.started_ms
        charge.busy_ms += entry.cost.busy_ms
        charge.gpu_ms += entry.cost.gpu_ms / max(1, entry.waiters)

  async def execute(self, cmd: T.Cmd, checkpoint=None, *, wave=None, charge=None) -> T.Reply:
    try:
      if checkpoint is None:
        await self.start()
      elif wave and charge:
        await self.load_shared(checkpoint, wave, charge)
      else:
        await self.load(checkpoint)
      job = json.loads(cmd.body)
      call = self.running.sample(job, checkpoint[1] if checkpoint else None)
      out = await wave.run(call, charge) if wave and charge else await call

      def finish() -> T.Reply:
        want = job.get("record_stability_info") and self.store
        stab = pack_stability_blob(cmd.request_id, out, self.store) if want else None
        return T.Reply(True, wire.PROTO, encode(job, out), stab)

      return await asyncio.to_thread(finish)
    except Exception as exc:
      return T.Reply.error(exc)

  async def resume(self, gpus: tuple[int, ...]) -> None:
    if self.running is None:
      self.env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
      await self.start()
    else:
      await self.running.wake()

  async def park(self) -> None:
    if self.running:
      await self.running.sleep()

  async def close(self) -> None:
    if self.running:
      await self.running.close()
      self.running = None


def split_stop(stop: str | list | None) -> tuple[list[str], list[int]]:
  items = [stop] if isinstance(stop, str) else stop or []
  return [s for s in items if isinstance(s, str)], [s for s in items if isinstance(s, int)]


def by_id(logprobs: dict) -> dict[int, float]:
  return {int(k.removeprefix("token_id:")): v["logprob"] if isinstance(v, dict) else v for k, v in logprobs.items()}


def _http(url: str, connector: aiohttp.BaseConnector) -> aiohttp.ClientSession:
  return aiohttp.ClientSession(url, connector=connector, timeout=aiohttp.ClientTimeout(total=None))


def _uds(sock: str) -> aiohttp.ClientSession:
  return _http("http://vllm", aiohttp.UnixConnector(path=sock, limit=0, keepalive_timeout=2))


def parse(body: bytes) -> Out:
  choices = sorted(msgspec.json.decode(body)["choices"], key=lambda c: c["index"])
  seqs = []
  for c in choices:
    lp = c["logprobs"]
    seqs.append(
      Seq(c["token_ids"], lp["token_logprobs"], [by_id(d) for d in lp["top_logprobs"]], c["finish_reason"] == "stop")
    )
  return Out(seqs, [by_id(d) if d else None for d in choices[0].get("prompt_logprobs") or []])


def _has_flag(args: list[str], *prefixes: str) -> bool:
  return any(a == p or a.startswith(f"{p}=") or (p == "-O" and a.startswith("-O")) for a in args for p in prefixes)


class VLLM:
  def __init__(self, url: str, base: str, lora: bool, server=None, client=None):
    self.http = client or _http(url, aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
    self.base, self.lora, self.server, self.loaded, self.clean = base, lora, server, set(), True

  @classmethod
  async def start(cls, base: str, lora: bool, env: dict[str, str] | None = None) -> VLLM:
    opts, path = dict(os.environ if env is None else env), await asyncio.to_thread(store.local, base)
    flags = ["--enable-sleep-mode", "--language-model-only"]
    if STABILITY_TOPK > 20:
      flags += ["--max-logprobs", str(STABILITY_TOPK)]
    if lora:
      flags += ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(T.MAX_LORAS), "--max-cpu-loras", "64"]
    visible = opts.get("CUDA_VISIBLE_DEVICES", "0")
    if (tp := len(visible.split(","))) > 1:
      flags += ["--tensor-parallel-size", str(tp)]
    env = {"FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1"}
    env["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = os.path.expanduser("~/.cache/flash-attention-cute")
    env |= {k: v for k, v in opts.items() if k != "TINYRL_KV_BYTES"}
    env |= {"VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    extra = shlex.split(opts.get("VLLM_ARGS", ""))
    for names, val in ((("--compilation-config", "-O"), CUDAGRAPH_CONFIG), (("--kernel-config",), KERNEL_CONFIG)):
      if not _has_flag(extra, *names):
        extra += [names[0], val]
    if (kv := opts.get("TINYRL_KV_BYTES")) and not _has_flag(extra, "--kv-cache-memory-bytes"):
      extra += ["--kv-cache-memory-bytes", kv]
    flags += extra

    def serve(*listen: str) -> list[str]:
      return ["vllm", "serve", path, "--served-model-name", base, *listen, *flags]

    async def boot() -> VLLM:
      with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
      proc = launch(serve("--host", "127.0.0.1", "--port", str(port)), env=env)
      return await cls(f"http://127.0.0.1:{port}", base, lora, proc).ready()

    if not (snapshots := opts.get("TINYRL_SNAPSHOTS")) or tp > 1:
      return await boot()
    folder = os.path.join(snapshots, await asyncio.to_thread(snapshot.key, serve(), visible))
    engine = None
    try:
      if not os.path.isdir(folder):
        os.makedirs(snapshot.RUN, exist_ok=True)
        name = f"{snapshot.RUN}/{os.urandom(4).hex()}"
        py_path = os.pathsep.join([snapshot.site(), *filter(None, [env.get("PYTHONPATH")])])
        s_env = env | snapshot.ENV | {"PYTHONPATH": py_path}
        with open(f"{name}.log", "ab") as log:
          io_kw = dict(checkpointable=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
          srv = launch(serve("--uds", f"{name}.sock"), env=s_env, **io_kw)
        engine = await cls("http://vllm", base, lora, srv, _uds(f"{name}.sock")).ready()
        await engine.post("/sleep", params={"level": 2})
        await engine.http.close()
        await asyncio.to_thread(snapshot.save, await asyncio.to_thread(target_pid, srv), folder, name, visible)
        await asyncio.to_thread(srv.wait)
      return await cls.restore(folder, base, lora, env)
    except Exception:
      print(f"vLLM snapshot failed for {folder}, booting normally", file=sys.stderr, flush=True)
      traceback.print_exc()
      if engine:
        await engine.close()
        engine = None
      return await boot()
    finally:
      if engine:
        await engine.close()

  @classmethod
  async def restore(cls, folder: str, base: str, lora: bool, env: dict[str, str]) -> VLLM:
    ns, sock = await snapshot.restore(folder, env.get("CUDA_VISIBLE_DEVICES", "0"), env)
    engine = cls("http://vllm", base, lora, ns, _uds(sock))
    try:
      await engine.ready()
      await engine.post("/wake_up", params={"tags": "weights"})
      await engine.post("/collective_rpc", json={"method": "reload_weights"})
      await engine.post("/wake_up", params={"tags": "kv_cache"})
      await engine.post("/reset_prefix_cache")
      return engine
    except BaseException:
      await engine.close()
      raise

  async def ready(self) -> VLLM:
    try:
      while self.server.poll() is None:
        with contextlib.suppress(aiohttp.ClientError, TimeoutError):
          async with self.http.get("/health", timeout=aiohttp.ClientTimeout(total=1)) as res:
            if res.ok:
              return self
        await asyncio.sleep(0.2)
      raise RuntimeError(f"vllm serve exited with {self.server.returncode}")
    except BaseException:
      await self.close()
      raise

  async def close(self) -> None:
    try:
      if self.server:
        reap(self.server)
        await asyncio.to_thread(self.server.wait)
        self.server = None
    finally:
      await self.http.close()

  async def post(self, path: str, **kwargs) -> bytes:
    for attempt in range(3):
      try:
        with T.span(f"vllm{path}"):
          async with self.http.post(path, **kwargs) as res:
            res.raise_for_status()
            return await res.read()
      except aiohttp.ClientConnectionError:
        if attempt == 2 or (self.server and self.server.poll() is not None):
          raise
    raise AssertionError

  async def load_checkpoint(self, name: str, path: str) -> None:
    if name in self.loaded:
      return
    if not self.lora and self.clean and os.path.isdir(path):
      if (files := sorted(glob.glob(f"{path}/*.safetensors"))) and store.header(files[0]).get("untouched"):
        self.loaded = {name}
        return
    if self.lora:
      await self.post("/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
      self.loaded.add(name)
    else:
      await self.post("/collective_rpc", json={"method": "reload_weights", "kwargs": {"weights_path": path}})
      await self.post("/reset_prefix_cache")
      self.clean, self.loaded = False, {name}

  async def sleep(self) -> None:
    await self.post("/sleep", params={"level": 1})

  async def wake(self) -> None:
    await self.post("/wake_up")

  async def sample(self, job: dict, name: str | None) -> Out:
    strs, ids = split_stop(job["stop"])
    alt_k = int(job.get("prompt_alt_tokens_k") or 0)
    need_top = job.get("target_prompt_logprobs") is not None or alt_k > 0
    scored = job["prompt_logprobs"] or job["topk_prompt"] > 0 or need_top
    req = {k: job[k] for k in ("prompt", "max_tokens", "temperature", "top_k", "top_p", "seed")}
    req |= {"model": name if self.lora and name else self.base, "n": job["num_samples"]}
    req |= {"stop": strs, "stop_token_ids": ids, "return_token_ids": True, "return_tokens_as_token_ids": True}
    req["logprobs"] = max(1, job["topk_sample"], STABILITY_TOPK if job.get("record_stability_info") else 0)
    req["prompt_logprobs"] = max(1, job["topk_prompt"], alt_k, STABILITY_TOPK if need_top else 0) if scored else None
    return await asyncio.to_thread(parse, await self.post("/v1/completions", json=req))
