"""The sampling driver loads staged checkpoints into the engine and executes the samples in a grant.

ENGINE names the engine's class, vLLM (tinyrl/workers/vllm.py) unless set. Engines own loaded checkpoint names and make load_checkpoint idempotent.
"""

from __future__ import annotations

import asyncio
import importlib
import os

import msgspec

from tinyrl import wire
from tinyrl.types import Cmd, Reply
from tinyrl.wire import Out as Out
from tinyrl.wire import Seq as Seq
from tinyrl.wire import sample_output as encode
from tinyrl.workers import vllm


class Sampler:
  def __init__(self, base: str, lora: bool, env=None, engine=None, store=None):
    self.store = store
    self.env = dict(os.environ if env is None else env)
    module, name = self.env.get("ENGINE", "tinyrl.workers.vllm:VLLM").split(":")
    self.engine_type = engine or getattr(importlib.import_module(module), name)
    self.base, self.lora, self.running, self.loading = base, lora, None, asyncio.Lock()

  @property
  def proc(self):
    return getattr(self.running, "server", None)

  async def start(self) -> None:
    async with self.loading:
      if self.running is None:
        self.running = await self.engine_type.start(self.base, self.lora, self.env)

  async def load(self, checkpoint: tuple[str, str | None]) -> None:
    await self.start()
    async with self.loading:
      await self.running.load_checkpoint(checkpoint[1], checkpoint[0])

  async def execute(self, cmd: Cmd, name: str | None = None, *, gpu_timer=None, charge=None) -> Reply:
    try:
      raw = msgspec.json.decode(cmd.body)
      job = msgspec.convert(raw, type=wire.SampleJob)
      params = msgspec.structs.asdict(job) | raw
      engine = self.running
      # Custom engines, including vLLM subclasses that override sample(), return decoded samples.
      if isinstance(engine, vllm.VLLM) and type(engine).sample is vllm.VLLM.sample:
        call = engine.request_sample(params, name)
      else:
        call = engine.sample(params, name)
      result = await gpu_timer.run(call, charge) if gpu_timer is not None else await call

      def encode_reply() -> Reply:
        out = vllm.parse(result, params) if isinstance(result, bytes) else result
        chunks = [] if job.record_stability_info else None
        body = encode(job, out, chunks)
        if chunks is None:
          return Reply(True, wire.PROTO, body)
        version = self.store.put_blob(b"".join(chunks), durable=True) if self.store else None
        slices, offset = {}, 0
        for i, raw in enumerate(chunks):
          slices[f"{cmd.request_id}:{i}"] = (version, offset, len(raw)) if version else raw
          offset += len(raw)
        return Reply(True, wire.PROTO, body, slices)

      return await asyncio.to_thread(encode_reply)
    except Exception as e:
      return Reply.error(e)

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
