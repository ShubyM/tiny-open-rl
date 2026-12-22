import asyncio
import tempfile
import time
import unittest
import uuid

from tinyrl.control.controller import Controller
from tinyrl.types import Checkpoint


def tiny(name: str = ""):
  """A two layer Llama with random weights: the same every time, and nothing to download."""
  import torch
  from transformers import LlamaConfig, LlamaForCausalLM

  torch.manual_seed(0)
  config = LlamaConfig(
    vocab_size=96,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
  )
  return LlamaForCausalLM(config)


def new_id() -> str:
  return str(uuid.uuid4())


async def serve_control(controller: Controller, host: str = "127.0.0.1", port: int = 0):
  """Run the FastAPI gateway (including `/internal/{method}`) on a TCP port for tests."""
  import socket

  import uvicorn

  from tinyrl.api import gateway

  sock = socket.socket()
  sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  sock.bind((host, port))
  sock.listen(128)
  actual = sock.getsockname()[1]
  server = uvicorn.Server(uvicorn.Config(gateway.app(controller), host=host, port=actual, log_level="error"))
  task = asyncio.create_task(server.serve(sockets=[sock]))
  while not server.started:
    await asyncio.sleep(0.005)

  class Handle:
    async def cleanup(self):
      server.should_exit = True
      await task
      sock.close()

  return Handle(), f"http://{host}:{actual}"


class ControllerTest(unittest.IsolatedAsyncioTestCase):
  """Starts a controller with its own SQLite database for each test."""

  def seed_checkpoint(self, uri, size, *, ttl=None, owned=False, version=None, meta=None):
    now = time.time()
    exp = now + ttl if ttl else None
    with self.controller.db:
      self.controller.db.put_checkpoint(
        Checkpoint(uri, version or uuid.uuid4().hex, size, now, exp, bool(owned), meta or {})
      )

  async def asyncSetUp(self):
    self.renewal_tasks = []
    self._db_dir = tempfile.TemporaryDirectory()
    self.db_path = f"{self._db_dir.name}/tinyrl.db"
    self.controller = Controller(self.db_path)

  def start_maintenance(self, period: float = 0.02) -> asyncio.Task:
    async def loop():
      while True:
        self.controller.maintain()
        await asyncio.sleep(period)

    task = asyncio.create_task(loop())
    self.renewal_tasks.append(task)
    return task

  def worker(self, run: str) -> str:
    self.controller.reconcile()
    return self.controller.state().procs_of(run)[0]

  async def asyncTearDown(self):
    for task in self.renewal_tasks:
      task.cancel()
    await asyncio.gather(*self.renewal_tasks, return_exceptions=True)
    await self.controller.aclose()
    self._db_dir.cleanup()


class FakeEngine:
  """A CPU sampling engine: tokens count up from the last prompt token, with logprob -1."""

  def __init__(self):
    self.loaded: set[str] = set()
    self.lora = True

  @classmethod
  async def start(cls, base: str, lora: bool, env: dict[str, str] | None = None) -> "FakeEngine":
    engine = cls()
    engine.lora = lora
    return engine

  async def load_checkpoint(self, name: str, path: str) -> None:
    self.loaded = self.loaded | {name} if self.lora else {name}

  async def sleep(self) -> None:
    pass

  async def wake(self) -> None:
    pass

  async def close(self) -> None:
    pass

  async def sample(self, job: dict, name: str | None):
    from tinyrl.workers.sampler import Out, Seq

    tokens = [(job["prompt"][-1] + 1 + i) % 32 for i in range(job["max_tokens"])]
    top = [{t: -1.0, 0: -2.0} for t in tokens]
    seqs = [Seq(tokens, [-1.0] * len(tokens), top, False) for _ in range(job["num_samples"])]
    return Out(seqs, [None] + [{t: -1.0, 0: -2.0} for t in job["prompt"][1:]])


class TinyEngine(FakeEngine):
  """Single-sequence CPU generation for the benchmark's tiny base and rank-8 LoRA snapshots."""

  def __init__(self):
    super().__init__()
    from tinyrl.workers.model import Model

    self.base = tiny().eval()
    self.policy = Model(tiny)
    self.files = {}

  async def load_checkpoint(self, name, path):
    from pathlib import Path

    self.files[name] = sorted(Path(path).glob("*.safetensors"))

  async def sample(self, job, name):
    import torch

    from tinyrl.types import Run
    from tinyrl.workers.sampler import Out, Seq

    model = self.base
    if name:
      # Loads can interleave. Select the requested snapshot here and reuse one adapter for serial CPU decoding.
      run = Run("policy", "tiny", 8, lora={"train_unembed": False})
      self.policy.restore_checkpoint(run, self.files[name], optimizer=False, gradients=False)
      model = self.policy.activate_run(run.id).eval()
    rng = torch.Generator().manual_seed(job["seed"])
    tokens, logprobs = [], []
    with torch.inference_mode():
      for _ in range(job["max_tokens"]):
        ids = torch.tensor([job["prompt"] + tokens])
        lp = model(ids, use_cache=False).logits[0, -1].log_softmax(-1)
        token = torch.multinomial(lp.exp(), 1, generator=rng).item()
        tokens.append(token)
        logprobs.append(lp[token].item())
    return Out([Seq(tokens, logprobs, [], False)], [])
