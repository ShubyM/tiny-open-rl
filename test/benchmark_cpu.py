"""Isolated loopback gateways and one CPU process per slot for k8s.benchmark."""

import asyncio
import os
import socket
import sys
import tempfile
from contextlib import AsyncExitStack, aclosing, asynccontextmanager


async def serve(url, root, slot):
  import torch

  from test.execution import TestNode
  from test.helpers import TinyEngine
  from tinyrl.node import ControlClient
  from tinyrl.storage.store import Store

  torch.set_num_threads(1)

  store = Store(root, cache=f"{root}/cache-{slot}")
  async with aclosing(ControlClient(url)) as control:
    await TestNode(control, store, gpus=1, node=f"cpu-{slot}", engine=TinyEngine).serve()


async def stop(process):
  if process.returncode is None:
    process.terminate()
  try:
    await asyncio.wait_for(process.wait(), timeout=5)
  except TimeoutError:
    process.kill()
    await process.wait()


@asynccontextmanager
async def pool(layout, *, split=False):
  import aiohttp

  with tempfile.TemporaryDirectory() as root:
    async with AsyncExitStack() as stack:
      urls, processes = [], []

      async def spawn(*args, **kwargs):
        process = await asyncio.create_subprocess_exec(
          sys.executable,
          "-m",
          "test.benchmark_cpu",
          *args,
          **kwargs,
          stdout=sys.stderr,  # Reserve stdout for the JSON report.
          env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
        )
        processes.append(process)
        stack.push_async_callback(stop, process)

      # TinyRL and the client SDK each register their own version of tinker_public.proto.
      for i, slots in enumerate(layout):
        with socket.socket() as sock:
          sock.bind(("127.0.0.1", 0))
          urls.append(f"http://127.0.0.1:{sock.getsockname()[1]}")
          role = "inference" if split and i == 1 else "batch"
          await spawn("gateway", f"{root}/gateway-{i}.db", str(sock.fileno()), role, pass_fds=(sock.fileno(),))
        for slot in range(slots):
          await spawn(urls[i], f"{root}/pool-{i}", f"{i}-{slot}")

      async with asyncio.timeout(120), aiohttp.ClientSession() as client:
        while True:
          if any(p.returncode is not None for p in processes):
            raise RuntimeError("CPU worker or gateway exited during startup")
          try:
            ready = 0
            for url in urls:
              async with client.get(url + "/api/v1/scheduling", raise_for_status=True) as response:
                ready += len((await response.json())["nodes"])
            if ready == sum(layout):
              break
          except aiohttp.ClientConnectionError:
            pass
          await asyncio.sleep(0.1)
      yield urls


if __name__ == "__main__":
  if sys.argv[1] == "gateway":
    import uvicorn

    from tinyrl.api.gateway import app
    from tinyrl.control.controller import Controller

    gateway = app(Controller(sys.argv[2]), control=True, inference_only=sys.argv[4] == "inference")
    uvicorn.run(gateway, fd=int(sys.argv[3]), log_level="error")
  else:
    asyncio.run(serve(*sys.argv[1:]))
