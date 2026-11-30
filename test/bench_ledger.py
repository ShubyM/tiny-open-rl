"""Compare controller request throughput, without ML or networking.

Run on both the baseline and experiment with the same environment:
  python -m test.bench_ledger --waves 40 --size 4096
"""

import argparse
import asyncio
import tempfile
import time

from tinyrl.control.controller import Controller
from tinyrl.types import Charge, Completion, NodeSnapshot, Op, Reply, Role, Run, WorkerView


async def main(waves: int, size: int):
  with tempfile.TemporaryDirectory() as tmp:
    ctrl = Controller(f"{tmp}/ledger.db")
    try:
      ctrl.create_run(Run("samp-bench", "base", 4, role=Role.SAMPLER, account="bench"))
      ctrl.sync(NodeSnapshot("node", "boot", gpus=1))
      body = b"x" * size
      reply = Reply(True, "application/octet-stream", body)
      cursor = 0
      started = time.perf_counter()
      for wave in range(waves):
        ids = [
          ctrl.submit_command("samp-bench", Op.SAMPLE, body, seq_id=wave * 256 + i, schedule=False)
          for i in range(256)
        ]
        plan = ctrl.sync(NodeSnapshot("node", "boot", gpus=1))
        calls = plan.calls
        assert {c.req_id for c in calls} == set(ids)
        workers = tuple(WorkerView(w, goal.spec, goal.gpus) for w, goal in plan.workers.items())
        done = tuple(
          Completion(c.req_id, c.worker, reply=reply, charge=Charge(busy_ms=1, gpu_ms=1), attempt=c.attempt)
          for c in calls
        )
        ctrl.sync(NodeSnapshot("node", "boot", gpus=1, workers=workers, done=done))
        assert all(ctrl.read_reply(r) == reply for r in ids)
        items, cursor = await ctrl.retrieve_futures("samp-bench", prev_cursor=cursor, timeout=0)
        assert len(items) == len(ids)
        await ctrl.retrieve_futures("samp-bench", prev_cursor=cursor, timeout=0, retrieved_request_ids=ids)
      elapsed = time.perf_counter() - started
      print(f"{waves * 256 / elapsed:,.0f} requests/s; {size} bytes/request and reply; {elapsed:.3f}s")
    finally:
      await ctrl.aclose()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--waves", type=int, default=40)
  parser.add_argument("--size", type=int, default=4096)
  args = parser.parse_args()
  asyncio.run(main(args.waves, args.size))
