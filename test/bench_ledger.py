"""Compare controller request throughput, without ML or networking.

Run on both the baseline and experiment with the same environment:
  python -m test.bench_ledger --waves 40 --size 4096
"""

import argparse
import asyncio
import json
import resource
import tempfile
import time

from tinyrl.control.controller import Controller
from tinyrl.types import Charge, Completion, NodeSnapshot, Op, Reply, Role, Run, WorkerView


async def main(waves: int, size: int, batch: int, endpoints: int, schedule_each: bool):
  with tempfile.TemporaryDirectory() as tmp:
    ctrl = Controller(f"{tmp}/ledger.db")
    try:
      runs = [f"samp-bench-{i}" for i in range(endpoints)]
      for rid in runs:
        ctrl.create_run(Run(rid, "base", 4, role=Role.SAMPLER, account="bench"))
      ctrl.sync(NodeSnapshot("node", "boot", gpus=1))
      body = b"x" * size
      reply = Reply(True, "application/octet-stream", body)
      cursors, workers = dict.fromkeys(runs, 0), ()
      timings = dict.fromkeys(("submit", "admit", "complete", "retrieve"), 0.0)
      started = time.perf_counter()
      for wave in range(waves):
        phase = time.perf_counter()
        ids = [
          ctrl.submit_command(
            runs[i % endpoints], Op.SAMPLE, memoryview(body).tobytes(), seq_id=wave * batch + i, schedule=schedule_each
          )
          for i in range(batch)
        ]
        timings["submit"] += time.perf_counter() - phase
        phase = time.perf_counter()
        plan = ctrl.sync(NodeSnapshot("node", "boot", gpus=1, workers=workers))
        calls = plan.calls
        assert {c.req_id for c in calls} == set(ids)
        workers = tuple(WorkerView(w, goal.spec, goal.gpus) for w, goal in plan.workers.items())
        timings["admit"] += time.perf_counter() - phase
        done = tuple(
          Completion(
            c.req_id,
            c.worker,
            reply=Reply(True, reply.content_type, memoryview(body).tobytes()),
            charge=Charge(busy_ms=1, gpu_ms=1),
            attempt=c.attempt,
          )
          for c in calls
        )
        phase = time.perf_counter()
        ctrl.sync(NodeSnapshot("node", "boot", gpus=1, workers=workers, done=done))
        timings["complete"] += time.perf_counter() - phase
        phase = time.perf_counter()
        assert all(ctrl.read_reply(r) == reply for r in ids)
        for rid in runs:
          expected = {req for req in ids if req.partition("/")[0] == rid}
          items, cursors[rid] = await ctrl.retrieve_futures(rid, prev_cursor=cursors[rid], timeout=0)
          assert {item["request_id"] for item in items} == expected
          await ctrl.retrieve_futures(rid, prev_cursor=cursors[rid], timeout=0, retrieved_request_ids=expected)
        timings["retrieve"] += time.perf_counter() - phase
      elapsed = time.perf_counter() - started
      print(
        json.dumps(
          {
            "requests_per_second": waves * batch / elapsed,
            "elapsed_seconds": elapsed,
            "payload_bytes": size,
            "waves": waves,
            "batch": batch,
            "endpoints": endpoints,
            "schedule_each": schedule_each,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "phase_seconds": timings,
          }
        )
      )
    finally:
      await ctrl.aclose()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--waves", type=int, default=40)
  parser.add_argument("--size", type=int, default=4096)
  parser.add_argument("--batch", type=int, default=256)
  parser.add_argument("--endpoints", type=int, default=1)
  parser.add_argument("--schedule-each", action="store_true")
  args = parser.parse_args()
  if not 1 <= args.endpoints <= args.batch <= 256:
    parser.error("require 1 <= endpoints <= batch <= 256")
  asyncio.run(main(args.waves, args.size, args.batch, args.endpoints, args.schedule_each))
