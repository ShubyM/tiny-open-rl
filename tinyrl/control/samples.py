"""Ephemeral storage and sampling cursor notifications for the shared run/request ledger."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict
from collections.abc import Callable

from tinyrl.helpers import getenv
from tinyrl.types import Reply, RequestState, RunState

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)


class SamplePool:
  """Authoritative sampling storage. The controller uses the same states and transitions as training."""

  def __init__(self) -> None:
    self.runs: dict[str, RunState] = {}
    self.requests: dict[str, dict[str, RequestState]] = {}
    self.replies: OrderedDict[str, tuple[Reply, float, bool]] = OrderedDict()
    self.dedup: dict[tuple[str, int], tuple[str, float]] = {}
    self.queue_bytes = self.reply_bytes = self.seq = self.claim_seq = 0
    self.completions: dict[tuple[str, int], list[tuple[int, str, bool, int | None]]] = {}
    self.completion_events: dict[tuple[str, int], asyncio.Event] = {}
    self.completion_cursor = 0

  def publish(self, item: RequestState, reply: Reply) -> None:
    self.completion_cursor += 1
    key = (item.cmd.run, item.cloned_sampler_id)
    self.completions.setdefault(key, []).append(
      (self.completion_cursor, item.cmd.request_id, reply.ok, len(reply.body) if reply.ok else None)
    )
    if ev := self.completion_events.get(key):
      ev.set()

  def prune(self, keep: Callable[[str], bool]) -> None:
    for key in [k for k in self.completions if not keep(k[0])]:
      self.completions.pop(key, None)
    for key in [k for k in self.completion_events if not keep(k[0])]:
      self.completion_events.pop(key).set()

  async def retrieve_futures(
    self,
    sampling_session_id: str,
    cloned_sampler_id: int = 0,
    prev_cursor: int = 0,
    timeout: float = 30.0,
  ) -> tuple[list[dict], int]:
    key = (sampling_session_id, cloned_sampler_id)
    if key in self.completions:
      if kept := [c for c in self.completions[key] if c[0] > prev_cursor]:
        self.completions[key] = kept
      else:
        del self.completions[key]
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
      ready = [c for c in self.completions.get(key, ()) if c[0] > prev_cursor]
      if ready or (rem := deadline - time.monotonic()) <= 0:
        break
      ev = self.completion_events.setdefault(key, asyncio.Event())
      ev.clear()
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(ev.wait(), rem)
    ready = [c for c in self.completions.get(key, ()) if c[0] > prev_cursor]
    cursor = ready[-1][0] if ready else prev_cursor
    items = [
      {"state": "finished", "request_id": rid, "response_payload_uncompressed_size": sz}
      if ok
      else {"state": "failed", "request_id": rid}
      for _, rid, ok, sz in ready
    ]
    return items, cursor
