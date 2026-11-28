"""In-RAM sampling broker: byte-bounded queues, LRU replies, dedup, and cursor-based completion polling."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import replace

from tinyrl.helpers import getenv
from tinyrl.types import QueueFullError, Reply, RequestGoneError

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)


class SampleBroker:
  def __init__(self) -> None:
    self.q_bytes = 0
    self.r_bytes = 0
    self.replies: OrderedDict[str, tuple[Reply, float, bool]] = OrderedDict()
    self.seen: dict[tuple[str, int], tuple[str, float]] = {}
    self.completions: dict[tuple[str, int], list[tuple[int, str, bool, int | None]]] = {}
    self.completion_events: dict[tuple[str, int], asyncio.Event] = {}
    self.completion_cursor = 0

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    hit = self.seen.get((run_id, seq_id))
    return hit[0] if hit and hit[1] > now else None

  def reserve(self, size: int) -> None:
    if self.q_bytes + size > SAMPLE_QUEUE_BYTES:
      raise QueueFullError("sampling queue memory limit reached")
    self.q_bytes += size

  def release(self, size: int) -> None:
    self.q_bytes -= size

  def record_seen(self, run_id: str, seq_id: int, req_id: str, expires: float) -> None:
    self.seen[run_id, seq_id] = (req_id, expires)

  def drop_run(self, run_id: str) -> None:
    self.seen = {k: v for k, v in self.seen.items() if k[0] != run_id}
    for key in [k for k in self.completions if k[0] == run_id]:
      self.completions.pop(key, None)
    for key in [k for k in self.completion_events if k[0] == run_id]:
      self.completion_events.pop(key).set()

  def read_reply(self, req_id: str, now: float, read_ttl: float, *, in_queue: bool) -> Reply | None:
    if (hit := self.replies.get(req_id)) and hit[1] > now:
      self.replies.move_to_end(req_id)
      self.replies[req_id] = (hit[0], min(hit[1], now + read_ttl), True)
      return hit[0]
    if not in_queue:
      raise RequestGoneError(f"sampling request gone: {req_id}")
    return None

  def complete(
    self, run_id: str, cloned_sampler_id: int, req_id: str, body_len: int, reply: Reply, expires: float
  ) -> Reply:
    self.q_bytes -= body_len
    clean = replace(reply, stability=None)
    self.replies[req_id] = (clean, expires, False)
    self.r_bytes += len(clean.body)
    while self.r_bytes > SAMPLE_REPLY_BYTES and len(self.replies) > 1:
      victim = next((k for k, (r, _, rd) in self.replies.items() if rd and r.body), None) or next(
        (k for k, (r, _, _) in self.replies.items() if k != req_id and r.body), None
      )
      if victim is None:
        break
      self.r_bytes -= len(self.replies.pop(victim)[0].body)
    self.completion_cursor += 1
    ckey = (run_id, cloned_sampler_id)
    self.completions.setdefault(ckey, []).append(
      (self.completion_cursor, req_id, clean.ok, len(clean.body) if clean.ok else None)
    )
    if ev := self.completion_events.get(ckey):
      ev.set()
    return clean

  async def retrieve_futures(
    self,
    sampling_session_id: str,
    cloned_sampler_id: int = 0,
    prev_cursor: int = 0,
    timeout: float = 30.0,
    retrieved_request_ids: Iterable[str] = (),
  ) -> tuple[list[dict], int]:
    key = (sampling_session_id, cloned_sampler_id)
    for rid in retrieved_request_ids:
      if popped := self.replies.pop(rid, None):
        self.r_bytes -= len(popped[0].body)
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

  def gc(self, now: float, live_runs: set[str]) -> None:
    for req_id, (_, exp, _) in list(self.replies.items()):
      if exp <= now:
        self.r_bytes -= len(self.replies.pop(req_id)[0].body)
    self.seen = {k: v for k, v in self.seen.items() if v[1] > now}
    for key in [k for k in self.completions if k[0] not in live_runs]:
      self.completions.pop(key, None)
    for key in [k for k in self.completion_events if k[0] not in live_runs]:
      self.completion_events.pop(key).set()
