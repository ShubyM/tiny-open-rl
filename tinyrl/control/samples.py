"""Sampling result cache and per-client cursors for the Tinker batch retrieval API."""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from operator import itemgetter

from tinyrl.helpers import getenv
from tinyrl.types import Reply, Run

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)
STABILITY_TTL, STABILITY_BYTES = getenv("STABILITY_TTL", 24 * 3600), getenv("STABILITY_BYTES", 512 * 2**20)


class RequestGoneError(LookupError):
  """Raised when a sampling request is no longer in memory (maps to HTTP 410)."""


class QueueFullError(RuntimeError):
  """Raised when in-memory sampling queues hit SAMPLE_QUEUE_BYTES (maps to HTTP 429)."""


def flight_status(total: int, active: list[tuple[str, str, float]], now: float) -> dict:
  fly = [{"request_id": k, "trainer": w, "deliveries": 1, "seconds": max(0.0, now - t)} for k, w, t in active]
  return {"live": True, "queued": total - len(fly), "in_flight": fly}


@dataclass
class SamplingSession:
  model: Run
  created: float
  clients: int = 0
  deleted_at: float = 0.0
  fair_ms: float | None = None
  streams: dict = field(default_factory=lambda: defaultdict(dict))
  counters: dict = field(
    default_factory=lambda: dict.fromkeys(("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms"), 0)
  )
  sample = True
  owner = snapshot = None

  @property
  def status(self):
    return "deleted" if self.deleted_at else "fresh"

  @property
  def depth(self):
    return sum(map(len, self.streams.values()))


class SampleReplies:
  def __init__(self):
    self.replies, self.seen, self.read = {}, {}, OrderedDict()
    self.cursor = self.reply_bytes = 0
    self.receipts = defaultdict(list)

  def read_reply(self, req_id: str, read_ttl: float, *, pending: bool) -> Reply | None:
    if hit := self.replies.get(req_id):
      if hit[1] > (now := time.time()):
        self.replies[req_id] = (hit[0], min(hit[1], now + read_ttl))
        self.read[req_id] = None
        self.read.move_to_end(req_id)
        return hit[0]
      self.discard((req_id,))
    if not pending:
      raise RequestGoneError(f"sampling request not found: {req_id}")
    return None

  def publish(self, entry, reply, ttl):
    req_id = entry.id
    if reply.stability:
      reply = replace(reply, stability=None)
    self.reply_bytes += len(reply.body)
    self.replies[req_id] = (reply, time.time() + ttl)
    while self.reply_bytes > SAMPLE_REPLY_BYTES and len(self.replies) > 1:
      oldest = next(iter(self.read), None) or next(iter(self.replies))
      self.discard((oldest,))
    self.cursor += 1
    self.receipts[entry.run, entry.clone].append((self.cursor, req_id, len(reply.body) if reply.ok else None))

  def discard(self, ids):
    for req in ids:
      self.read.pop(req, None)
      if hit := self.replies.pop(req, None):
        self.reply_bytes -= len(hit[0].body)

  def completions(self, key, after):
    if ready := self.receipts.get(key):
      del ready[: bisect_right(ready, after, key=itemgetter(0))]
      if ready:
        items = [
          {"state": "failed", "request_id": req}
          if size is None
          else {"state": "finished", "request_id": req, "response_payload_uncompressed_size": size}
          for _, req, size in ready
        ]
        return items, ready[-1][0]
      del self.receipts[key]

  def drop(self, run):
    self.seen = {k: v for k, v in self.seen.items() if k.rpartition(":")[0] != run}
    for key in [k for k in self.receipts if k[0] == run]:
      del self.receipts[key]

  def gc(self, now: float, runs) -> None:
    for key in tuple(self.receipts):
      if (row := runs.get(key[0])) is None or row.deleted_at:
        del self.receipts[key]
    self.discard([k for k, (_, exp) in self.replies.items() if exp <= now])
    self.seen = {k: v for k, v in self.seen.items() if v[1] > now}
