"""Sampling result cache and per-client cursors for the Tinker batch retrieval API."""

import time
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from operator import itemgetter

from tinyrl.control.db import COUNTERS
from tinyrl.helpers import getenv
from tinyrl.types import Reply, Run

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)
STABILITY_TTL, STABILITY_BYTES = getenv("STABILITY_TTL", 24 * 3600), getenv("STABILITY_BYTES", 512 * 2**20)


class RequestGoneError(LookupError):
  """Raised when a sampling request is no longer in memory (maps to HTTP 410)."""


class QueueFullError(RuntimeError):
  """Raised when in-memory sampling queues hit SAMPLE_QUEUE_BYTES (maps to HTTP 429)."""


def flight_status(total: int, active: Iterable[tuple[str, str, float]], now: float) -> dict:
  fly = [{"request_id": k, "trainer": w, "deliveries": 1, "seconds": max(0.0, now - t)} for k, w, t in active]
  return {"live": True, "queued": total - len(fly), "in_flight": fly}


@dataclass
class SamplingSession:
  model: Run
  created: float
  clients: int = 0
  deleted_at: float = 0.0
  fair_ms: float | None = None
  calls: dict = field(default_factory=dict)
  seen: dict = field(default_factory=dict)
  receipts: dict = field(default_factory=lambda: defaultdict(list))
  streams: dict = field(default_factory=lambda: defaultdict(dict))
  counters: Counter = field(default_factory=lambda: Counter(dict.fromkeys(COUNTERS, 0)))
  sample = True
  owner = snapshot = None

  @property
  def status(self):
    return "deleted" if self.deleted_at else "fresh"

  @property
  def depth(self):
    return len(self.calls)

  def queued(self, version, planned=()):
    return (c for k, c in self.streams[version].items() if not c.owner and k not in planned)

  def heads(self, planned=()):
    for version in self.streams:
      if head := next(self.queued(version, planned), None):
        yield head

  def completions(self, clone, after):
    if ready := self.receipts.get(clone):
      del ready[: bisect_right(ready, after, key=itemgetter(0))]
      if ready:
        items = [
          {"state": "failed", "request_id": req}
          if size is None
          else {"state": "finished", "request_id": req, "response_payload_uncompressed_size": size}
          for _, req, size in ready
        ]
        return items, ready[-1][0]
      del self.receipts[clone]


class SampleReplies:
  """The two FIFO queues share one byte limit; previously read payloads leave first."""

  def __init__(self):
    self.unread, self.read = {}, {}
    self.cursor = self.reply_bytes = 0

  def read_reply(self, req_id: str, read_ttl: float, *, pending: bool) -> Reply | None:
    if hit := self.read.pop(req_id, None) or self.unread.pop(req_id, None):
      if hit[1] > (now := time.time()):
        self.read[req_id] = (hit[0], min(hit[1], now + read_ttl))
        return hit[0]
      self.reply_bytes -= len(hit[0].body)
    if not pending:
      raise RequestGoneError(f"sampling request not found: {req_id}")

  def publish(self, session, entry, reply, ttl):
    if reply.stability:
      reply = replace(reply, stability=None)
    size = len(reply.body)
    self.reply_bytes += size
    self.unread[entry.id] = (reply, time.time() + ttl)
    while self.reply_bytes > SAMPLE_REPLY_BYTES and len(self.read) + len(self.unread) > 1:
      self.discard((next(iter(self.read or self.unread)),))
    self.cursor += 1
    session.receipts[entry.clone].append((self.cursor, entry.id, size if reply.ok else None))

  def discard(self, ids):
    for req in ids:
      if hit := self.read.pop(req, None) or self.unread.pop(req, None):
        self.reply_bytes -= len(hit[0].body)

  def gc(self, now):
    for queue in (self.read, self.unread):
      self.discard([req for req, (_, expires) in queue.items() if expires <= now])
