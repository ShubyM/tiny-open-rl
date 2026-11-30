"""In-RAM stateless sampling pool: endpoints, byte-bounded queues, LRU replies, dedup, and cursor polling."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace

from tinyrl.helpers import getenv
from tinyrl.types import (
  COUNTERS,
  Cmd,
  Op,
  Owner,
  QueueFullError,
  Reply,
  RequestGoneError,
  Run,
  RunStatus,
  SampleCall,
  WorkerSpec,
)

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)


@dataclass
class SampleItem:
  cmd: Cmd
  version: str | None = None
  owner: Owner | None = None
  gpus: tuple[int, ...] = ()
  since: float = 0.0
  attempt: int = 0
  cloned_sampler_id: int = 0
  claim_seq: int = 0


@dataclass
class SampleEndpoint:
  run: Run
  created: float
  clients: int = 0
  fair_ms: float | None = None
  deleted_at: float = 0.0
  counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))
  queue: dict[str, SampleItem] = field(default_factory=dict)

  @property
  def live(self) -> bool:
    return self.deleted_at == 0.0


class SamplePool:
  """Sole owner of all ephemeral sampling state (never persisted to SQLite)."""

  def __init__(self) -> None:
    self.endpoints: dict[str, SampleEndpoint] = {}
    self.replies: OrderedDict[str, tuple[Reply, float, bool]] = OrderedDict()
    self.seen: dict[tuple[str, int], tuple[str, float]] = {}
    self.completions: dict[tuple[str, int], list[tuple[int, str, bool, int | None]]] = {}
    self.completion_events: dict[tuple[str, int], asyncio.Event] = {}
    self.q_bytes = self.r_bytes = self.seq = self.claim_seq = self.completion_cursor = 0

  def create(self, run: Run, now: float) -> SampleEndpoint:
    ep = SampleEndpoint(run, now)
    self.endpoints[run.id] = ep
    return ep

  def info(self, run_id: str) -> dict | None:
    if (ep := self.endpoints.get(run_id)) is None:
      return None
    status = RunStatus.DELETED if not ep.live else RunStatus.FRESH
    return {**asdict(ep.run), "created": ep.created, "status": str(status), **ep.counters}

  def join(self, run_id: str) -> int:
    if (ep := self.endpoints.get(run_id)) is None:
      return 1
    ep.clients += 1
    return ep.clients

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    hit = self.seen.get((run_id, seq_id))
    return hit[0] if hit and hit[1] > now else None

  def submit(
    self,
    run_id: str,
    body: bytes,
    *,
    seq_id: int | None,
    cost: int,
    version: str | None,
    account_of: Callable[[str], str],
    now: float,
    session_ttl: float,
  ) -> str | None:
    if seq_id is not None and (existing := self.seen_request(run_id, seq_id, now)):
      return existing
    if (ep := self.endpoints.get(run_id)) is None or not ep.live:
      return None
    if self.q_bytes + len(body) > SAMPLE_QUEUE_BYTES:
      raise QueueFullError("sampling queue memory limit reached")
    if not ep.queue and ep.fair_ms is None:
      acct, spec = account_of(run_id), ep.run.spec
      peers = [
        o.fair_ms
        for k, o in self.endpoints.items()
        if o.live and o.fair_ms is not None and o.run.spec == spec and account_of(k) == acct
      ]
      ep.fair_ms = min(peers, default=0.0)
    self.seq += 1
    cmd = Cmd(run_id, f"{time.time_ns() // 1_000_000}-{self.seq}", Op.SAMPLE, body, cost)
    req_id = cmd.request_id
    self.q_bytes += len(body)
    clone_id = (seq_id // 1_000_000_000) if (seq_id is not None and seq_id >= 0) else 0
    ep.queue[req_id] = SampleItem(cmd, version=version, cloned_sampler_id=clone_id)
    if seq_id is not None:
      self.seen[run_id, seq_id] = (req_id, now + session_ttl)
    return req_id

  def heads(self, spec: WorkerSpec, staged: set[str], allow_base: bool = True) -> dict[str, SampleItem]:
    out: dict[str, SampleItem] = {}
    for rid, ep in self.endpoints.items():
      if ep.live and ep.run.spec == spec and ep.queue:
        for it in ep.queue.values():
          if it.owner is None and ((allow_base and it.version is None) or it.version in staged):
            out[rid] = it
            break
    return out

  def claim(self, cmd: Cmd, owner: Owner, gpus: tuple[int, ...], now: float) -> None:
    self.claim_seq += 1
    it = self.endpoints[cmd.run].queue[cmd.request_id]
    it.owner, it.gpus, it.since, it.claim_seq = owner, gpus, now, self.claim_seq

  def active_for_node(self, node_id: str, boot_id: str) -> list[tuple[SampleEndpoint, SampleItem]]:
    items = [
      (ep, it)
      for ep in self.endpoints.values()
      if ep.live
      for it in ep.queue.values()
      if it.owner and it.owner[1:] == (node_id, boot_id)
    ]
    items.sort(key=lambda pair: pair[1].claim_seq)
    return items

  def calls_for_node(
    self, node_id: str, boot_id: str, active_ids: set[str]
  ) -> tuple[tuple[SampleCall, ...], tuple[str, ...]]:
    calls, want = [], []
    for ep, it in self.active_for_node(node_id, boot_id):
      rid = it.cmd.request_id
      want.append(rid)
      if rid not in active_ids:
        calls.append(SampleCall(rid, it.owner[0], ep.run.spec, it.gpus, it.cmd, it.version, it.attempt))
    return tuple(calls), tuple(want)

  def worker_items(self, owner: Owner) -> list[tuple[SampleEndpoint, SampleItem]]:
    return [(ep, it) for ep in self.endpoints.values() if ep.live for it in ep.queue.values() if it.owner == owner]

  def pending(self, req_id: str, owner: Owner | None, attempt: int) -> tuple[SampleEndpoint, SampleItem] | None:
    ep = self.endpoints.get(req_id.partition("/")[0])
    item = ep.queue.get(req_id) if ep else None
    if ep is None or item is None or item.owner != owner or item.attempt != attempt:
      return None
    return ep, item

  def complete(
    self, req_id: str, owner: Owner | None, reply: Reply, attempt: int, expires: float
  ) -> tuple[SampleEndpoint, SampleItem, Reply] | None:
    if (hit := self.pending(req_id, owner, attempt)) is None:
      return None
    ep, item = hit
    ep.queue.pop(req_id)
    self.q_bytes -= len(item.cmd.body)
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
    if not ep.queue:
      ep.fair_ms = None
    self.completion_cursor += 1
    ckey = (ep.run.id, item.cloned_sampler_id)
    self.completions.setdefault(ckey, []).append(
      (self.completion_cursor, req_id, clean.ok, len(clean.body) if clean.ok else None)
    )
    if ev := self.completion_events.get(ckey):
      ev.set()
    return ep, item, clean

  def read_reply(self, req_id: str, now: float, read_ttl: float) -> Reply | None:
    if (hit := self.replies.get(req_id)) and hit[1] > now:
      self.replies.move_to_end(req_id)
      self.replies[req_id] = (hit[0], min(hit[1], now + read_ttl), True)
      return hit[0]
    ep = self.endpoints.get(req_id.partition("/")[0])
    if ep is None or req_id not in ep.queue:
      raise RequestGoneError(f"sampling request gone: {req_id}")
    return None

  def reclaim(self, predicate: Callable[[SampleItem], bool]) -> set[str]:
    touched: set[str] = set()
    for ep in self.endpoints.values():
      for it in ep.queue.values():
        if it.owner and predicate(it):
          touched.add(it.owner[1])
          it.attempt, it.owner, it.gpus, it.since = it.attempt + 1, None, (), 0.0
    return touched

  def _prune_completions(self, keep: Callable[[str], bool]) -> None:
    for key in [k for k in self.completions if not keep(k[0])]:
      self.completions.pop(key, None)
    for key in [k for k in self.completion_events if not keep(k[0])]:
      self.completion_events.pop(key).set()

  def delete(self, run_id: str, now: float) -> tuple[list[str], set[str]]:
    if (ep := self.endpoints.get(run_id)) is None:
      return [], set()
    dropped, touched_nodes = list(ep.queue), set()
    for it in ep.queue.values():
      self.q_bytes -= len(it.cmd.body)
      if it.owner:
        touched_nodes.add(it.owner[1])
    ep.queue.clear()
    ep.deleted_at = now
    self.seen = {k: v for k, v in self.seen.items() if k[0] != run_id}
    self._prune_completions(lambda r: r != run_id)
    return dropped, touched_nodes

  def queued_and_in_flight(self, run_id: str) -> dict:
    if (ep := self.endpoints.get(run_id)) is None or not ep.live:
      return {"live": False}
    now = time.monotonic()
    fly = [
      {"request_id": k, "trainer": it.owner[0], "deliveries": 1, "seconds": max(0.0, now - (it.since or now))}
      for k, it in ep.queue.items()
      if it.owner
    ]
    return {"live": True, "queued": len(ep.queue) - len(fly), "in_flight": fly}

  def live_versions(self) -> set[str]:
    return {it.version for ep in self.endpoints.values() for it in ep.queue.values() if it.version}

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

  def gc(self, now: float, session_ttl: float, live_sessions: set[str]) -> None:
    for req_id, (_, exp, _) in list(self.replies.items()):
      if exp <= now:
        self.r_bytes -= len(self.replies.pop(req_id)[0].body)
    self.seen = {k: v for k, v in self.seen.items() if v[1] > now}
    cutoff = now - session_ttl
    self.endpoints = {
      r: ep
      for r, ep in self.endpoints.items()
      if ep.live or ep.deleted_at > cutoff or ep.queue or ep.run.session in live_sessions
    }
    live_eps = {r for r, ep in self.endpoints.items() if ep.live}
    self._prune_completions(live_eps.__contains__)
