"""Sampling endpoints, staged-weight admission, and cursor notifications over the shared request ledger."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field

from tinyrl.control.db import DB
from tinyrl.helpers import getenv
from tinyrl.types import (
  COUNTERS,
  Owner,
  Reply,
  RequestState,
  Run,
  RunStatus,
  WorkerSpec,
)

SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)


@dataclass
class SampleEndpoint:
  run: Run
  created: float
  clients: int = 0
  deleted_at: float = 0.0
  counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))

  @property
  def live(self) -> bool:
    return self.deleted_at == 0.0


class SamplePool:
  """Only endpoint metadata and cursor notifications; request truth lives in ephemeral SQLite."""

  def __init__(self, db: DB) -> None:
    self.db = db
    self.endpoints: dict[str, SampleEndpoint] = {}
    self.completions: dict[tuple[str, int], list[tuple[int, str, bool, int | None]]] = {}
    self.completion_events: dict[tuple[str, int], asyncio.Event] = {}
    self.completion_cursor = 0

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

  def heads(self, spec: WorkerSpec, staged: set[str], allow_base: bool = True) -> dict[str, RequestState]:
    out = {}
    versions = json.dumps(sorted(staged))
    for rid, ep in self.endpoints.items():
      if ep.live and ep.run.spec == spec:
        rows = self.db.requests(
          "run_id=? AND owner_wid IS NULL AND ((? AND version IS NULL) OR version IN (SELECT value FROM json_each(?)))",
          (rid, allow_base, versions), sample=True, limit=1,
        )
        if rows:
          out[rid] = rows[0]
    return out

  def pending(self, req_id: str, owner: Owner | None, attempt: int) -> tuple[SampleEndpoint, RequestState] | None:
    ep = self.endpoints.get(req_id.partition("/")[0])
    item = self.db.get_command(req_id, sample=True)
    if ep is None or item is None or item.owner != owner or item.attempt != attempt:
      return None
    return ep, item

  def publish(self, item: RequestState, reply: Reply) -> None:
    self.completion_cursor += 1
    key = (item.cmd.run, item.cloned_sampler_id)
    self.completions.setdefault(key, []).append(
      (self.completion_cursor, item.cmd.request_id, reply.ok, len(reply.body) if reply.ok else None)
    )
    if ev := self.completion_events.get(key):
      ev.set()

  def reclaim(self, predicate: Callable[[RequestState], bool]) -> set[str]:
    with self.db:
      return {
        it.owner[1] for it in self.db.claimed_commands(sample=True) if predicate(it) and self.db.reclaim_sample(it)
      }

  def _prune_completions(self, keep: Callable[[str], bool]) -> None:
    for key in [k for k in self.completions if not keep(k[0])]:
      self.completions.pop(key, None)
    for key in [k for k in self.completion_events if not keep(k[0])]:
      self.completion_events.pop(key).set()

  def delete(self, run_id: str, now: float) -> list[str]:
    if (ep := self.endpoints.get(run_id)) is None:
      return []
    commands = self.db.run_commands(run_id, sample=True)
    with self.db:
      self.db.remove_command(None, run_id, deleting=True, sample=True)
    ep.deleted_at = now
    self._prune_completions(lambda r: r != run_id)
    return [it.cmd.request_id for it in commands]

  async def retrieve_futures(
    self,
    sampling_session_id: str,
    cloned_sampler_id: int = 0,
    prev_cursor: int = 0,
    timeout: float = 30.0,
    retrieved_request_ids: Iterable[str] = (),
  ) -> tuple[list[dict], int]:
    key = (sampling_session_id, cloned_sampler_id)
    with self.db:
      self.db.discard_sample_replies(retrieved_request_ids)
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
    with self.db:
      self.db.gc_samples(now)
    cutoff = now - session_ttl
    self.endpoints = {
      r: ep
      for r, ep in self.endpoints.items()
      if ep.live or ep.deleted_at > cutoff or ep.run.session in live_sessions
    }
    live_eps = {r for r, ep in self.endpoints.items() if ep.live}
    self._prune_completions(live_eps.__contains__)
