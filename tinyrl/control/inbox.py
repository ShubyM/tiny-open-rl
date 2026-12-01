"""Pending calls keep a FIFO position per model and a physical owner until settlement."""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import msgspec

from tinyrl.control import samples
from tinyrl.control.db import Table
from tinyrl.types import Cmd, Op, Owner, Reply, Work


@dataclass
class Call:
  cmd: Cmd
  seq: int
  uri: str | None = None
  owner: Owner | None = None
  snapshot: str | None = None
  version: str | None = None
  block: tuple[int, ...] = ()
  claimed_at: float = 0.0
  cancelled: bool = False
  attempt: int = 0
  clone: int = 0

  @property
  def sample(self):
    return self.cmd.op == Op.SAMPLE


class Inbox(Table):
  """Active calls indexed by request ID, immutable model version and physical owner."""

  def __init__(self, db, losses):
    self.streams, self.active = defaultdict(lambda: defaultdict(dict)), {}
    self.losses, self.samples, self.queued_bytes = losses, samples.SampleReplies(), 0
    super().__init__(db, "cmds", Call, volatile=lambda call: call.sample)

  def reload(self):
    super().reload()
    self.streams.clear()
    # Rebuilding a durable index never reorders the still-active RAM grants.
    self.active = {k: c for k, c in self.active.items() if c.sample}
    for key, call in sorted(self.items(), key=lambda entry: entry[1].seq):
      self.index(key, call)

  def index(self, key, call):
    self.streams[call.cmd.run][call.version if call.sample else None][key] = call
    if call.owner:
      self.active[key] = call

  def __setitem__(self, key, call):
    super().__setitem__(key, call)
    self.index(key, call)

  def rows(self, run):
    return itertools.chain.from_iterable(stream.values() for stream in self.streams.get(run, {}).values())

  def depth(self, run):
    return sum(map(len, self.streams.get(run, {}).values()))

  def owned(self):
    return self.active.values()

  def head(self, run):
    return next(self.rows(run), None)

  def ready(self, run):
    """Return the first claimable call per immutable version; a claimed trainer head holds its whole FIFO."""
    ready = {}
    for version, stream in self.streams.get(run, {}).items():
      head = next(iter(stream.values()))
      if head.owner and head.sample:
        head = next((c for c in stream.values() if not c.owner), None)
      if head and not head.owner:
        ready[version] = head
    return ready

  def queued(self, head):
    stream = self.streams[head.cmd.run][head.version]
    return (c for c in stream.values() if not c.owner)

  def held(self, owner):
    return [c for c in self.owned() if c.owner == owner]

  def versions(self):
    roots = {v for c in self.values() for v in (c.version, c.snapshot) if v}
    roots.update(
      ref[0] for c in self.values() for ref in (c.cmd.stability or {}).values() if not isinstance(ref, bytes)
    )
    return roots

  def seen_id(self, run, seq, sample):
    if seq is None:
      return None
    if not sample:
      return self.db.recall(f"s:{run}:{seq}", str)
    hit = self.samples.seen.get(f"{run}:{seq}")
    return hit[0] if hit and hit[1] > time.time() else None

  def submit(self, cmd, seq, client, ttl, uri=None, refs=None, version=None):
    call = Call(cmd, seq, uri, version=version, clone=max(0, client or 0) // 1_000_000_000)
    if call.sample:
      if self.queued_bytes + len(cmd.body) > samples.SAMPLE_QUEUE_BYTES:
        raise samples.QueueFullError("sampling queue memory limit reached")
      self.queued_bytes += len(cmd.body)
    else:
      pins = self.db.read_stability(refs, time.time()) if refs else {}
      inline = {k: v for k, v in pins.items() if isinstance(v, bytes)}
      if inline:
        self.db.put_blob(f"s:{cmd.request_id}", msgspec.msgpack.encode(inline))
      self.db.put_blob(f"c:{cmd.request_id}", cmd.body)
      call.cmd = replace(cmd, body=b"", stability={k: v for k, v in pins.items() if k not in inline} or None)
    self[cmd.request_id] = call
    if client is not None:
      key, expires = f"{cmd.run}:{client}", time.time() + ttl
      if call.sample:
        self.samples.seen[key] = (cmd.request_id, expires)
      else:
        self.db.remember("s:" + key, cmd.request_id, expires)

  def work(self, call, run=None):
    cmd = call.cmd
    if not call.sample:
      key = cmd.request_id
      pins = cmd.stability or {}
      if cmd.op == Op.FORWARD_BACKWARD and (raw := self.db.get_blob(f"s:{key}")):
        pins = pins | msgspec.msgpack.decode(raw)
      cmd = replace(
        cmd,
        body=self.db.get_blob(f"c:{key}") or b"",
        stability=pins or None,
        custom_loss=self.losses.get(call.uri) if call.uri and cmd.op == Op.FORWARD_BACKWARD else None,
      )
    return Work(cmd, run, call.snapshot, call.version, call.attempt)

  def claim(self, call, owner, block, run=None, *, snapshot=None, version=None):
    call.owner, call.block, call.claimed_at = owner, block, time.time()
    if not call.sample:
      call.snapshot, call.version = snapshot, version
    self.save(call.cmd.request_id)
    return self.work(call, run)

  def reclaim(self, pred):
    for c in list(self.owned()):
      if c.sample and pred(c):
        del self.active[c.cmd.request_id]
        c.owner, c.block, c.claimed_at, c.attempt = None, (), 0.0, c.attempt + 1

  def status(self, run):
    rows = self.rows(run)
    return samples.flight_status(
      self.depth(run), [(c.cmd.request_id, c.owner[0], c.claimed_at) for c in rows if c.owner], time.time()
    )

  def remove(self, call):
    key = call.cmd.request_id
    del self[key]
    self.active.pop(key, None)
    streams = self.streams[call.cmd.run]
    version = call.version if call.sample else None
    del streams[version][key]
    if not streams[version]:
      del streams[version]
    if not streams:
      del self.streams[call.cmd.run]
    if call.sample:
      self.queued_bytes -= len(call.cmd.body)
    else:
      self.db.del_blob(f"c:{key}")
      self.db.del_blob(f"s:{key}")

  def store_reply(self, key, reply, ttl):
    self.db.remember("r:" + key, reply, time.time() + ttl)

  def read_reply(self, req, sample, ttl):
    if sample:
      return self.samples.read_reply(req, ttl, pending=req in self)
    return self.db.recall("r:" + req, Reply, ttl)

  def gc(self, now, runs):
    self.samples.gc(now, runs)
    self.db.expire(now)
