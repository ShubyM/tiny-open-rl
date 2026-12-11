"""Training commands are queued in SQLite. Sample requests stay in memory until completion."""

import time
import uuid
from dataclasses import dataclass
from functools import cached_property
from itertools import chain

from msgspec import msgpack

from tinyrl.control import samples
from tinyrl.control.db import OWNER
from tinyrl.types import SAVE_KINDS, Cmd, Op, Reply, StabSlice

LIVE_REPLY = "(expires>? OR EXISTS(SELECT 1 FROM commands WHERE commands.id=replies.id))"
COLUMNS = "seq,id,run_id AS run,op,cost,uri,owner_wid,owner_node,owner_boot,gpus,claimed_at,snapshot,version,0 AS attempt,0 AS sample"
LOSS = "(SELECT data FROM custom_losses WHERE id=commands.uri AND commands.op='forward_backward')"
PAYLOAD = f"{COLUMNS},body,stab,{LOSS} AS loss"


@dataclass
class Sample:
  run: str
  entry_id: str
  body: bytes
  cost: int
  version: str | None
  clone: int
  owner: tuple | None = None
  block: tuple = ()
  claimed_at: float = 0
  attempt: int = 0
  op = Op.SAMPLE
  sample = True
  snapshot = None

  @cached_property
  def id(self):
    return f"{self.run}/{self.entry_id}"


class CommandQueue:
  def __init__(self, db):
    self.db = db
    self.claimed_samples = {}
    self.sampling_sessions, self.sample_replies = {}, samples.SampleReplies()
    self.queued_bytes = 0
    self.db.sql(f"CREATE TEMP VIEW pending AS SELECT {COLUMNS} FROM commands")
    self.db.sql("""CREATE TEMP VIEW training_heads AS SELECT p.*, r.status AS run_status,r.snapshot AS saved,
      r.owner_wid AS source_wid,r.owner_node AS source_node,r.owner_boot AS source_boot,
      ck.version AS source_version,ck.expires_at AS source_expires
      FROM training_runs r CROSS JOIN pending p ON p.run=r.id AND p.seq=(SELECT min(seq) FROM commands WHERE run_id=r.id)
      LEFT JOIN checkpoints ck ON p.op='load_weights' AND ck.uri=p.uri WHERE r.status!='deleted'""")

    # Seek the first key of each trainer FIFO in (run_id,seq). A million commands in
    # one queue cost a single seek, and trainers with empty queues cost nothing.
    self.db.sql("""CREATE TEMP VIEW ready_trainers AS
      WITH RECURSIVE queues(id) AS (
        SELECT min(run_id) FROM commands UNION ALL
        SELECT (SELECT min(run_id) FROM commands WHERE run_id>queues.id) FROM queues WHERE id IS NOT NULL
      )
      SELECT h.* FROM queues CROSS JOIN training_heads h ON h.run=queues.id WHERE h.owner_wid IS NULL""")

  def get(self, req):
    if s := self.sampling_sessions.get(req.partition("/")[0]):
      return s.calls.get(req)
    return self.db.one("SELECT * FROM pending WHERE id=?", (req,))

  def owned(self):
    trainers = self.db.sql("SELECT * FROM pending WHERE owner_wid IS NOT NULL ORDER BY claimed_at,seq")
    return chain(self.claimed_samples.values(), trainers)

  def head(self, run, owner=None):
    # A claim is eligible only on the worker with the latest unsaved weights.
    sql = "SELECT * FROM training_heads WHERE run=?"
    if not owner:
      return self.db.one(sql, (run,))
    sql += " AND owner_wid IS NULL AND (source_wid IS NULL OR (source_wid,source_node,source_boot)=(?,?,?))"
    return self.db.one(sql, (run, *owner))

  def last_seq(self):
    return self.db.scalar("SELECT max(seq) FROM sqlite_sequence WHERE name='commands'") or 0

  def add_training(self, cmd: Cmd, seq, seq_id, expires, uri, refs):
    pins = self.db.read_stability(refs, time.time()) if refs else None
    stab = msgpack.encode(pins) if pins else None
    self.db.sql(
      "INSERT INTO commands(seq,id,run_id,op,cost,uri,body,stab) VALUES(?,?,?,?,?,?,?,?)",
      (seq, cmd.request_id, cmd.run, cmd.op, cmd.cost, uri, cmd.body, stab),
    )
    if seq_id is not None:
      self.db.sql("INSERT OR REPLACE INTO dedup VALUES(?,?,?,?)", (cmd.run, seq_id, cmd.request_id, expires))

  def add_sample(self, session, cmd: Cmd, seq_id, expires):
    if self.queued_bytes + len(cmd.body) > samples.SAMPLE_QUEUE_BYTES:
      raise samples.QueueFullError("sampling queue memory limit reached")
    model = session.model
    path = model.model_path
    ckpt = self.db.get_checkpoint(path) if path else None
    clone = max(0, seq_id or 0) // 1_000_000_000
    c = Sample(cmd.run, cmd.entry_id, cmd.body, cmd.cost, ckpt.version if ckpt else None, clone)
    self.sampling_sessions[c.run] = session
    session.calls[c.id] = session.streams[c.version][c.id] = c
    self.queued_bytes += len(cmd.body)
    if seq_id is not None:
      session.seen[seq_id] = (c.id, expires)
    if path and not ckpt:
      return ValueError(f"no checkpoint at {path}")
    expected = model.base, model.spec.lora
    if ckpt and ckpt.sampling_model(*expected) != expected:
      return ValueError(f"checkpoint {path} changed base model or adapter type. Create a new sampling session.")

  def reserve_sample(self, c, owner, block):
    if not c.owner and self.get(c.id) is c:
      c.owner, c.block, c.claimed_at = owner, block, time.time()
      self.claimed_samples[c.id] = c
      return c

  def reserve_training(self, head, owner, block):
    if any(s.owner == owner for s in self.claimed_samples.values()):
      return None
    version = uuid.uuid4().hex if head.op in SAVE_KINDS else head.source_version
    snapshot = None if head.op == Op.LOAD_WEIGHTS else head.saved
    return self.db.one(
      f"""UPDATE commands SET {OWNER}=(?,?,?),gpus=?,claimed_at=?,snapshot=?,version=?
      WHERE id=? AND owner_wid IS NULL
        AND NOT EXISTS(SELECT 1 FROM commands WHERE {OWNER}=(?,?,?))
      RETURNING {PAYLOAD}""",
      (*owner, ",".join(map(str, block)), time.time(), snapshot, version, head.id, *owner),
    )

  def ready_heads(self):
    """One unclaimed head per trainer FIFO or sampler weight version."""
    yield from self.db.sql("SELECT * FROM ready_trainers")
    for session in self.sampling_sessions.values():
      yield from session.heads()

  def queued(self, head, planned=()):
    return self.sampling_sessions[head.run].queued(head.version, planned)

  def remove_sample(self, c):
    self.queued_bytes -= len(c.body)
    session = self.sampling_sessions[c.run]
    del session.calls[c.id]
    self.claimed_samples.pop(c.id, None)
    stream = session.streams[c.version]
    del stream[c.id]
    if not stream:
      del session.streams[c.version]
    return session

  def finish_sample(self, c, delta, gpu, reply, ttl):
    # Only publish in RAM after the durable accounting transaction commits.
    session = self.remove_sample(c)
    session.counters.update(delta)
    session.fair_ms = session.fair_ms + gpu if session.depth and session.fair_ms is not None else None
    self.sample_replies.publish(session, c, reply, ttl)

  def work(self, c, run=None):
    if c.sample:
      return Cmd(c.run, c.entry_id, Op.SAMPLE, c.body, c.cost, version=c.version, attempt=c.attempt)
    if "body" not in c.keys():
      c = self.db.one(f"SELECT {PAYLOAD} FROM commands WHERE id=?", (c.id,))
    pins = msgpack.decode(c.stab, type=dict[str, bytes | StabSlice]) if c.stab else None
    loss = msgpack.decode(c.loss) if c.loss else None
    return Cmd(c.run, c.entry_id, Op(c.op), c.body, c.cost, pins, loss, run, c.snapshot, c.version)

  @staticmethod
  def claimed_sample(c, owner, attempt):
    return c if c and (c.owner, c.attempt) == (owner, attempt) else None

  def reclaim(self, node, boot, status=None):
    """Return unheld deliveries to the queue when a node can no longer start them."""
    held, cancel = set(), []
    if status:
      for wid, worker in status.workers.items():
        if not isinstance(worker.holding, dict):
          held.update(worker.holding)  # Older nodes only report IDs.
          continue
        for req, attempt in worker.holding.items():
          if self.claimed_sample(self.claimed_samples.get(req), (wid, node, boot), attempt):
            held.add(req)
          else:
            cancel.append((wid, req, attempt))
    staged = set(status.staged) | {None} if status and not status.draining else set()
    for req, c in list(self.claimed_samples.items()):
      if c.owner[1:] == (node, boot) and req not in held and c.version not in staged:
        del self.claimed_samples[req]
        c.owner, c.block, c.claimed_at, c.attempt = None, (), 0, c.attempt + 1
    return tuple(cancel)

  def take_claim(self, req, owner, attempt):
    if session := self.sampling_sessions.get(req.partition("/")[0]):
      return self.claimed_sample(session.calls.get(req), owner, attempt)
    # A training call is executed once. Only sampler deliveries can advance the attempt.
    if attempt:
      return None
    return self.db.one(
      f"DELETE FROM commands WHERE id=? AND {OWNER} IS (?,?,?) RETURNING {COLUMNS}",
      (req, *(owner or (None, None, None))),
    )

  def read_reply(self, req, sample, ttl):
    if sample:
      return self.sample_replies.read_reply(req, ttl, pending=bool(self.get(req)))
    now = time.time()
    if row := self.db.one(f"SELECT data,expires FROM replies WHERE id=? AND {LIVE_REPLY}", (req, now)):
      if row.expires > now + ttl:
        self.db.sql("UPDATE replies SET expires=min(expires,?) WHERE id=?", (now + ttl, req))
      return msgpack.decode(row.data, type=Reply)
