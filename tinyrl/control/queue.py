"""Training commands are queued in SQLite. Sample requests stay in memory until completion."""

import time
import uuid
from dataclasses import dataclass
from itertools import chain

import msgspec

from tinyrl.control import samples
from tinyrl.types import Cmd, Op, Reply

COLUMNS = (
  "seq,id,run_id AS run,op,cost,uri,owner_wid,owner_node,owner_boot,gpus,claimed_at,snapshot,version,0 AS attempt"
)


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

  @property
  def id(self):
    return f"{self.run}/{self.entry_id}"


PAYLOAD = (
  COLUMNS
  + ",body,stab,(SELECT data FROM custom_losses WHERE id=commands.uri AND commands.op='forward_backward') AS loss"
)


class CommandQueue:
  def __init__(self, db):
    self.db = db
    self.claimed_samples = {}
    self.sampling_sessions, self.sample_replies = {}, samples.SampleReplies()
    self.queued_bytes = 0
    self.db.sql(f"CREATE TEMP VIEW pending AS SELECT {COLUMNS},0 AS sample FROM commands")
    self.db.sql("""CREATE TEMP VIEW training_heads AS SELECT p.*, r.status AS run_status,r.snapshot AS saved,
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
    return chain(
      self.claimed_samples.values(),
      self.db.sql("SELECT * FROM pending WHERE owner_wid IS NOT NULL ORDER BY claimed_at,seq"),
    )

  def head(self, run):
    return self.db.one("SELECT * FROM training_heads WHERE run=?", (run,))

  def last_seq(self):
    return self.db.one("SELECT coalesce(max(seq),0) FROM sqlite_sequence WHERE name='commands'")[0]

  def add_training(self, seq, rid, req, op, cost, uri, payload, refs, seq_id, expires):
    pins = self.db.read_stability(refs, time.time()) if refs else None
    self.db.sql(
      "INSERT INTO commands(seq,id,run_id,op,cost,uri,body,stab) VALUES(?,?,?,?,?,?,?,?)",
      (seq, req, rid, Op(op), cost, uri, payload, msgspec.msgpack.encode(pins) if pins else None),
    )
    if seq_id is not None:
      self.db.sql("INSERT OR REPLACE INTO dedup VALUES(?,?,?,?)", (rid, seq_id, req, expires))

  def add_sample(self, session, entry, body, cost, seq_id, expires):
    if self.queued_bytes + len(body) > samples.SAMPLE_QUEUE_BYTES:
      raise samples.QueueFullError("sampling queue memory limit reached")
    model = session.model
    path = model.model_path
    ckpt = self.db.get_checkpoint(path) if path else None
    c = Sample(model.id, entry, body, cost, ckpt.version if ckpt else None, max(0, seq_id or 0) // 1_000_000_000)
    self.sampling_sessions[c.run] = session
    session.calls[c.id] = session.streams[c.version][c.id] = c
    self.queued_bytes += len(body)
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
    if self.db.one("SELECT 1 FROM commands WHERE owner_wid=? AND owner_node=? AND owner_boot=?", owner):
      return None
    saving = head.op in (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_EXTERNAL, Op.SAVE_WEIGHTS_FOR_SAMPLER)
    version = uuid.uuid4().hex if saving else head.source_version
    snapshot = None if head.op == Op.LOAD_WEIGHTS else head.saved
    return self.db.one(
      f"""UPDATE commands SET owner_wid=?,owner_node=?,owner_boot=?,gpus=?,claimed_at=?,snapshot=?,version=?
      WHERE id=? AND owner_wid IS NULL RETURNING {PAYLOAD},0 AS sample""",
      (*owner, ",".join(map(str, block)), time.time(), snapshot, version, head.id),
    )

  def ready_heads(self):
    """One unclaimed head per trainer FIFO or sampler weight version."""
    yield from self.db.sql("SELECT * FROM ready_trainers")
    for session in self.sampling_sessions.values():
      yield from session.heads()

  def queued(self, head):
    return (c for c in self.sampling_sessions[head.run].streams[head.version].values() if not c.owner)

  def remove_sample(self, c):
    self.queued_bytes -= len(c.body)
    del self.sampling_sessions[c.run].calls[c.id]
    self.claimed_samples.pop(c.id, None)
    streams = self.sampling_sessions[c.run].streams
    del streams[c.version][c.id]
    if not streams[c.version]:
      del streams[c.version]

  def finish_sample(self, c, delta, gpu, reply, ttl):
    # Only publish in RAM after the durable accounting transaction commits.
    session = self.sampling_sessions[c.run]
    self.remove_sample(c)
    for k, n in delta.items():
      session.counters[k] += n
    session.fair_ms = session.fair_ms + gpu if session.depth and session.fair_ms is not None else None
    self.sample_replies.publish(session, c, reply, ttl)

  def work(self, c, run=None):
    if c.sample:
      return Cmd(c.run, c.entry_id, Op.SAMPLE, c.body, c.cost, version=c.version, attempt=c.attempt)
    if "body" not in c.keys():
      c = self.db.one(f"SELECT {PAYLOAD} FROM commands WHERE id=?", (c.id,))
    return Cmd(
      c.run,
      c.entry_id,
      Op(c.op),
      c.body,
      c.cost,
      msgspec.msgpack.decode(c.stab, type=dict[str, bytes | tuple[str, int, int]]) if c.stab else None,
      msgspec.msgpack.decode(c.loss) if c.loss else None,
      model=run,
      snapshot=c.snapshot,
      version=c.version,
    )

  def reclaim(self, node, boot, holding=(), staged=None, drain=False):
    for key, c in list(self.claimed_samples.items()):
      if c.owner[1:] == (node, boot) and (
        staged is None or (key not in holding and (drain or c.version and c.version not in staged))
      ):
        del self.claimed_samples[key]
        c.owner, c.block, c.claimed_at, c.attempt = None, (), 0, c.attempt + 1

  @staticmethod
  def claimed_sample(session, req, owner, attempt):
    c = session.calls.get(req)
    return c if c and (c.owner, c.attempt) == (owner, attempt) else None

  def take_claim(self, req, owner, attempt):
    if session := self.sampling_sessions.get(req.partition("/")[0]):
      return self.claimed_sample(session, req, owner, attempt)
    # A training call is executed once. Only sampler deliveries can advance the attempt.
    if attempt:
      return None
    return self.db.one(
      f"""DELETE FROM commands WHERE id=? AND owner_wid IS ? AND owner_node IS ? AND owner_boot IS ?
        RETURNING {COLUMNS},0 AS sample""",
      (req, *(owner or (None, None, None))),
    )

  def read_reply(self, req, sample, ttl):
    if sample:
      return self.sample_replies.read_reply(req, ttl, pending=bool(self.get(req)))
    now = time.time()
    if row := self.db.one(
      "SELECT data,expires FROM replies WHERE id=? AND (expires>? OR EXISTS(SELECT 1 FROM commands WHERE id=replies.id))",
      (req, now),
    ):
      if row.expires > now + ttl:
        self.db.sql("UPDATE replies SET expires=min(expires,?) WHERE id=?", (now + ttl, req))
      return msgspec.msgpack.decode(row.data, type=Reply)
