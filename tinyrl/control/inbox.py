"""Commands retain the PR139 row from submission until their fenced settlement."""

import time
from dataclasses import dataclass
from itertools import chain

import msgspec

from tinyrl.control import samples
from tinyrl.types import Cmd, Op, Reply, Work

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


class Inbox:
  def __init__(self, db):
    self.db, self.sql = db, db.sql
    self.active = {}
    self.sessions, self.results = {}, samples.SampleReplies()
    self.queued_bytes = 0
    self.sql(f"CREATE TEMP VIEW pending AS SELECT {COLUMNS},0 AS sample FROM commands")

  def get(self, req):
    if s := self.sessions.get(req.partition("/")[0]):
      return s.calls.get(req)
    return self.db.one("SELECT * FROM pending WHERE id=?", (req,))

  def rows(self, run):
    if session := self.sessions.get(run):
      return session.calls.values()
    return self.sql("SELECT * FROM pending WHERE run=? ORDER BY seq", (run,))

  def owned(self):
    return chain(
      self.active.values(), self.sql("SELECT * FROM pending WHERE owner_wid IS NOT NULL ORDER BY claimed_at,seq")
    )

  def head(self, run):
    if run in self.sessions:
      return next(iter(self.rows(run)), None)
    return self.db.one("SELECT * FROM pending WHERE run=? ORDER BY seq LIMIT 1", (run,))

  def ready(self, run):
    if run.role != "sampler":
      c = self.head(run.id)
      return {None: c} if c and c.owner is None else {}
    return {
      v: head
      for v, stream in self.sessions[run.id].streams.items()
      if (head := next((c for c in stream.values() if not c.owner), None))
    }

  def queued(self, head):
    return (c for c in self.sessions[head.run].streams[head.version].values() if not c.owner)

  def remove_sample(self, c):
    self.queued_bytes -= len(c.body)
    del self.sessions[c.run].calls[c.id]
    self.active.pop(c.id, None)
    streams = self.sessions[c.run].streams
    del streams[c.version][c.id]
    if not streams[c.version]:
      del streams[c.version]

  def seen(self, run, client, sample):
    if client is not None:
      if sample:
        hit = s.seen.get(client) if (s := self.sessions.get(run)) else None
        return hit[0] if hit and hit[1] > time.time() else None
      row = self.db.one(
        "SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (run, client, time.time())
      )
      return row[0] if row else None

  def submit(self, cmd, seq, client, ttl, uri, pins, version, session):
    ram = session is not None
    if ram:
      if self.queued_bytes + len(cmd.body) > samples.SAMPLE_QUEUE_BYTES:
        raise samples.QueueFullError("sampling queue memory limit reached")
      c = Sample(cmd.run, cmd.entry_id, cmd.body, cmd.cost, version, max(0, client or 0) // 1_000_000_000)
      self.sessions[c.run] = session
      session.calls[c.id] = session.streams[version][c.id] = c
      self.queued_bytes += len(cmd.body)
    else:
      self.sql(
        """INSERT INTO commands(seq,id,run_id,op,cost,uri,body,stab,version)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (
          seq,
          cmd.request_id,
          cmd.run,
          cmd.op,
          cmd.cost,
          uri,
          cmd.body,
          msgspec.msgpack.encode(pins) if pins else None,
          version,
        ),
      )
    if client is not None:
      expires = time.time() + ttl
      if ram:
        session.seen[client] = (cmd.request_id, expires)
      else:
        self.sql("INSERT OR REPLACE INTO dedup VALUES(?,?,?,?)", (cmd.run, client, cmd.request_id, expires))

  def work(self, c, run=None):
    if c.sample:
      return Work(Cmd(c.run, c.entry_id, Op.SAMPLE, c.body, c.cost), None, None, c.version, c.attempt)
    body, pins, loss = self.db.one(
      """SELECT c.body,c.stab,l.data FROM commands c LEFT JOIN custom_losses l ON l.id=c.uri AND c.op='forward_backward' WHERE c.id=?""",
      (c.id,),
    )
    cmd = Cmd(
      c.run,
      c.entry_id,
      Op(c.op),
      body,
      c.cost,
      msgspec.msgpack.decode(pins, type=dict[str, bytes | tuple[str, int, int]]) if pins else None,
      msgspec.msgpack.decode(loss) if loss else None,
    )
    return Work(cmd, run, c.snapshot, c.version, c.attempt)

  def reclaim(self, node, boot, holding=(), staged=None, drain=False):
    for key, c in list(self.active.items()):
      if c.owner[1:] == (node, boot) and (
        staged is None or (key not in holding and (drain or c.version and c.version not in staged))
      ):
        del self.active[key]
        c.owner, c.block, c.claimed_at, c.attempt = None, (), 0, c.attempt + 1

  def versions(self, now):
    roots = {
      v
      for (v,) in self.sql(
        """SELECT version FROM pending WHERE version IS NOT NULL UNION SELECT snapshot FROM pending WHERE snapshot IS NOT NULL
       UNION SELECT ref FROM stability WHERE typeof(ref)='text' AND expires>?""",
        (now,),
      )
    }
    for (raw,) in self.sql("SELECT stab FROM commands WHERE stab IS NOT NULL"):
      roots.update(ref[0] for ref in msgspec.msgpack.decode(raw).values() if not isinstance(ref, bytes))
    return roots | {v for s in self.sessions.values() for v in s.streams if v}

  def consume(self, req, owner, attempt):
    """Consume one durable claim, or identify the matching process-local claim before committing its bill."""
    if s := self.sessions.get(req.partition("/")[0]):
      c = s.calls.get(req)
      return c if c and (c.owner, c.attempt) == (owner, attempt) else None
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
      return self.results.read_reply(req, ttl, pending=bool(self.get(req)))
    now = time.time()
    if row := self.db.one(
      "SELECT data,expires FROM replies WHERE id=? AND (expires>? OR EXISTS(SELECT 1 FROM commands WHERE id=replies.id))",
      (req, now),
    ):
      if row.expires > now + ttl:
        self.sql("UPDATE replies SET expires=min(expires,?) WHERE id=?", (now + ttl, req))
      return msgspec.msgpack.decode(row.data, type=Reply)
