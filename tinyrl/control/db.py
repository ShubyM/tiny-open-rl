"""SQLite schema, transactions and persistent training state."""

import json
import shutil
import sqlite3
import tempfile
import time
import uuid
from functools import cached_property
from pathlib import Path

from filelock import FileLock, Timeout
from msgspec import msgpack

from tinyrl.control import upgrade
from tinyrl.control.queries import VISIBLE_CHECKPOINT, read_snapshot, register_search_functions
from tinyrl.types import LORA_TARGETS, Checkpoint, FencedError, Reply, Run, parse_uri

CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
COUNTERS = ("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms")
OWNER = "(owner_wid,owner_node,owner_boot)"
UNSETTLED = "lag!=0 OR service!=seen OR weight!=1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, active INT NOT NULL, seen REAL NOT NULL, created REAL NOT NULL, project_id TEXT NOT NULL DEFAULT 'default', display_name TEXT, finish_reason TEXT, meta TEXT NOT NULL DEFAULT '{}', user_meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS training_runs (id TEXT PRIMARY KEY, session_id TEXT NOT NULL DEFAULT '', account TEXT NOT NULL DEFAULT '', base_model TEXT NOT NULL, rank INT NOT NULL, exclusive INT NOT NULL DEFAULT 0, gpus INT NOT NULL DEFAULT 1, lora TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'fresh', owner_wid TEXT, owner_node TEXT, owner_boot TEXT, snapshot TEXT, created REAL NOT NULL, deleted_at REAL NOT NULL DEFAULT 0, steps INT NOT NULL DEFAULT 0, failed INT NOT NULL DEFAULT 0, cmds INT NOT NULL DEFAULT 0, tokens INT NOT NULL DEFAULT 0, busy_ms INT NOT NULL DEFAULT 0, wait_ms INT NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS commands (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, run_id TEXT NOT NULL, op TEXT NOT NULL, cost INT NOT NULL DEFAULT 1, uri TEXT, body BLOB NOT NULL, stab BLOB, owner_wid TEXT, owner_node TEXT, owner_boot TEXT, claimed_at REAL NOT NULL DEFAULT 0, gpus TEXT NOT NULL DEFAULT '', snapshot TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS checkpoints (uri TEXT PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL, version TEXT NOT NULL, size INT NOT NULL, time REAL NOT NULL, expires_at REAL, owned INT NOT NULL, public INT NOT NULL DEFAULT 0, base_model TEXT, project_id TEXT, meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS replies (id TEXT PRIMARY KEY, expires REAL, data BLOB);
CREATE TABLE IF NOT EXISTS dedup (run_id TEXT, seq_id INT, req_id TEXT, expires REAL, PRIMARY KEY (run_id, seq_id));
CREATE TABLE IF NOT EXISTS stability (seq_id TEXT PRIMARY KEY, ref TEXT NOT NULL, offset INT NOT NULL, length INT NOT NULL, expires REAL NOT NULL, start_byte INT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, service REAL NOT NULL DEFAULT 0, lag REAL NOT NULL DEFAULT 0, seen REAL NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS fenced (seq INTEGER PRIMARY KEY AUTOINCREMENT, boot_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS custom_losses (id TEXT PRIMARY KEY, session_id TEXT, data BLOB);
CREATE INDEX IF NOT EXISTS idx_runs_session ON training_runs(session_id);
CREATE INDEX IF NOT EXISTS idx_runs_owner ON training_runs(owner_node, owner_boot, owner_wid);
CREATE INDEX IF NOT EXISTS idx_commands_run_seq ON commands(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_commands_owner ON commands(owner_node, owner_boot, owner_wid);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run ON checkpoints(run_id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_time ON checkpoints(time DESC, uri DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_replies_expires ON replies(expires);
CREATE INDEX IF NOT EXISTS idx_dedup_expires ON dedup(expires);
CREATE INDEX IF NOT EXISTS idx_stability_expires ON stability(expires);
CREATE INDEX IF NOT EXISTS sdk_training_page ON training_runs(created DESC,id);
CREATE INDEX IF NOT EXISTS sdk_session_page ON sessions(micros(created),id);
CREATE INDEX IF NOT EXISTS sdk_session_seen ON sessions(active,seen);
CREATE INDEX IF NOT EXISTS sdk_checkpoint_page ON checkpoints(micros(time),uri);
CREATE INDEX IF NOT EXISTS sdk_checkpoint_owner ON checkpoints(run_id,time,uri,expires_at,size);
CREATE INDEX IF NOT EXISTS sdk_checkpoint_time ON checkpoints(time,uri,expires_at);
CREATE INDEX IF NOT EXISTS sdk_checkpoint_expiry ON checkpoints(expires_at) WHERE expires_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS live_nodes(id TEXT PRIMARY KEY, boot TEXT NOT NULL);
ALTER TABLE training_runs ADD COLUMN fair_ms REAL;
ALTER TABLE training_runs ADD COLUMN revision TEXT;
INSERT OR IGNORE INTO live_nodes SELECT owner_node,owner_boot FROM training_runs WHERE owner_node IS NOT NULL
  UNION SELECT owner_node,owner_boot FROM commands WHERE owner_node IS NOT NULL;
UPDATE training_runs SET owner_wid=NULL,owner_node=NULL,owner_boot=NULL WHERE status!='live';
UPDATE training_runs SET status='lost' WHERE status='live' AND owner_wid IS NULL;
"""

# Older databases may already have the current version without the transfers table and partial indexes.
ADDITIONS = f"""
CREATE TABLE IF NOT EXISTS transfers(token TEXT PRIMARY KEY, version TEXT NOT NULL, expires REAL NOT NULL, files TEXT);
CREATE INDEX IF NOT EXISTS transfer_expiry ON transfers(expires);
CREATE INDEX IF NOT EXISTS unsettled_accounts ON accounts(id) WHERE {UNSETTLED};
CREATE INDEX IF NOT EXISTS resident_trainers ON training_runs(id) WHERE owner_wid IS NOT NULL;
CREATE INDEX IF NOT EXISTS active_commands ON commands(claimed_at,seq) WHERE owner_wid IS NOT NULL;
CREATE TEMP VIEW trainers AS SELECT r.*,0 AS sample,
  (SELECT count(*) FROM commands c WHERE c.run_id=r.id) AS depth FROM training_runs r;
"""


class SessionFinishedError(LookupError):
  """An SDK session was explicitly closed by its client."""


class Record(sqlite3.Row):
  """A query result exposes its named columns and the physical owner shared by runs and commands."""

  def __getattr__(self, name):
    try:
      return self[name]
    except IndexError:
      raise AttributeError(name) from None

  @property
  def owner(self):
    return (self.owner_wid, self.owner_node, self.owner_boot) if self.owner_wid is not None else None

  @property
  def block(self):
    return tuple(int(g) for g in self.gpus.split(",") if g)

  @property
  def entry_id(self):
    return self.id.partition("/")[2]

  @cached_property
  def model(self):
    placement = dict(exclusive=bool(self.exclusive), gpus=self.gpus, account=self.account)
    return Run(self.id, self.base_model, self.rank, self.session_id, lora=json.loads(self.lora), **placement)

  @property
  def metadata(self):
    meta = json.loads(self.meta)
    if self.public or "public" in meta:
      meta["public"] = bool(self.public)
    if self.base_model is not None:
      meta["base"] = self.base_model
    if self.project_id is not None:
      meta["project_id"] = self.project_id
    return meta

  @property
  def counters(self):
    return {k: self[k] for k in COUNTERS}


class DB(sqlite3.Connection):
  sql, many = sqlite3.Connection.execute, sqlite3.Connection.executemany

  def __init__(self, path):
    folder = Path(tempfile.gettempdir()) if path == ":memory:" else Path(path).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    self.drafts = folder / ".tinyrl-uploads"
    super().__init__(path, timeout=5, isolation_level=None)
    self.row_factory, self.depth, self.node_epoch = Record, 0, None
    try:
      upgrade.schema_version(self)
      register_search_functions(self)
      self.create_function("writing_draft", 1, self.writing_draft)
      limit = time.monotonic() + 5
      while True:
        try:
          self.sql("PRAGMA journal_mode=WAL")
          break
        except sqlite3.OperationalError as exc:
          if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= limit:
            raise
          time.sleep(0.01)
      self.sql("PRAGMA synchronous=NORMAL")
      with self:
        if upgrade.schema_version(self) != upgrade.SCHEMA_VERSION:
          self._install(SCHEMA)
          for (raw,) in self.sql("SELECT data FROM replies"):
            msgpack.decode(raw, type=Reply)
          self.sql(f"PRAGMA user_version={upgrade.SCHEMA_VERSION}")
        self._install(ADDITIONS)
    except BaseException:
      self.close()
      raise

  def _install(self, script):
    # executescript commits before running, which would break atomic migrations.
    for statement in script.strip().rstrip(";").split(";"):
      self.sql(statement)

  def one(self, query, args=()):
    return self.sql(query, args).fetchone()

  def scalar(self, query, args=()):
    return row[0] if (row := self.one(query, args)) else None

  def column(self, query, args=()):
    return [value for (value,) in self.sql(query, args)]

  def __enter__(self):
    if not self.depth:
      self.sql("BEGIN IMMEDIATE")
      try:
        if self.node_epoch and not self.one("SELECT 1 FROM live_nodes WHERE id=? AND boot=?", self.node_epoch):
          raise FencedError(f"superseded boot {'/'.join(self.node_epoch)}")
      except BaseException:
        self.rollback()
        raise
      self.failed = (None, None, None)
    self.depth += 1
    return self

  def __exit__(self, typ, err, tb):
    if typ:
      self.failed = typ, err, tb
    self.depth -= 1
    if not self.depth:
      super().__exit__(*self.failed)
      if err is None and self.failed[1] is not None:
        raise self.failed[1]

  def trainer(self, rid):
    return self.one("SELECT *,0 AS sample FROM training_runs WHERE id=?", (rid,))

  def add_trainer(self, run, created=None, status="fresh"):
    fields = vars(run) | {"created": created or time.time(), "status": status, "lora": json.dumps(run.lora)}
    self.sql(
      """INSERT OR IGNORE INTO training_runs(id,base_model,rank,session_id,lora,exclusive,gpus,account,created,status)
      VALUES(:id,:base,:rank,:session,:lora,:exclusive,:gpus,:account,:created,:status)""",
      fields,
    )

  def heartbeat_session(self, sid, metadata=None, *, project_id=None, display_name=None, user_metadata=None):
    now = time.time()
    tags = json.dumps(metadata) if metadata else None
    user = json.dumps(user_metadata) if user_metadata is not None else None
    fields = dict(sid=sid, seen=now, created=round(now, 6), project=project_id, name=display_name, tags=tags, user=user)
    updated = self.sql(
      """INSERT INTO sessions(id,active,seen,created,project_id,display_name,meta,user_meta)
      VALUES(:sid,1,:seen,:created,coalesce(:project,'default'),:name,coalesce(:tags,'{}'),coalesce(:user,'{}'))
      ON CONFLICT(id) DO UPDATE SET active=1,seen=:seen,project_id=coalesce(:project,project_id),
      display_name=coalesce(:name,display_name),meta=coalesce(:tags,meta),user_meta=coalesce(:user,user_meta)
      WHERE finish_reason IS NULL""",
      fields,
    )
    if not updated.rowcount:
      raise SessionFinishedError(sid)

  def require_open_session(self, sid):
    if sid and self.scalar("SELECT finish_reason FROM sessions WHERE id=?", (sid,)) is not None:
      raise SessionFinishedError(sid)

  def finish_session(self, sid, reason):
    self.sql(
      "UPDATE sessions SET seen=0,finish_reason=? WHERE id=? AND active AND finish_reason IS NULL",
      (reason or "success", sid),
    )

  def session_ids(self, limit, offset):
    query = "SELECT id FROM sessions ORDER BY created DESC,id LIMIT ? OFFSET ?"
    return self.column(query, (max(0, limit), max(0, offset)))

  def get_session(self, sid, sampler_ids):
    with read_snapshot(self):
      if row := self.one("SELECT * FROM sessions WHERE id=?", (sid,)):
        trainers = self.column("SELECT id FROM training_runs WHERE session_id=? ORDER BY id", (sid,))
        samplers = sorted(sampler_ids)
        return {k: row[k] for k in ("created", "seen", "project_id", "display_name", "finish_reason")} | dict(
          active=bool(row.active),
          session_id=sid,
          metadata=json.loads(row.meta),
          user_metadata=json.loads(row.user_meta),
          live=bool(row.active) and row.finish_reason is None and time.time() - row.seen < 30,
          runs=sorted(trainers + samplers),
          training_run_ids=trainers,
          sampler_ids=samplers,
        )

  def session_metadata(self, sid):
    return json.loads(self.scalar("SELECT meta FROM sessions WHERE id=?", (sid,)) or "{}")

  def assign_project(self, sid, project):
    return bool(self.sql("UPDATE sessions SET project_id=? WHERE id=?", (project, sid)).rowcount)

  def put_checkpoint(self, checkpoint, run=None):
    if run is not None:
      checkpoint = checkpoint.for_run(run)
    rid, cid = parse_uri(checkpoint.uri)
    kind = cid.partition("/")[0]
    meta = checkpoint.meta
    stored = {k: v for k, v in meta.items() if k not in ("base", "project_id") or v is None}
    columns = dict(run_id=rid, kind=CHECKPOINT_KINDS.get(kind, kind), public=bool(meta.get("public")))
    columns.update(base=meta.get("base"), project_id=meta.get("project_id"), meta=json.dumps(stored))
    self.sql(
      """INSERT OR REPLACE INTO checkpoints(uri,run_id,kind,version,size,time,expires_at,owned,public,base_model,project_id,meta)
         VALUES(:uri,:run_id,:kind,:version,:size,:time,:expires_at,:owned,:public,:base,:project_id,:meta)""",
      vars(checkpoint) | columns,
    )
    return checkpoint.uri

  def _bind_weights(self, run, checkpoint):
    self.add_trainer(run, checkpoint.time, "saved")
    return self.put_checkpoint(checkpoint, run)

  def checkpoint_rows(self, run=None, *, now=None):
    where = " AND c.run_id=:run" if run is not None else ""
    order = "c.time,c.rowid" if run is not None else "c.time DESC,c.uri DESC"
    query = f"SELECT c.* FROM checkpoints c WHERE {VISIBLE_CHECKPOINT}{where} ORDER BY {order}"
    return self.sql(query, {"run": run, "now": time.time() if now is None else now})

  def _checkpoint(self, uri, operation, **params):
    parse_uri(uri)
    query = f"{operation} WHERE uri=:uri AND {VISIBLE_CHECKPOINT}"
    return self.sql(query, dict(params, uri=uri, now=time.time()))

  def get_checkpoint(self, uri):
    if r := self._checkpoint(uri, "SELECT * FROM checkpoints AS c").fetchone():
      return Checkpoint(uri, r.version, r.size, r.time, r.expires_at, bool(r.owned), r.metadata)

  def definition(self, checkpoint):
    rid, _ = parse_uri(checkpoint.uri)
    row = self.trainer(rid)
    return checkpoint.definition(row.model if row else None)

  def import_weights(self, uid, request, version, size):
    lora = request.get("lora_config") or {}
    rank = int(lora.get("rank", 16))
    run = Run(str(uuid.UUID(uid)), request["base_model"], rank, lora=lora)
    meta = {"optimizer": False, "flags": {k: bool(lora.get(k, True)) for k in LORA_TARGETS}}
    if project := request.get("destination_project_id"):
      meta["project_id"] = project
    c = Checkpoint(f"tinker://{run.id}/external_weights/uploaded", version, size, time.time(), meta=meta)
    with self:
      return self._bind_weights(run, c)

  def copy_weights(self, req, ttl):
    sid, seq = req.get("session_id"), req.get("model_seq_id")
    rid = f"{sid}-{seq}" if sid and seq is not None else str(uuid.uuid4())
    with self:
      if (src := self.get_checkpoint(req["source_path"])) is None:
        raise LookupError(f"no checkpoint {req['source_path']}")
      _, kind = parse_uri(src.uri)
      base, rank, lora = self.definition(src)
      run = Run(rid, base, rank or 0, sid or "", lora=lora)
      uri = f"tinker://{rid}/{kind.partition('/')[0]}/copy-{uuid.uuid4().hex[:8]}"
      project = req.get("destination_project_id")
      meta = src.meta | ({"project_id": project} if project else {})
      now = time.time()
      return self._bind_weights(run, Checkpoint(uri, src.version, src.size, now, now + ttl if ttl else None, meta=meta))

  def publish_checkpoint(self, uri, public):
    query = "UPDATE checkpoints AS c SET public=:flag,meta=json_set(meta,'$.public',json(:value))"
    return bool(self._checkpoint(uri, query, flag=public, value=json.dumps(bool(public))).rowcount)

  def set_checkpoint_ttl(self, uri, ttl):
    query = "UPDATE checkpoints AS c SET expires_at=:now+:ttl"
    return bool(self._checkpoint(uri, query, ttl=ttl or None).rowcount)

  def delete_checkpoint(self, uri):
    return bool(self._checkpoint(uri, "DELETE FROM checkpoints AS c").rowcount)

  def writing_draft(self, token):
    folder = self.drafts / token
    if folder.is_dir():
      try:
        with FileLock(folder / "lock", timeout=0):
          pass
      except Timeout:
        return True
    return False

  def expire_transfers(self, now):
    # SQLite's file is shared by all gateways. Its private draft directory has the same visibility.
    rows = self.sql(
      """DELETE FROM transfers WHERE expires<=? AND NOT
      iif(json_type(files)='object',writing_draft(token),0) RETURNING token,json_type(files)""",
      (now,),
    )
    for token, kind in rows:
      if kind == "object":
        shutil.rmtree(self.drafts / token, ignore_errors=True)

  def pin_transfer(self, token, version, expires, files=None):
    if expires:
      data = json.dumps(files) if files is not None else None
      self.sql("INSERT OR REPLACE INTO transfers VALUES (?,?,?,?)", (token, version, expires, data))
    else:
      self.sql("DELETE FROM transfers WHERE token=?", (token,))

  def record_stability(self, entries, expires, budget):
    start = end = self.scalar("SELECT start_byte+max(1,length) FROM stability ORDER BY start_byte DESC LIMIT 1") or 0
    for sid, pin in entries.items():
      ref, off, n = (pin, 0, len(pin)) if isinstance(pin, bytes) else pin
      start, end = end, end + max(1, n)
      self.sql("INSERT OR REPLACE INTO stability VALUES (?,?,?,?,?,?)", (sid, ref, off, n, expires, start))
    self.sql("DELETE FROM stability WHERE start_byte<?", (min(start, end - budget),))

  def read_stability(self, keys, now):
    rows = self.sql(
      "SELECT seq_id,ref,offset,length FROM stability WHERE seq_id IN (SELECT value FROM json_each(?)) AND expires>?",
      (json.dumps(list(keys)), now),
    )
    return {k: ref if isinstance(ref, bytes) else (ref, off, n) for k, ref, off, n in rows}

  def live_versions(self, sampler_versions):
    with self:
      # All durable roots are visible in the same transaction as the command payloads.
      roots = set(sampler_versions)
      query = """SELECT version FROM checkpoints
        UNION ALL SELECT snapshot FROM training_runs WHERE status='saved'
        UNION ALL SELECT ref FROM stability WHERE typeof(ref)='text' AND expires>:now
        UNION ALL SELECT version FROM transfers WHERE expires>:now OR (json_type(files)='object' AND writing_draft(token))"""
      roots.update(v for (v,) in self.sql(query, {"now": time.time()}))
      commands = self.sql(
        """SELECT version, snapshot, stab FROM commands
           WHERE version IS NOT NULL OR snapshot IS NOT NULL OR stab IS NOT NULL"""
      )
      for version, snapshot, pins in commands:
        roots.update((version, snapshot))
        if pins is not None:
          roots.update(ref[0] for ref in msgpack.decode(pins).values() if not isinstance(ref, bytes))
      return sorted({v.partition("@")[0] for v in roots if v})
