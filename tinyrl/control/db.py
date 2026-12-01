"""SQLite schema, transactions and persistent training state."""

import json
import shutil
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path

import msgspec
from filelock import FileLock, Timeout

from tinyrl.control import upgrade
from tinyrl.control.queries import VISIBLE_CHECKPOINT, read_snapshot, register_search_functions
from tinyrl.types import LORA_TARGETS, Checkpoint, FencedError, Reply, Run, parse_uri

CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
COUNTERS = ("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms")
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
"""


def checkpoint_from_row(row):
  meta = json.loads(row.meta)
  if row.public or "public" in meta:
    meta["public"] = bool(row.public)
  if row.base_model is not None:
    meta["base"] = row.base_model
  if row.project_id is not None:
    meta["project_id"] = row.project_id
  return Checkpoint(row.uri, row.version, row.size, row.time, row.expires_at, bool(row.owned), meta)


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

  @property
  def model(self):
    return Run(
      self.id,
      self.base_model,
      self.rank,
      self.session_id,
      lora=json.loads(self.lora),
      exclusive=bool(self.exclusive),
      gpus=self.gpus,
      account=self.account,
    )

  @property
  def counters(self):
    return {k: self[k] for k in COUNTERS}


class DB(sqlite3.Connection):
  sql, many = sqlite3.Connection.execute, sqlite3.Connection.executemany

  def __init__(self, path):
    if path != ":memory:":
      Path(path).absolute().parent.mkdir(parents=True, exist_ok=True)
    self.drafts = (
      Path(tempfile.gettempdir()) if path == ":memory:" else Path(path).resolve().parent
    ) / ".tinyrl-uploads"
    super().__init__(path, isolation_level=None)
    self.row_factory, self.depth, self.node_epoch = Record, 0, None
    try:
      upgrade.schema_version(self)
      register_search_functions(self)
      self.create_function("writing_draft", 1, self.writing_draft)
      self.sql("PRAGMA busy_timeout=5000")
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
        if (prev := upgrade.schema_version(self)) != upgrade.SCHEMA_VERSION:
          for stmt in SCHEMA.strip().rstrip(";").split(";"):
            self.sql(stmt)
          self.sql("ALTER TABLE training_runs ADD COLUMN fair_ms REAL")
          self.sql("ALTER TABLE training_runs ADD COLUMN revision TEXT")
          self.sql(
            "INSERT OR IGNORE INTO live_nodes SELECT owner_node,owner_boot FROM training_runs WHERE owner_node IS NOT NULL UNION SELECT owner_node,owner_boot FROM commands WHERE owner_node IS NOT NULL"
          )
          if prev <= 3:
            for (raw,) in self.sql("SELECT data FROM replies"):
              msgspec.msgpack.decode(raw, type=Reply)
            self.sql("UPDATE training_runs SET owner_wid=NULL,owner_node=NULL,owner_boot=NULL WHERE status!='live'")
            self.sql("UPDATE training_runs SET status='lost' WHERE status='live' AND owner_wid IS NULL")
          self.sql(f"PRAGMA user_version={upgrade.SCHEMA_VERSION}")
        self.sql(
          "CREATE TABLE IF NOT EXISTS transfers(token TEXT PRIMARY KEY, version TEXT NOT NULL, expires REAL NOT NULL, files TEXT)"
        )
        self.sql("CREATE INDEX IF NOT EXISTS transfer_expiry ON transfers(expires)")
      self.sql(
        "CREATE INDEX IF NOT EXISTS unsettled_accounts ON accounts(id) WHERE lag!=0 OR service!=seen OR weight!=1"
      )
      self.sql("CREATE INDEX IF NOT EXISTS resident_trainers ON training_runs(id) WHERE owner_wid IS NOT NULL")
      self.sql("CREATE INDEX IF NOT EXISTS active_commands ON commands(claimed_at,seq) WHERE owner_wid IS NOT NULL")
      self.sql("""CREATE TEMP VIEW trainers AS SELECT r.*,0 AS sample,
        (SELECT count(*) FROM commands c WHERE c.run_id=r.id) AS depth FROM training_runs r""")
    except BaseException:
      self.close()
      raise

  def one(self, query, args=()):
    return self.sql(query, args).fetchone()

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

  def add_trainer(self, run, created=None, status="fresh"):
    fields = vars(run) | {"created": created or time.time(), "status": status, "lora": json.dumps(run.lora)}
    self.sql(
      """INSERT OR IGNORE INTO training_runs(id,base_model,rank,session_id,lora,exclusive,gpus,account,created,status)
      VALUES(:id,:base,:rank,:session,:lora,:exclusive,:gpus,:account,:created,:status)""",
      fields,
    )

  def heartbeat_session(self, sid, metadata=None, *, project_id=None, display_name=None, user_metadata=None):
    now = time.time()
    self.sql(
      """INSERT INTO sessions(id,active,seen,created,project_id,display_name,meta,user_meta)
      VALUES(:sid,1,:seen,:created,coalesce(:project,'default'),:name,coalesce(:tags,'{}'),coalesce(:user,'{}'))
      ON CONFLICT(id) DO UPDATE SET active=1,seen=:seen,finish_reason=NULL,project_id=coalesce(:project,project_id),
      display_name=coalesce(:name,display_name),meta=coalesce(:tags,meta),user_meta=coalesce(:user,user_meta)""",
      dict(
        sid=sid,
        seen=now,
        created=round(now, 6),
        project=project_id,
        name=display_name,
        tags=json.dumps(metadata) if metadata else None,
        user=json.dumps(user_metadata) if user_metadata is not None else None,
      ),
    )

  def finish_session(self, sid, reason):
    self.sql("UPDATE sessions SET seen=0,finish_reason=? WHERE id=? AND active", (reason or "success", sid))

  def session_ids(self, limit, offset):
    return [
      sid
      for (sid,) in self.sql(
        "SELECT id FROM sessions ORDER BY created DESC,id LIMIT ? OFFSET ?", (max(0, limit), max(0, offset))
      )
    ]

  def get_session(self, sid, sampler_ids):
    with read_snapshot(self):
      if row := self.one("SELECT * FROM sessions WHERE id=?", (sid,)):
        trainers = [
          run_id for (run_id,) in self.sql("SELECT id FROM training_runs WHERE session_id=? ORDER BY id", (sid,))
        ]
        samplers = sorted(sampler_ids)
        return {k: row[k] for k in ("created", "seen", "project_id", "display_name", "finish_reason")} | dict(
          active=bool(row.active),
          session_id=sid,
          metadata=json.loads(row.meta),
          user_metadata=json.loads(row.user_meta),
          live=time.time() - row.seen < 30,
          runs=sorted(trainers + samplers),
          training_run_ids=trainers,
          sampler_ids=samplers,
        )

  def session_metadata(self, sid):
    return json.loads(r[0]) if (r := self.one("SELECT meta FROM sessions WHERE id=?", (sid,))) else {}

  def assign_project(self, sid, project):
    return bool(self.sql("UPDATE sessions SET seen=?,project_id=? WHERE id=?", (time.time(), project, sid)).rowcount)

  def put_checkpoint(self, checkpoint, run=None):
    if run is not None:
      checkpoint = checkpoint.for_run(run)
    rid, cid = parse_uri(checkpoint.uri)
    kind = cid.partition("/")[0]
    meta = checkpoint.meta
    fields = dict(
      run_id=rid,
      kind=CHECKPOINT_KINDS.get(kind, kind),
      public=bool(meta.get("public")),
      base=meta.get("base"),
      project=meta.get("project_id"),
      meta=json.dumps({k: v for k, v in meta.items() if k not in ("base", "project_id") or v is None}),
    )
    self.sql(
      """INSERT OR REPLACE INTO checkpoints(uri,run_id,kind,version,size,time,expires_at,owned,public,base_model,project_id,meta)
         VALUES(:uri,:run_id,:kind,:version,:size,:time,:expires_at,:owned,:public,:base,:project,:meta)""",
      vars(checkpoint) | fields,
    )
    return checkpoint.uri

  def _bind_weights(self, run, checkpoint):
    self.add_trainer(run, checkpoint.time, "saved")
    return self.put_checkpoint(checkpoint, run)

  def checkpoint_rows(self, run=None, *, now=None):
    where = " AND c.run_id=:run" if run is not None else ""
    order = "c.time,c.rowid" if run is not None else "c.time DESC,c.uri DESC"
    return self.sql(
      f"SELECT c.* FROM checkpoints c WHERE {VISIBLE_CHECKPOINT}{where} ORDER BY {order}",
      {"run": run, "now": time.time() if now is None else now},
    )

  def get_checkpoint(self, uri):
    parse_uri(uri)
    if r := self.one(
      "SELECT * FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (uri, time.time())
    ):
      return checkpoint_from_row(r)

  def definition(self, checkpoint):
    rid, _ = parse_uri(checkpoint.uri)
    row = self.one("SELECT * FROM training_runs WHERE id=?", (rid,))
    return checkpoint.definition(row.model if row else None)

  def import_weights(self, uid, request, version, size):
    lora = request.get("lora_config") or {}
    rank = int(lora.get("rank", 16))
    run = Run(str(uuid.UUID(uid)), request["base_model"], rank, lora=lora)
    meta = {
      "optimizer": False,
      "flags": {k: bool(lora.get(k, True)) for k in LORA_TARGETS},
    }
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

  def _edit_checkpoint(self, uri, operation, values=()):
    parse_uri(uri)
    return (
      self.sql(
        operation + " WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (*values, uri, time.time())
      ).rowcount
      > 0
    )

  def publish_checkpoint(self, uri, public):
    return self._edit_checkpoint(
      uri,
      "UPDATE checkpoints SET public=?,meta=json_set(meta,'$.public',json(?))",
      (public, "true" if public else "false"),
    )

  def set_checkpoint_ttl(self, uri, ttl):
    return self._edit_checkpoint(uri, "UPDATE checkpoints SET expires_at=?", (time.time() + ttl if ttl else None,))

  def delete_checkpoint(self, uri):
    return self._edit_checkpoint(uri, "DELETE FROM checkpoints")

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
      self.sql(
        "INSERT OR REPLACE INTO transfers VALUES (?,?,?,?)",
        (token, version, expires, json.dumps(files) if files is not None else None),
      )
    else:
      self.sql("DELETE FROM transfers WHERE token=?", (token,))

  def record_stability(self, entries, expires, budget):
    last = self.one("SELECT start_byte+max(1,length) FROM stability ORDER BY start_byte DESC LIMIT 1")
    start = end = last[0] if last else 0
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
      roots = {v for v in sampler_versions if v}
      now = time.time()

      def include_versions(query, *params):
        roots.update(version for (version,) in self.sql(query, params) if version)

      include_versions("SELECT version FROM checkpoints")
      include_versions("SELECT snapshot FROM training_runs WHERE status='saved'")
      include_versions("SELECT ref FROM stability WHERE typeof(ref)='text' AND expires>?", now)
      include_versions(
        "SELECT version FROM transfers WHERE expires>? OR (json_type(files)='object' AND writing_draft(token))", now
      )

      commands = self.sql(
        """SELECT version, snapshot, stab FROM commands
           WHERE version IS NOT NULL OR snapshot IS NOT NULL OR stab IS NOT NULL"""
      )
      for version, snapshot, pins in commands:
        if version:
          roots.add(version)
        if snapshot:
          roots.add(snapshot)
        if pins is not None:
          roots.update(ref[0] for ref in msgspec.msgpack.decode(pins).values() if not isinstance(ref, bytes))
      return sorted({v.partition("@")[0] for v in roots})
