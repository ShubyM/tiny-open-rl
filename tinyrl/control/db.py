"""Shared SQLite ledger: durable training in main, ephemeral sampling in an attached memory database."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterable

import msgspec

from tinyrl.types import (
  COUNTERS,
  Checkpoint,
  Cmd,
  Op,
  Owner,
  Reply,
  RequestState,
  Role,
  Run,
  RunState,
  RunStatus,
  SavedSnap,
  StabSlice,
  parse_uri,
)

SCHEMA_VERSION, MAX_FENCED = 4, 1024
CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode

STATE_SQL = """
CREATE TABLE IF NOT EXISTS lane.training_runs (id TEXT PRIMARY KEY, session_id TEXT NOT NULL DEFAULT '', account TEXT NOT NULL DEFAULT '', base_model TEXT NOT NULL, rank INT NOT NULL, exclusive INT NOT NULL DEFAULT 0, gpus INT NOT NULL DEFAULT 1, lora TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'fresh', owner_wid TEXT, owner_node TEXT, owner_boot TEXT, snapshot TEXT, created REAL NOT NULL, deleted_at REAL NOT NULL DEFAULT 0, steps INT NOT NULL DEFAULT 0, failed INT NOT NULL DEFAULT 0, cmds INT NOT NULL DEFAULT 0, tokens INT NOT NULL DEFAULT 0, busy_ms INT NOT NULL DEFAULT 0, wait_ms INT NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS lane.commands (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, run_id TEXT NOT NULL, op TEXT NOT NULL, cost INT NOT NULL DEFAULT 1, uri TEXT, body BLOB NOT NULL, stab BLOB, owner_wid TEXT, owner_node TEXT, owner_boot TEXT, claimed_at REAL NOT NULL DEFAULT 0, gpus TEXT NOT NULL DEFAULT '', snapshot TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS lane.replies (id TEXT PRIMARY KEY, expires REAL, data BLOB);
CREATE TABLE IF NOT EXISTS lane.dedup (run_id TEXT, seq_id INT, req_id TEXT, expires REAL, PRIMARY KEY (run_id, seq_id));
"""

SCHEMA_SQL = STATE_SQL.replace("lane.", "main.") + """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, active INT NOT NULL, seen REAL NOT NULL, created REAL NOT NULL, project_id TEXT NOT NULL DEFAULT 'default', display_name TEXT, finish_reason TEXT, meta TEXT NOT NULL DEFAULT '{}', user_meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS checkpoints (uri TEXT PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL, version TEXT NOT NULL, size INT NOT NULL, time REAL NOT NULL, expires_at REAL, owned INT NOT NULL, public INT NOT NULL DEFAULT 0, base_model TEXT, project_id TEXT, meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS stability (seq_id TEXT PRIMARY KEY, ref TEXT NOT NULL, offset INT NOT NULL, length INT NOT NULL, expires REAL NOT NULL, start_byte INT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, service REAL NOT NULL DEFAULT 0, lag REAL NOT NULL DEFAULT 0, seen REAL NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS fenced (seq INTEGER PRIMARY KEY AUTOINCREMENT, boot_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS saved_reports (node_id TEXT NOT NULL, boot_id TEXT NOT NULL, report_id TEXT NOT NULL, PRIMARY KEY (boot_id, report_id));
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
"""

_RUN_COLS = "id, session_id, account, base_model, rank, exclusive, gpus, lora, status, owner_wid, owner_node, owner_boot, snapshot, created, deleted_at, steps, failed, cmds, tokens, busy_ms, wait_ms"
_CMD_COLS = "id, run_id, op, cost, uri, owner_wid, owner_node, owner_boot, claimed_at, gpus, snapshot, version"
_SESSION_COLS = "id, active, seen, created, project_id, display_name, finish_reason, meta, user_meta"


def schema(sample: bool) -> str:
  return "ephemeral" if sample else "main"


def memory_schema() -> str:
  return STATE_SQL.replace("lane.", "ephemeral.") + """
ALTER TABLE ephemeral.training_runs ADD COLUMN model_path TEXT;
ALTER TABLE ephemeral.training_runs ADD COLUMN train_run TEXT;
ALTER TABLE ephemeral.training_runs ADD COLUMN clients INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.commands ADD COLUMN attempt INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.commands ADD COLUMN cloned_sampler_id INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.commands ADD COLUMN claim_seq INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.replies ADD COLUMN size INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.replies ADD COLUMN was_read INT NOT NULL DEFAULT 0;
ALTER TABLE ephemeral.replies ADD COLUMN access INT NOT NULL DEFAULT 0;
CREATE INDEX ephemeral.run_session ON training_runs(session_id);
CREATE INDEX ephemeral.cmd_run_seq ON commands(run_id, seq);
CREATE INDEX ephemeral.cmd_owner ON commands(owner_node, owner_boot, owner_wid, claim_seq);
CREATE INDEX ephemeral.cmd_claim_seq ON commands(claim_seq);
CREATE INDEX ephemeral.reply_access ON replies(access);
CREATE INDEX ephemeral.reply_lru ON replies(was_read DESC, access);
CREATE INDEX ephemeral.reply_expiry ON replies(expires);
CREATE INDEX ephemeral.dedup_expiry ON dedup(expires);
CREATE TABLE ephemeral.bytes (queued INTEGER NOT NULL, replies INTEGER NOT NULL);
INSERT INTO ephemeral.bytes VALUES (0,0);
CREATE TRIGGER ephemeral.command_insert AFTER INSERT ON commands BEGIN UPDATE bytes SET queued=queued+length(NEW.body); END;
CREATE TRIGGER ephemeral.command_delete AFTER DELETE ON commands BEGIN UPDATE bytes SET queued=queued-length(OLD.body); END;
CREATE TRIGGER ephemeral.reply_insert AFTER INSERT ON replies BEGIN UPDATE bytes SET replies=replies+NEW.size; END;
CREATE TRIGGER ephemeral.reply_delete AFTER DELETE ON replies BEGIN UPDATE bytes SET replies=replies-OLD.size; END;
"""


def _user_metadata(meta: str, user_meta: str) -> dict | None:
  return {str(k): str(v) for k, v in (json.loads(user_meta or "{}") or json.loads(meta or "{}")).items()} or None


def _session_from_row(row: tuple) -> dict:
  keys = "session_id active seen created project_id display_name finish_reason metadata user_metadata".split()
  result = dict(zip(keys, row))
  result["active"] = bool(result["active"])
  result["project_id"] = result["project_id"] or "default"
  result["user_metadata"] = _user_metadata(result["metadata"], result["user_metadata"])
  result["metadata"] = json.loads(result["metadata"])
  return result


def _run_from_row(row: tuple) -> RunState:
  rid, sid, acct, base, rank, excl, gpus, lora_j, status, ow, on, ob, snap, created, del_at, *cnts = row[:21]
  model_path, parent, clients = row[21:] if len(row) > 21 else (None, None, 0)
  role = Role.SAMPLER if len(row) > 21 else Role.TRAINER
  run = Run(rid, base, rank, sid, model_path, json.loads(lora_j), bool(excl), role, parent, gpus, acct)
  owner = (ow, on, ob) if ow is not None else None
  return RunState(run, created, RunStatus(status), owner, snap, del_at, dict(zip(COUNTERS, cnts)), clients)


def _cmd_from_row(row: tuple) -> RequestState:
  cid, rid, op, cost, uri, ow, on, ob, at, gpus_s, snap, ver, attempt, clone, order, *payload = row
  body, stab = payload if payload else (b"", None)
  cmd = Cmd(rid, cid.partition("/")[2], Op(op), body, cost, decode(stab) if stab else None)
  owner = (ow, on, ob) if ow is not None else None
  gpus = tuple(int(x) for x in gpus_s.split(",") if x)
  return RequestState(cmd, uri, owner, at, gpus, snap, ver, attempt, clone, order)


def _ckpt_from_row(row: tuple) -> Checkpoint:
  uri, version, size, ts, expires_at, owned, public, meta_json = row
  meta = json.loads(meta_json)
  if public:
    meta["public"] = True
  elif "public" in meta:
    meta["public"] = False
  return Checkpoint(uri, version, size, ts, expires_at, bool(owned), meta)


def _owner_filter(node_id: str | None, boot_id: str | None, wid: str | None) -> tuple[str, tuple]:
  if node_id is None:
    return "owner_wid IS NOT NULL", ()
  where, params = "owner_node=? AND owner_boot=?", (node_id, boot_id)
  return (f"{where} AND owner_wid=?", (*params, wid)) if wid is not None else (where, params)


class DB:
  def __init__(self, path: str):
    if path != ":memory:":
      os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    self.conn = sqlite3.connect(path, isolation_level="IMMEDIATE")
    try:
      ver = self.one("PRAGMA user_version")[0]
      if ver > SCHEMA_VERSION:
        raise RuntimeError(f"database schema version {ver} is newer than supported {SCHEMA_VERSION}")
      if self.one("SELECT 1 FROM sqlite_master WHERE type='table' AND name='kv'") and self.one(
        "SELECT 1 FROM kv LIMIT 1"
      ):
        raise RuntimeError(f"database {path} uses legacy KV schema; delete or reset it before starting")
      for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000", "auto_vacuum=INCREMENTAL"):
        self.conn.execute(f"PRAGMA {pragma}")
      self.conn.executescript(f"BEGIN IMMEDIATE; {SCHEMA_SQL} PRAGMA user_version={SCHEMA_VERSION}; COMMIT;")
      self.conn.execute("PRAGMA temp_store=MEMORY")
      self.conn.execute("ATTACH DATABASE ':memory:' AS ephemeral")
      self.conn.executescript(memory_schema())
    except BaseException:
      self.conn.close()
      raise
    self.execute = self.conn.execute

  def close(self) -> None:
    self.conn.close()

  def __enter__(self):
    return self.conn.__enter__()

  def __exit__(self, *exc):
    return self.conn.__exit__(*exc)

  def one(self, sql: str, params: tuple = ()):
    return self.conn.execute(sql, params).fetchone()

  # --- sessions ---

  def save_session(
    self,
    sid: str,
    now: float,
    meta: dict | None = None,
    *,
    finish: bool = False,
    display_name: str | None = None,
    project_id: str | None = None,
    user_metadata: dict | None = None,
    finish_reason: str | None = None,
  ) -> None:
    row = self.one(
      "SELECT active, created, project_id, display_name, finish_reason, meta, user_meta FROM sessions WHERE id=?",
      (sid,),
    )
    if finish and (row is None or not row[0]):
      return
    vals = (
      sid,
      1,
      0.0 if finish else now,
      row[1] if row else round(now, 6),
      project_id or (row[2] if row else "default"),
      display_name if display_name is not None else (row[3] if row else None),
      finish_reason if finish_reason is not None else (row[4] if row else None),
      json.dumps(meta) if (not finish and meta) else (row[5] if row else "{}"),
      json.dumps(user_metadata) if user_metadata is not None else (row[6] if row else "{}"),
    )
    self.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?,?)", vals)

  def assign_session_project(self, sid: str, project_id: str, now: float) -> bool:
    return self.execute("UPDATE sessions SET project_id=?, seen=? WHERE id=?", (project_id, now, sid)).rowcount > 0

  def touch_session(self, sid: str, now: float) -> None:
    self.execute("UPDATE sessions SET seen=? WHERE id=?", (now, sid))

  def deactivate_session(self, sid: str) -> None:
    self.execute("UPDATE sessions SET active=0 WHERE id=?", (sid,))

  def expired_active_sessions(self, cutoff: float) -> list[str]:
    return [sid for (sid,) in self.execute("SELECT id FROM sessions WHERE active=1 AND seen<=?", (cutoff,)).fetchall()]

  def session_ids(self) -> set[str]:
    return {sid for (sid,) in self.execute("SELECT id FROM sessions")}

  def load_session(self, sid: str) -> dict | None:
    row = self.one(f"SELECT {_SESSION_COLS} FROM sessions WHERE id=?", (sid,))
    return _session_from_row(row) if row else None

  def list_sessions(self, limit: int = 20, offset: int = 0) -> list[str]:
    if limit <= 0:
      return []
    return [
      sid
      for (sid,) in self.execute(
        "SELECT id FROM sessions ORDER BY created DESC, id ASC LIMIT ? OFFSET ?", (limit, offset)
      )
    ]

  def all_sessions(self) -> dict[str, dict]:
    return {row[0]: _session_from_row(row) for row in self.execute(f"SELECT {_SESSION_COLS} FROM sessions")}

  def search_sessions(
    self,
    now: float,
    *,
    limit: int = 50,
    session_id: str | None = None,
    project_ids: list[str] | None = None,
    display_name: str | None = None,
    user_metadata: dict | None = None,
    status_types: set[str] | None = None,
    cursor: tuple[float, str] | None = None,
  ) -> tuple[list[dict], tuple[float, str] | None]:
    where: list[str] = []
    params: list = [now]
    if session_id:
      where.append("s.id = ?")
      params.append(session_id)
    if project_ids:
      where.append(f"s.project_id IN ({','.join('?' * len(project_ids))})")
      params.extend(project_ids)
    if display_name is not None:
      where.append("s.display_name = ?")
      params.append(display_name)
    if status_types is not None:
      actives = [1 for t in ("active",) if t in status_types] + [0 for t in ("client_finished",) if t in status_types]
      if not actives:
        return [], None
      where.append(f"s.active IN ({','.join('?' * len(actives))})")
      params.extend(actives)
    if cursor is not None:
      where.append("(s.created, s.id) < (?, ?)")
      params.extend(cursor)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    agg = "SELECT r.session_id AS sid, COUNT(*) AS cnt, COALESCE(SUM(c.size), 0) AS bytes FROM checkpoints c JOIN training_runs r ON c.run_id = r.id WHERE c.expires_at IS NULL OR c.expires_at > ? GROUP BY r.session_id"
    cols = ", ".join(f"s.{col}" for col in _SESSION_COLS.split(", "))
    sql = f"SELECT {cols}, COALESCE(agg.cnt, 0), COALESCE(agg.bytes, 0) FROM sessions s LEFT JOIN ({agg}) agg ON agg.sid = s.id {clause} ORDER BY s.created DESC, s.id DESC"
    if not user_metadata:
      sql += " LIMIT ?"
      params.append(limit + 1)
    matched: list[dict] = []
    for row in self.execute(sql, tuple(params)):
      sess = _session_from_row(row[:9])
      if user_metadata and any((sess["user_metadata"] or {}).get(k) != v for k, v in user_metadata.items()):
        continue
      matched.append(sess | {"checkpoints_count": row[9], "checkpoint_storage_bytes": row[10]})
      if len(matched) > limit:
        break
    page = matched[:limit]
    return page, ((page[-1]["created"], page[-1]["session_id"]) if len(matched) > limit else None)

  # --- custom losses ---

  def save_custom_loss(self, loss_id: str, session_id: str, spec: dict) -> None:
    self.execute("INSERT OR REPLACE INTO custom_losses VALUES (?,?,?)", (loss_id, session_id, encode(spec)))

  def get_custom_loss(self, loss_id: str) -> dict | None:
    row = self.one("SELECT data FROM custom_losses WHERE id=?", (loss_id,))
    return decode(row[0]) if row else None

  # --- training runs (single source of truth) ---

  def save_run(self, tr: RunState) -> None:
    r, ow = tr.run, tr.owner or (None, None, None)
    vals = (
      r.id,
      r.session,
      r.account,
      r.base,
      r.rank,
      int(r.exclusive),
      r.gpus,
      json.dumps(r.lora),
      str(tr.status),
      ow[0],
      ow[1],
      ow[2],
      tr.snapshot,
      tr.created,
      tr.deleted_at,
      *(tr.counters.get(k, 0) for k in COUNTERS),
    )
    sample = r.role == Role.SAMPLER
    cols = _RUN_COLS
    if sample:
      vals += (r.model_path, r.train_run, tr.clients)
      cols += ", model_path, train_run, clients"
    updates = ", ".join(f"{col}=excluded.{col}" for col in cols.split(", ")[1:])
    self.execute(
      f"INSERT INTO {schema(sample)}.training_runs ({cols}) VALUES ({','.join('?' * len(vals))}) ON CONFLICT(id) DO UPDATE SET {updates}",
      vals,
    )

  def get_run(self, run_id: str, *, sample: bool = False) -> RunState | None:
    cols = _RUN_COLS + (", model_path, train_run, clients" if sample else "")
    row = self.one(f"SELECT {cols} FROM {schema(sample)}.training_runs WHERE id=?", (run_id,))
    return _run_from_row(row) if row else None

  def state(self, run_id: str) -> RunState | None:
    return self.get_run(run_id, sample=True) or self.get_run(run_id)

  def list_runs(
    self, *, live_only: bool = False, session_id: str | None = None, sample: bool = False
  ) -> list[RunState]:
    where, params = [], []
    if live_only:
      where.append("status != 'deleted'")
    if session_id is not None:
      where.append("session_id = ?")
      params.append(session_id)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    cols = _RUN_COLS + (", model_path, train_run, clients" if sample else "")
    return [
      _run_from_row(r)
      for r in self.execute(f"SELECT {cols} FROM {schema(sample)}.training_runs {clause} ORDER BY id", tuple(params))
    ]

  def runs(self) -> dict[str, RunState]:
    return {r.run.id: r for r in self.list_runs(live_only=True) + self.list_runs(live_only=True, sample=True)}

  def join_sampler(self, run_id: str) -> int:
    row = self.execute(
      "UPDATE ephemeral.training_runs SET clients=clients+1 WHERE id=? RETURNING clients", (run_id,)
    ).fetchone()
    return row[0] if row else 1

  def owned_runs(self, node_id: str, boot_id: str, wid: str | None = None) -> list[RunState]:
    where, params = _owner_filter(node_id, boot_id, wid)
    return [_run_from_row(r) for r in self.execute(f"SELECT {_RUN_COLS} FROM training_runs WHERE {where}", params)]

  def live_boots(self) -> set[tuple[str, str]]:
    sql = "SELECT owner_node, owner_boot FROM training_runs WHERE status != 'deleted' AND owner_wid IS NOT NULL UNION SELECT owner_node, owner_boot FROM commands WHERE owner_wid IS NOT NULL UNION SELECT node_id, boot_id FROM saved_reports"
    return set(self.execute(sql))

  def clear_run_owner(self, run_id: str, *, lose: bool = True) -> None:
    sql = (
      "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status=CASE WHEN status='live' THEN 'lost' ELSE status END WHERE id=?"
      if lose
      else "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL WHERE id=?"
    )
    self.execute(sql, (run_id,))

  def clear_owners_on(self, node_id: str, boot_id: str, wid: str | None = None, *, lose: bool = True) -> None:
    where, params = _owner_filter(node_id, boot_id, wid)
    st_expr = "CASE WHEN status='live' THEN 'lost' ELSE status END" if lose else "status"
    sql = f"UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status={st_expr} WHERE {where}"
    self.execute(sql, params)

  def commit_snapshot(self, saved: SavedSnap, owner: Owner) -> bool:
    # An owner may detach and reattach to the same worker. Its old save must never commit twice.
    if not self.execute(
      "INSERT OR IGNORE INTO saved_reports VALUES (?,?,?)", (owner[1], owner[2], saved.ack_id)
    ).rowcount:
      return False
    if saved.version:
      sql = "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, snapshot=?, status='saved' WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=?"
      return self.execute(sql, (saved.version, saved.run_id, *owner)).rowcount > 0
    sql = "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status=CASE WHEN status='live' THEN 'lost' ELSE status END WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=?"
    return self.execute(sql, (saved.run_id, *owner)).rowcount > 0

  # --- commands ---

  def seen_request(self, run_id: str, seq_id: int, now: float, *, sample: bool = False) -> str | None:
    row = self.one(
      f"SELECT req_id FROM {schema(sample)}.dedup WHERE run_id=? AND seq_id=? AND expires>?", (run_id, seq_id, now)
    )
    return row[0] if row else None

  def insert_command(
    self,
    run_id: str,
    op: Op,
    body: bytes,
    cost: int,
    uri: str | None,
    seq_id: int | None,
    exp: float,
    refs: set[str] | None,
    now: float,
    *,
    sample: bool = False,
    version: str | None = None,
  ) -> str:
    db = schema(sample)
    stab = self.read_stability(refs, now) if refs else None
    cur = self.execute(
      f"INSERT INTO {db}.commands (id, run_id, op, cost, uri, body, stab, version) VALUES ('',?,?,?,?,?,?,?)",
      (run_id, str(op), cost, uri, body, encode(stab) if stab else None, version),
    )
    seq = cur.lastrowid
    req_id = f"{run_id}/{time.time_ns() // 1_000_000}-{seq}"
    self.execute(f"UPDATE {db}.commands SET id=? WHERE seq=?", (req_id, seq))
    if seq_id is not None:
      self.execute(f"INSERT OR REPLACE INTO {db}.dedup VALUES (?,?,?,?)", (run_id, seq_id, req_id, exp))
      if sample and seq_id >= 0:
        self.execute("UPDATE ephemeral.commands SET cloned_sampler_id=? WHERE seq=?", (seq_id // 1_000_000_000, seq))
    return req_id

  def queue_counts(self, *, sample: bool = False) -> dict[str, int]:
    return dict(self.execute(f"SELECT run_id, COUNT(*) FROM {schema(sample)}.commands GROUP BY run_id"))

  def _requests(
    self,
    where: str,
    params: tuple = (),
    *,
    sample: bool = False,
    hydrate: bool = False,
    order: str = "seq",
    limit: int = -1,
  ) -> list[RequestState]:
    extra = "attempt, cloned_sampler_id, claim_seq" if sample else "NULL, 0, 0"
    cols = f"{_CMD_COLS}, {extra}" + (", body, stab" if hydrate else "")
    sql = f"SELECT {cols} FROM {schema(sample)}.commands WHERE {where} ORDER BY {order} LIMIT ?"
    return [_cmd_from_row(row) for row in self.execute(sql, (*params, limit))]

  def run_commands(self, run_id: str | None = None, *, sample: bool = False) -> list[RequestState]:
    return self._requests("run_id=?", (run_id,), sample=sample) if run_id is not None else self._requests("1", sample=sample)

  def head_command(self, run_id: str) -> RequestState | None:
    rows = self._requests("run_id=?", (run_id,), limit=1)
    return rows[0] if rows else None

  def get_command(self, req_id: str, *, hydrate: bool = False, sample: bool = False) -> RequestState | None:
    rows = self._requests("id=?", (req_id,), sample=sample, hydrate=hydrate, limit=1)
    return rows[0] if rows else None

  def claimed_commands(
    self, node_id: str | None = None, boot_id: str | None = None, wid: str | None = None, *, sample: bool = False
  ) -> list[RequestState]:
    where, params = _owner_filter(node_id, boot_id, wid)
    return self._requests(where, params, sample=sample, order="claim_seq" if sample else "seq")

  def claim_command(
    self,
    req_id: str,
    run_id: str,
    owner: Owner,
    at: float,
    gpus: tuple[int, ...],
    snapshot: str | None,
    version: str | None,
    *,
    sample: bool = False,
  ) -> bool:
    db = schema(sample)
    extra = ", claim_seq=(SELECT COALESCE(MAX(claim_seq),0)+1 FROM ephemeral.commands)" if sample else ""
    cur = self.execute(
      f"UPDATE {db}.commands SET owner_wid=?, owner_node=?, owner_boot=?, claimed_at=?, gpus=?, snapshot=?, version=?{extra} WHERE id=? AND owner_wid IS NULL",
      (*owner, at, ",".join(map(str, gpus)), snapshot, version, req_id),
    )
    if cur.rowcount and not sample:
      self.execute("UPDATE training_runs SET owner_wid=?, owner_node=?, owner_boot=? WHERE id=?", (*owner, run_id))
    return bool(cur.rowcount)

  def reclaim_sample(self, request: RequestState) -> bool:
    return bool(
      self.execute(
        "UPDATE ephemeral.commands SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, claimed_at=0, gpus='', attempt=attempt+1 WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=? AND attempt=?",
        (request.cmd.request_id, *request.owner, request.attempt),
      ).rowcount
    )

  def remove_command(self, req_id: str | None, run_id: str, *, deleting: bool, sample: bool = False) -> None:
    db = schema(sample)
    if deleting:
      self.execute(f"DELETE FROM {db}.commands WHERE run_id=?", (run_id,))
      if sample:
        self.execute("DELETE FROM ephemeral.dedup WHERE run_id=?", (run_id,))
      else:
        self.execute("DELETE FROM checkpoints WHERE owned=1 AND run_id=?", (run_id,))
    elif req_id is not None:
      self.execute(f"DELETE FROM {db}.commands WHERE id=?", (req_id,))

  @property
  def sample_queue_bytes(self) -> int:
    return self.one("SELECT queued FROM ephemeral.bytes")[0]

  def trim_sample_replies(self, newest: str, budget: int) -> None:
    while self.one("SELECT replies FROM ephemeral.bytes")[0] > budget:
      victim = self.one(
        "SELECT id FROM ephemeral.replies WHERE id!=? AND size>0 ORDER BY was_read DESC, access LIMIT 1", (newest,)
      )
      if victim is None:
        break
      self.execute("DELETE FROM ephemeral.replies WHERE id=?", victim)

  def discard_sample_replies(self, ids: Iterable[str]) -> None:
    self.conn.executemany("DELETE FROM ephemeral.replies WHERE id=?", ((rid,) for rid in ids))

  def sample_heads(self, runs: Iterable[str], staged: set[str], allow_base: bool = True) -> dict[str, RequestState]:
    out = {}
    versions = json.dumps(sorted(staged))
    for rid in runs:
      rows = self._requests(
        "run_id=? AND owner_wid IS NULL AND ((? AND version IS NULL) OR version IN (SELECT value FROM json_each(?)))",
        (rid, allow_base, versions),
        sample=True,
        limit=1,
      )
      if rows:
        out[rid] = rows[0]
    return out

  def sample_batch(self, rid: str, version: str | None, limit: int) -> list[Cmd]:
    rows = self._requests("run_id=? AND owner_wid IS NULL AND version IS ?", (rid, version), sample=True, limit=limit)
    return [r.cmd for r in rows]

  def pending_sample(self, req_id: str, owner: Owner | None, attempt: int) -> tuple[RunState, RequestState] | None:
    ep = self.get_run(req_id.partition("/")[0], sample=True)
    item = self.get_command(req_id, sample=True)
    if ep is None or item is None or item.owner != owner or item.attempt != attempt:
      return None
    return ep, item

  def reclaim_samples(self, predicate: Callable[[RequestState], bool]) -> set[str]:
    with self:
      return {it.owner[1] for it in self.claimed_commands(sample=True) if predicate(it) and self.reclaim_sample(it)}

  def has_requests(self, run_id: str, *, sample: bool = False) -> bool:
    return self.one(f"SELECT 1 FROM {schema(sample)}.commands WHERE run_id=? LIMIT 1", (run_id,)) is not None

  def gc_samples(self, now: float, cutoff: float) -> None:
    for table in ("replies", "dedup"):
      self.execute(f"DELETE FROM ephemeral.{table} WHERE expires<=?", (now,))
    self.execute(
      "DELETE FROM ephemeral.training_runs WHERE status='deleted' AND deleted_at<=? AND session_id NOT IN (SELECT id FROM main.sessions)",
      (cutoff,),
    )

  def live_command_versions(self) -> set[str]:
    vers: set[str] = set()
    for snap, ver, stab in self.execute("SELECT snapshot, version, stab FROM commands"):
      if snap:
        vers.add(snap)
      if ver:
        vers.add(ver)
      if stab:
        vers.update(ref for ref, _, _ in decode(stab).values())
    for (snap,) in self.execute(
      "SELECT snapshot FROM training_runs WHERE status != 'deleted' AND snapshot IS NOT NULL"
    ):
      vers.add(snap)
    vers.update(v for (v,) in self.execute("SELECT DISTINCT version FROM ephemeral.commands WHERE version IS NOT NULL"))
    return vers

  # --- accounts ---

  def load_accounts(self) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    service, lag, seen, weights = {}, {}, {}, {}
    for a, svc, lg, sn, wt in self.execute("SELECT id, service, lag, seen, weight FROM accounts"):
      if svc:
        service[a] = svc
      if lg:
        lag[a] = lg
      if sn:
        seen[a] = sn
      if wt != 1.0:
        weights[a] = wt
    return service, lag, seen, weights

  def add_service(self, account: str, delta_ms: float) -> None:
    self.execute(
      "INSERT INTO accounts (id, service) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET service = service + excluded.service",
      (account, delta_ms),
    )

  def save_accounts(
    self, service: dict[str, float], lag: dict[str, float], seen: dict[str, float], weights: dict[str, float]
  ) -> None:
    for a in service.keys() | lag.keys() | seen.keys() | weights.keys():
      vals = (a, service.get(a, 0.0), lag.get(a, 0.0), seen.get(a, 0.0), weights.get(a, 1.0))
      self.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?,?,?)", vals)

  # --- replies, checkpoints, fencing, stability, gc ---

  def save_reply(self, req_id: str, reply: Reply, expires: float, *, sample: bool = False) -> None:
    if sample:
      self.execute(
        "INSERT INTO ephemeral.replies (id,expires,data,size,access) VALUES (?,?,?,?,(SELECT COALESCE(MAX(access),0)+1 FROM ephemeral.replies))",
        (req_id, expires, encode(reply), len(reply.body)),
      )
    else:
      self.execute("INSERT OR REPLACE INTO replies VALUES (?,?,?)", (req_id, expires, encode(reply)))

  def read_reply(self, req_id: str, now: float, read_ttl: float, *, sample: bool = False) -> Reply | None:
    table = f"{schema(sample)}.replies"
    row = self.one(f"SELECT expires, data FROM {table} WHERE id=?", (req_id,))
    if row is None or row[0] <= now:
      return None
    extra = ", was_read=1, access=(SELECT COALESCE(MAX(access),0)+1 FROM ephemeral.replies)" if sample else ""
    self.execute(f"UPDATE {table} SET expires=?{extra} WHERE id=?", (min(row[0], now + read_ttl), req_id))
    return decode(row[1], type=Reply)

  def save_checkpoint(self, c: Checkpoint) -> None:
    run_id, cid = parse_uri(c.uri)
    prefix = cid.split("/", 1)[0]
    vals = (
      c.uri,
      run_id,
      CHECKPOINT_KINDS.get(prefix, prefix),
      c.version,
      c.size,
      round(c.time or time.time(), 6),
      c.expires_at,
      int(c.owned),
      int(bool(c.meta.get("public", False))),
      c.meta.get("base"),
      c.meta.get("project_id"),
      json.dumps(c.meta),
    )
    self.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", vals)

  def update_checkpoint(self, uri: str, now: float, **changes) -> bool:
    parse_uri(uri)
    if not changes or changes.keys() - {"expires_at", "public"}:
      raise ValueError("only checkpoint expiry and publication can be changed")
    fields = ", ".join(f"{key}=?" for key in changes)
    sql = f"UPDATE checkpoints SET {fields} WHERE uri=? AND (expires_at IS NULL OR expires_at>?)"
    return self.execute(sql, (*changes.values(), uri, now)).rowcount > 0

  def delete_checkpoint(self, uri: str, now: float) -> bool:
    parse_uri(uri)
    return (
      self.execute("DELETE FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (uri, now)).rowcount
      > 0
    )

  def get_checkpoint(self, uri: str, now: float) -> Checkpoint | None:
    parse_uri(uri)
    row = self.one(
      "SELECT uri, version, size, time, expires_at, owned, public, meta FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)",
      (uri, now),
    )
    return _ckpt_from_row(row) if row else None

  def list_checkpoints(self, now: float, run: str | None = None) -> list[Checkpoint]:
    cols = "uri, version, size, time, expires_at, owned, public, meta"
    if run is None:
      rows = self.execute(
        f"SELECT {cols} FROM checkpoints WHERE expires_at IS NULL OR expires_at>? ORDER BY time DESC", (now,)
      )
    else:
      rows = self.execute(
        f"SELECT {cols} FROM checkpoints WHERE run_id=? AND (expires_at IS NULL OR expires_at>?) ORDER BY time ASC",
        (run, now),
      )
    return [_ckpt_from_row(row) for row in rows]

  def search_checkpoints(
    self,
    now: float,
    *,
    limit: int = 50,
    project_ids: list[str] | None = None,
    checkpoint_type: str | None = None,
    base_models: list[str] | None = None,
    user_metadata: dict | None = None,
    cursor: tuple[float, str] | None = None,
  ) -> tuple[list[Checkpoint], tuple[float, str] | None]:
    where, params = ["(c.expires_at IS NULL OR c.expires_at > ?)"], [now]
    if checkpoint_type:
      where.append("c.kind = ?")
      params.append(checkpoint_type)
    if base_models:
      where.append(f"c.base_model IN ({','.join('?' * len(base_models))})")
      params.extend(base_models)
    if project_ids:
      where.append(
        f"COALESCE(NULLIF(c.project_id, ''), NULLIF(s.project_id, ''), 'default') IN ({','.join('?' * len(project_ids))})"
      )
      params.extend(project_ids)
    if cursor is not None:
      where.append("(c.time, c.uri) < (?, ?)")
      params.extend(cursor)
    sql = f"SELECT c.uri, c.version, c.size, c.time, c.expires_at, c.owned, c.public, c.meta, s.meta, s.user_meta FROM checkpoints c LEFT JOIN training_runs r ON c.run_id = r.id LEFT JOIN sessions s ON r.session_id = s.id WHERE {' AND '.join(where)} ORDER BY c.time DESC, c.uri DESC"
    if not user_metadata:
      sql += " LIMIT ?"
      params.append(limit + 1)
    matched: list[Checkpoint] = []
    for row in self.execute(sql, tuple(params)):
      ckpt = _ckpt_from_row(row[:8])
      if user_metadata:
        umeta = ckpt.meta.get("user_metadata") or _user_metadata(row[8], row[9]) or {}
        if any(umeta.get(k) != v for k, v in user_metadata.items()):
          continue
      matched.append(ckpt)
      if len(matched) > limit:
        break
    page = matched[:limit]
    return page, ((page[-1].time, page[-1].uri) if len(matched) > limit else None)

  def add_fenced(self, boot_id: str) -> None:
    self.execute("INSERT OR IGNORE INTO fenced (boot_id) VALUES (?)", (boot_id,))
    self.execute("DELETE FROM saved_reports WHERE boot_id=?", (boot_id,))
    self.execute("DELETE FROM fenced WHERE seq <= (SELECT COALESCE(MAX(seq), 0) - ? FROM fenced)", (MAX_FENCED,))

  def is_fenced(self, boot_id: str) -> bool:
    return self.one("SELECT 1 FROM fenced WHERE boot_id=?", (boot_id,)) is not None

  def record_stability(self, slices: dict[str, StabSlice], expires: float, budget: int) -> None:
    if not slices:
      return
    row = self.one("SELECT start_byte + MAX(1, length) FROM stability ORDER BY start_byte DESC LIMIT 1")
    start = end = row[0] if row else 0
    for sid, (ref, off, ln) in slices.items():
      start, end = end, end + max(1, ln)
      self.execute("INSERT OR REPLACE INTO stability VALUES (?,?,?,?,?,?)", (sid, ref, off, ln, expires, start))
    self.execute("DELETE FROM stability WHERE start_byte < ?", (min(start, end - budget),))

  def read_stability(self, seq_ids: set[str], now: float) -> dict[str, StabSlice]:
    sql = "SELECT ref, offset, length FROM stability WHERE seq_id=? AND expires>?"
    return {s: r for s in seq_ids if (r := self.one(sql, (s, now))) is not None}

  def active_stability_refs(self, now: float) -> set[str]:
    return {r for (r,) in self.execute("SELECT DISTINCT ref FROM stability WHERE expires>?", (now,))}

  def gc(self, now: float, session_ttl: float) -> None:
    for table in ("replies", "dedup", "stability"):
      self.execute(f"DELETE FROM {table} WHERE expires<=?", (now,))
    self.execute("DELETE FROM checkpoints WHERE expires_at IS NOT NULL AND expires_at<=?", (now,))
    stale = now - session_ttl
    self.execute("DELETE FROM sessions WHERE active=0 AND seen<=?", (stale,))
    self.execute(
      "DELETE FROM training_runs WHERE deleted_at>0 AND deleted_at<=? AND id NOT IN (SELECT run_id FROM commands)",
      (stale,),
    )

  def vacuum(self, pages: int = 256) -> None:
    self.execute(f"PRAGMA incremental_vacuum({int(pages)})")
