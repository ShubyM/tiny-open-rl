"""Durable SQLite WAL store: the sole owner of durable state and the only module in tinyrl that speaks SQL."""

from __future__ import annotations

import json
import os
import sqlite3
import time

import msgspec

from tinyrl.types import (
  COUNTERS,
  Checkpoint,
  Cmd,
  Op,
  Owner,
  Reply,
  Role,
  Run,
  RunStatus,
  StabSlice,
  TrainCmd,
  TrainingRun,
  parse_uri,
)

SCHEMA_VERSION, MAX_FENCED = 3, 1024
CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode

SCHEMA_SQL = """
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
"""

_RUN_COLS = "id, session_id, account, base_model, rank, exclusive, gpus, lora, status, owner_wid, owner_node, owner_boot, snapshot, created, deleted_at, steps, failed, cmds, tokens, busy_ms, wait_ms"
_CMD_COLS = (
  "seq, id, run_id, op, cost, uri, stab, owner_wid, owner_node, owner_boot, claimed_at, gpus, snapshot, version"
)


def _run_from_row(row: tuple) -> TrainingRun:
  rid, sid, acct, base, rank, excl, gpus, lora_j, status, ow, on, ob, snap, created, del_at, *cnts = row
  run = Run(rid, base, rank, sid, None, json.loads(lora_j), bool(excl), Role.TRAINER, None, gpus, acct)
  owner = (ow, on, ob) if ow is not None else None
  return TrainingRun(run, created, RunStatus(status), owner, snap, del_at, dict(zip(COUNTERS, cnts)))


def _cmd_from_row(row: tuple, body: bytes | None = None) -> TrainCmd:
  seq, cid, rid, op, cost, uri, stab, ow, on, ob, at, gpus_s, snap, ver = row
  stab_dict = decode(stab) if stab else None
  s_vers = tuple(sorted({ref for ref, _, _ in stab_dict.values()})) if stab_dict else ()
  cmd = Cmd(rid, cid.partition("/")[2], Op(op), body or b"", cost, stab_dict if body is not None else None)
  owner = (ow, on, ob) if ow is not None else None
  gpus = tuple(int(x) for x in gpus_s.split(",") if x)
  return TrainCmd(seq, cmd, uri, s_vers, owner, at, gpus, snap, ver)


def _ckpt_from_row(row: tuple) -> Checkpoint:
  uri, version, size, ts, expires_at, owned, public, meta_json = row
  meta = json.loads(meta_json)
  if public:
    meta["public"] = True
  elif "public" in meta:
    meta["public"] = False
  return Checkpoint(uri, version, size, ts, expires_at, bool(owned), meta)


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
    row = self.one(
      "SELECT active, seen, created, project_id, display_name, finish_reason, meta, user_meta FROM sessions WHERE id=?",
      (sid,),
    )
    if row is None:
      return None
    active, seen, created, proj, dname, reason, meta_j, umeta_j = row
    meta, umeta = json.loads(meta_j), json.loads(umeta_j)
    return {
      "session_id": sid,
      "active": bool(active),
      "seen": seen,
      "created": created,
      "project_id": proj or "default",
      "display_name": dname,
      "finish_reason": reason,
      "metadata": meta,
      "user_metadata": {str(k): str(v) for k, v in (umeta or meta).items()} or None,
    }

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
    out: dict[str, dict] = {}
    for sid, proj, meta_j, umeta_j in self.execute("SELECT id, project_id, meta, user_meta FROM sessions"):
      meta, umeta = json.loads(meta_j), json.loads(umeta_j)
      out[sid] = {
        "project_id": proj or "default",
        "user_metadata": {str(k): str(v) for k, v in (umeta or meta).items()} or None,
      }
    return out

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
      where.append("(s.created < ? OR (s.created = ? AND s.id < ?))")
      params.extend((cursor[0], cursor[0], cursor[1]))
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    agg = "SELECT r.session_id AS sid, COUNT(*) AS cnt, COALESCE(SUM(c.size), 0) AS bytes FROM checkpoints c JOIN training_runs r ON c.run_id = r.id WHERE c.expires_at IS NULL OR c.expires_at > ? GROUP BY r.session_id"
    sql = f"SELECT s.id, s.created, s.project_id, s.active, s.finish_reason, s.display_name, s.meta, s.user_meta, COALESCE(agg.cnt, 0), COALESCE(agg.bytes, 0) FROM sessions s LEFT JOIN ({agg}) agg ON agg.sid = s.id {clause} ORDER BY s.created DESC, s.id DESC"
    if not user_metadata:
      sql += " LIMIT ?"
      params.append(limit + 1)
    matched: list[dict] = []
    for sid, created, proj, active, reason, dname, meta_j, umeta_j, cnt, nbytes in self.execute(sql, tuple(params)):
      meta, umeta = json.loads(meta_j), json.loads(umeta_j)
      eff_umeta = {str(k): str(v) for k, v in (umeta or meta).items()} or None
      if user_metadata and any((eff_umeta or {}).get(k) != v for k, v in user_metadata.items()):
        continue
      matched.append(
        {
          "session_id": sid,
          "created": created,
          "project_id": proj or "default",
          "active": bool(active),
          "finish_reason": reason,
          "display_name": dname,
          "user_metadata": eff_umeta,
          "checkpoints_count": cnt,
          "checkpoint_storage_bytes": nbytes,
        }
      )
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

  def insert_run(self, tr: TrainingRun) -> None:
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
    self.execute(f"INSERT OR REPLACE INTO training_runs VALUES ({','.join('?' * 21)})", vals)

  def get_run(self, run_id: str) -> TrainingRun | None:
    row = self.one(f"SELECT {_RUN_COLS} FROM training_runs WHERE id=?", (run_id,))
    return _run_from_row(row) if row else None

  def list_runs(self, *, live_only: bool = False, session_id: str | None = None) -> list[TrainingRun]:
    where, params = [], []
    if live_only:
      where.append("status != 'deleted'")
    if session_id is not None:
      where.append("session_id = ?")
      params.append(session_id)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    return [
      _run_from_row(r)
      for r in self.execute(f"SELECT {_RUN_COLS} FROM training_runs {clause} ORDER BY id", tuple(params))
    ]

  def owned_runs(self, node_id: str, boot_id: str, wid: str | None = None) -> list[TrainingRun]:
    if wid is None:
      rows = self.execute(
        f"SELECT {_RUN_COLS} FROM training_runs WHERE owner_node=? AND owner_boot=?", (node_id, boot_id)
      )
    else:
      rows = self.execute(
        f"SELECT {_RUN_COLS} FROM training_runs WHERE owner_node=? AND owner_boot=? AND owner_wid=?",
        (node_id, boot_id, wid),
      )
    return [_run_from_row(r) for r in rows]

  def live_owners(self) -> set[Owner]:
    sql = "SELECT DISTINCT owner_wid, owner_node, owner_boot FROM training_runs WHERE status != 'deleted' AND owner_wid IS NOT NULL"
    return {(w, n, b) for w, n, b in self.execute(sql)}

  def update_run_state(
    self,
    run_id: str,
    *,
    status: RunStatus,
    owner: Owner | None,
    snapshot: str | None,
    deleted_at: float,
    counters: dict[str, int],
  ) -> None:
    ow = owner or (None, None, None)
    sql = "UPDATE training_runs SET status=?, owner_wid=?, owner_node=?, owner_boot=?, snapshot=?, deleted_at=?, steps=?, failed=?, cmds=?, tokens=?, busy_ms=?, wait_ms=? WHERE id=?"
    self.execute(
      sql, (str(status), ow[0], ow[1], ow[2], snapshot, deleted_at, *(counters[k] for k in COUNTERS), run_id)
    )

  def clear_run_owner(self, run_id: str, *, lose: bool = True) -> None:
    sql = (
      "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status=CASE WHEN status='live' THEN 'lost' ELSE status END WHERE id=?"
      if lose
      else "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL WHERE id=?"
    )
    self.execute(sql, (run_id,))

  def clear_owners_on(self, node_id: str, boot_id: str, wid: str | None = None, *, lose: bool = True) -> None:
    st_expr = "CASE WHEN status='live' THEN 'lost' ELSE status END" if lose else "status"
    if wid is None:
      sql = f"UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status={st_expr} WHERE owner_node=? AND owner_boot=?"
      self.execute(sql, (node_id, boot_id))
    else:
      sql = f"UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status={st_expr} WHERE owner_node=? AND owner_boot=? AND owner_wid=?"
      self.execute(sql, (node_id, boot_id, wid))

  def commit_snapshot(self, run_id: str, owner: Owner, version: str | None) -> bool:
    if version:
      sql = "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, snapshot=?, status='saved' WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=?"
      return self.execute(sql, (version, run_id, *owner)).rowcount > 0
    sql = "UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, status=CASE WHEN status='live' THEN 'lost' ELSE status END WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=?"
    return self.execute(sql, (run_id, *owner)).rowcount > 0

  # --- commands ---

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    row = self.one("SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (run_id, seq_id, now))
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
  ) -> str:
    stab = self.read_stability(refs, now) if refs else None
    cur = self.execute(
      "INSERT INTO commands (id, run_id, op, cost, uri, body, stab) VALUES ('',?,?,?,?,?,?)",
      (run_id, str(op), cost, uri, body, encode(stab) if stab else None),
    )
    seq = cur.lastrowid
    req_id = f"{run_id}/{time.time_ns() // 1_000_000}-{seq}"
    self.execute("UPDATE commands SET id=? WHERE seq=?", (req_id, seq))
    if seq_id is not None:
      self.execute("INSERT OR REPLACE INTO dedup VALUES (?,?,?,?)", (run_id, seq_id, req_id, exp))
    return req_id

  def queue_counts(self) -> dict[str, int]:
    return dict(self.execute("SELECT run_id, COUNT(*) FROM commands GROUP BY run_id"))

  def run_commands(self, run_id: str) -> list[TrainCmd]:
    return [
      _cmd_from_row(r) for r in self.execute(f"SELECT {_CMD_COLS} FROM commands WHERE run_id=? ORDER BY seq", (run_id,))
    ]

  def head_command(self, run_id: str) -> TrainCmd | None:
    row = self.one(f"SELECT {_CMD_COLS} FROM commands WHERE run_id=? ORDER BY seq LIMIT 1", (run_id,))
    return _cmd_from_row(row) if row else None

  def get_command(self, req_id: str) -> TrainCmd | None:
    row = self.one(f"SELECT {_CMD_COLS} FROM commands WHERE id=?", (req_id,))
    return _cmd_from_row(row) if row else None

  def hydrate_command(self, req_id: str) -> TrainCmd | None:
    row = self.one(f"SELECT {_CMD_COLS}, body FROM commands WHERE id=?", (req_id,))
    return _cmd_from_row(row[:-1], bytes(row[-1])) if row else None

  def claimed_commands(
    self, node_id: str | None = None, boot_id: str | None = None, wid: str | None = None
  ) -> list[TrainCmd]:
    if node_id is None:
      rows = self.execute(f"SELECT {_CMD_COLS} FROM commands WHERE owner_wid IS NOT NULL ORDER BY seq")
    elif wid is None:
      rows = self.execute(
        f"SELECT {_CMD_COLS} FROM commands WHERE owner_node=? AND owner_boot=? ORDER BY seq", (node_id, boot_id)
      )
    else:
      rows = self.execute(
        f"SELECT {_CMD_COLS} FROM commands WHERE owner_node=? AND owner_boot=? AND owner_wid=? ORDER BY seq",
        (node_id, boot_id, wid),
      )
    return [_cmd_from_row(r) for r in rows]

  def claim_command(
    self,
    req_id: str,
    run_id: str,
    owner: Owner,
    at: float,
    gpus: tuple[int, ...],
    snapshot: str | None,
    version: str | None,
  ) -> bool:
    gpus_s = ",".join(map(str, gpus))
    cur = self.execute(
      "UPDATE commands SET owner_wid=?, owner_node=?, owner_boot=?, claimed_at=?, gpus=?, snapshot=?, version=? WHERE id=? AND owner_wid IS NULL",
      (*owner, at, gpus_s, snapshot, version, req_id),
    )
    if cur.rowcount == 0:
      return False
    self.execute("UPDATE training_runs SET owner_wid=?, owner_node=?, owner_boot=? WHERE id=?", (*owner, run_id))
    return True

  def remove_command(self, req_id: str | None, run_id: str, *, deleting: bool) -> None:
    if deleting:
      self.execute("DELETE FROM commands WHERE run_id=?", (run_id,))
      self.execute("DELETE FROM checkpoints WHERE owned=1 AND run_id=?", (run_id,))
    elif req_id is not None:
      self.execute("DELETE FROM commands WHERE id=?", (req_id,))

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

  def save_reply(self, req_id: str, reply: Reply, expires: float) -> None:
    self.execute("INSERT OR REPLACE INTO replies VALUES (?,?,?)", (req_id, expires, encode(reply)))

  def read_reply(self, req_id: str, now: float, read_ttl: float) -> Reply | None:
    row = self.one("SELECT expires, data FROM replies WHERE id=?", (req_id,))
    if row is None or row[0] <= now:
      return None
    self.execute("UPDATE replies SET expires=? WHERE id=?", (min(row[0], now + read_ttl), req_id))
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

  def set_checkpoint_ttl(self, uri: str, expires_at: float | None, now: float) -> bool:
    parse_uri(uri)
    return (
      self.execute(
        "UPDATE checkpoints SET expires_at=? WHERE uri=? AND (expires_at IS NULL OR expires_at>?)",
        (expires_at, uri, now),
      ).rowcount
      > 0
    )

  def set_checkpoint_public(self, uri: str, public: bool, now: float) -> bool:
    parse_uri(uri)
    return (
      self.execute(
        "UPDATE checkpoints SET public=? WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (int(public), uri, now)
      ).rowcount
      > 0
    )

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
      where.append("(c.time < ? OR (c.time = ? AND c.uri < ?))")
      params.extend((cursor[0], cursor[0], cursor[1]))
    sql = f"SELECT c.uri, c.version, c.size, c.time, c.expires_at, c.owned, c.public, c.meta, s.meta, s.user_meta FROM checkpoints c LEFT JOIN training_runs r ON c.run_id = r.id LEFT JOIN sessions s ON r.session_id = s.id WHERE {' AND '.join(where)} ORDER BY c.time DESC, c.uri DESC"
    if not user_metadata:
      sql += " LIMIT ?"
      params.append(limit + 1)
    matched: list[Checkpoint] = []
    for row in self.execute(sql, tuple(params)):
      ckpt = _ckpt_from_row(row[:8])
      if user_metadata:
        s_meta, s_umeta = json.loads(row[8] or "{}"), json.loads(row[9] or "{}")
        umeta = ckpt.meta.get("user_metadata") or {str(k): str(v) for k, v in (s_umeta or s_meta).items()}
        if any(umeta.get(k) != v for k, v in user_metadata.items()):
          continue
      matched.append(ckpt)
      if len(matched) > limit:
        break
    page = matched[:limit]
    return page, ((page[-1].time, page[-1].uri) if len(matched) > limit else None)

  def add_fenced(self, boot_id: str) -> None:
    self.execute("INSERT OR IGNORE INTO fenced (boot_id) VALUES (?)", (boot_id,))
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
