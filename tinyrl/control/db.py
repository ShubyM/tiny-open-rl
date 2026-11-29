"""Durable SQLite WAL store: the only module in tinyrl that speaks SQL. Callers own `with db:` transactions."""

from __future__ import annotations

import json
import os
import sqlite3
import time

import msgspec

from tinyrl.types import Checkpoint, Cmd, Op, Reply, Run, RunStatus, StabSlice, Task, parse_uri

SCHEMA_VERSION, MAX_FENCED = 2, 1024
CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, active INT NOT NULL, seen REAL NOT NULL, created REAL NOT NULL, project_id TEXT NOT NULL DEFAULT 'default', display_name TEXT, finish_reason TEXT, meta TEXT NOT NULL DEFAULT '{}', user_meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, session_id TEXT NOT NULL DEFAULT '', role TEXT NOT NULL, deleted_at REAL NOT NULL DEFAULT 0, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints (uri TEXT PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL, version TEXT NOT NULL, size INT NOT NULL, time REAL NOT NULL, expires_at REAL, owned INT NOT NULL, public INT NOT NULL DEFAULT 0, base_model TEXT, project_id TEXT, meta TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS commands (id TEXT PRIMARY KEY, run_id TEXT, seq INT, op TEXT, cost INT, uri TEXT, body BLOB, stab BLOB, claim BLOB);
CREATE TABLE IF NOT EXISTS replies (id TEXT PRIMARY KEY, expires REAL, data BLOB);
CREATE TABLE IF NOT EXISTS dedup (run_id TEXT, seq_id INT, req_id TEXT, expires REAL, PRIMARY KEY (run_id, seq_id));
CREATE TABLE IF NOT EXISTS stability (seq_id TEXT PRIMARY KEY, ref TEXT NOT NULL, offset INT NOT NULL, length INT NOT NULL, expires REAL NOT NULL, start_byte INT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, service REAL, lag REAL, seen REAL, weight REAL);
CREATE TABLE IF NOT EXISTS fenced (seq INTEGER PRIMARY KEY AUTOINCREMENT, boot_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS custom_losses (id TEXT PRIMARY KEY, session_id TEXT, data BLOB);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v INT);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run ON checkpoints(run_id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_time ON checkpoints(time DESC, uri DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_commands_run_seq ON commands(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_replies_expires ON replies(expires);
CREATE INDEX IF NOT EXISTS idx_dedup_expires ON dedup(expires);
CREATE INDEX IF NOT EXISTS idx_stability_expires ON stability(expires);
"""


def _ckpt_row(row: tuple) -> Checkpoint:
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
      if ver == 0 and self.one("SELECT 1 FROM sqlite_master WHERE type='table' AND name='kv'"):
        if self.one("SELECT 1 FROM kv LIMIT 1"):
          raise RuntimeError("legacy KV database detected; back up or migrate TINYRL_DB before starting")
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

  def load_seq(self) -> int:
    row = self.one("SELECT v FROM meta WHERE k='seq'")
    return int(row[0]) if row else 0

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
    sql = "SELECT active, created, project_id, display_name, finish_reason, meta, user_meta FROM sessions WHERE id=?"
    row = self.one(sql, (sid,))
    if finish and (row is None or not row[0]):
      return
    created = row[1] if row else round(now, 6)
    proj = project_id or (row[2] if row else "default")
    dname = display_name if display_name is not None else (row[3] if row else None)
    reason = finish_reason if finish_reason is not None else (row[4] if row else None)
    merged_meta = json.dumps(meta) if (not finish and meta) else (row[5] if row else "{}")
    merged_umeta = json.dumps(user_metadata) if user_metadata is not None else (row[6] if row else "{}")
    vals = (sid, 1, 0.0 if finish else now, created, proj, dname, reason, merged_meta, merged_umeta)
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
    sql = (
      "SELECT active, seen, created, project_id, display_name, finish_reason, meta, user_meta FROM sessions WHERE id=?"
    )
    if (row := self.one(sql, (sid,))) is None:
      return None
    active, seen, created, project_id, display_name, finish_reason, meta_j, umeta_j = row
    meta, umeta = json.loads(meta_j), json.loads(umeta_j)
    return {
      "session_id": sid,
      "active": bool(active),
      "seen": seen,
      "created": created,
      "project_id": project_id or "default",
      "display_name": display_name,
      "finish_reason": finish_reason,
      "metadata": meta,
      "user_metadata": {str(k): str(v) for k, v in (umeta or meta).items()} or None,
    }

  def list_sessions(self, limit: int = 20, offset: int = 0) -> list[str]:
    if limit <= 0:
      return []
    rows = self.execute("SELECT id FROM sessions ORDER BY created DESC, id ASC LIMIT ? OFFSET ?", (limit, offset))
    return [sid for (sid,) in rows]

  def all_sessions(self) -> dict[str, dict]:
    sql = "SELECT id, project_id, meta, user_meta FROM sessions"
    out: dict[str, dict] = {}
    for sid, proj, meta_j, umeta_j in self.execute(sql):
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
    agg = "SELECT r.session_id AS sid, COUNT(*) AS cnt, COALESCE(SUM(c.size), 0) AS bytes FROM checkpoints c JOIN runs r ON c.run_id = r.id WHERE c.expires_at IS NULL OR c.expires_at > ? GROUP BY r.session_id"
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
    has_more = len(matched) > limit
    page = matched[:limit]
    return page, ((page[-1]["created"], page[-1]["session_id"]) if has_more else None)

  def save_custom_loss(self, loss_id: str, session_id: str, spec: dict) -> None:
    self.execute("INSERT OR REPLACE INTO custom_losses VALUES (?,?,?)", (loss_id, session_id, encode(spec)))

  def get_custom_loss(self, loss_id: str) -> dict | None:
    row = self.one("SELECT data FROM custom_losses WHERE id=?", (loss_id,))
    return decode(row[0]) if row else None

  def load_runs(self) -> list[tuple]:
    out = []
    for rid, deleted_at, blob in self.execute("SELECT id, deleted_at, data FROM runs"):
      rb, cr, st, ow, sn, cl, ct = decode(blob)
      out.append((rid, decode(rb, type=Run), cr, RunStatus(st), tuple(ow) if ow else None, sn, cl, deleted_at, ct))
    return out

  def save_run(self, s) -> None:
    blob = encode((encode(s.run), s.created, str(s.status), s.owner, s.snapshot, s.clients, s.counters))
    vals = (s.run.id, s.run.session, str(s.run.role), s.deleted_at, blob)
    self.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)", vals)

  def load_accounts(self) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    service, lag, seen, weights = {}, {}, {}, {}
    for a, svc, lg, sn, wt in self.execute("SELECT * FROM accounts"):
      service[a], lag[a], seen[a], weights[a] = svc, lg, sn, wt
    return service, lag, seen, weights

  def save_accounts(self, service: dict, lag: dict, seen: dict, weights: dict, seq: int) -> None:
    for a in service.keys() | lag.keys() | seen.keys() | weights.keys():
      vals = (a, service.get(a, 0.0), lag.get(a, 0.0), seen.get(a, 0.0), weights.get(a, 1.0))
      self.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?,?,?)", vals)
    self.execute("INSERT OR REPLACE INTO meta VALUES ('seq', ?)", (seq,))

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    row = self.one("SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (run_id, seq_id, now))
    return row[0] if row else None

  def load_commands(self) -> list[tuple]:
    out = []
    sql = "SELECT id, run_id, seq, op, cost, uri, stab, claim FROM commands ORDER BY seq"
    for cid, rid, seq, op, cost, uri, stab, claim in self.execute(sql):
      s_vers = tuple(sorted({ref for ref, _, _ in decode(stab).values()})) if stab else ()
      cmd = Cmd(rid, cid.partition("/")[2], Op(op), b"", cost)
      if claim:
        nid, bid, at, tb = decode(claim)
        claim = (nid, bid, at, decode(tb, type=Task))
      out.append((cid, seq, cmd, uri, s_vers, claim))
    return out

  def load_command_payload(self, req_id: str) -> tuple[bytes, dict[str, StabSlice] | None]:
    row = self.one("SELECT body, stab FROM commands WHERE id=?", (req_id,))
    return (bytes(row[0]), decode(row[1]) if row[1] else None) if row else (b"", None)

  def insert_command(self, cmd: Cmd, seq: int, uri, seq_id, exp: float, refs: set[str] | None, now: float) -> tuple:
    stab = self.read_stability(refs, now) if refs else None
    vals = (cmd.request_id, cmd.run, seq, str(cmd.op), cmd.cost, uri, cmd.body, encode(stab) if stab else None)
    self.execute("INSERT INTO commands VALUES (?,?,?,?,?,?,?,?,NULL)", vals)
    if seq_id is not None:
      self.execute("INSERT OR REPLACE INTO dedup VALUES (?,?,?,?)", (cmd.run, seq_id, cmd.request_id, exp))
    self.execute("INSERT OR REPLACE INTO meta VALUES ('seq', ?)", (seq,))
    return tuple(sorted({ref for ref, _, _ in stab.values()})) if stab else ()

  def claim_command(self, req_id: str, nid: str, bid: str, at: float, slim: Task, state) -> None:
    self.execute("UPDATE commands SET claim=? WHERE id=?", (encode((nid, bid, at, encode(slim))), req_id))
    self.save_run(state)

  def remove_command(self, req_id: str | None, run_id: str, *, deleting: bool) -> None:
    if deleting:
      self.execute("DELETE FROM commands WHERE run_id=?", (run_id,))
      self.execute("DELETE FROM checkpoints WHERE owned=1 AND run_id=?", (run_id,))
    elif req_id is not None:
      self.execute("DELETE FROM commands WHERE id=?", (req_id,))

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
    kind = CHECKPOINT_KINDS.get(prefix, prefix)
    ts = round(c.time or time.time(), 6)
    pub = int(bool(c.meta.get("public", False)))
    vals = (
      c.uri,
      run_id,
      kind,
      c.version,
      c.size,
      ts,
      c.expires_at,
      int(c.owned),
      pub,
      c.meta.get("base"),
      c.meta.get("project_id"),
      json.dumps(c.meta),
    )
    self.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", vals)

  def set_checkpoint_ttl(self, uri: str, expires_at: float | None, now: float) -> bool:
    parse_uri(uri)
    sql = "UPDATE checkpoints SET expires_at=? WHERE uri=? AND (expires_at IS NULL OR expires_at>?)"
    return self.execute(sql, (expires_at, uri, now)).rowcount > 0

  def set_checkpoint_public(self, uri: str, public: bool, now: float) -> bool:
    parse_uri(uri)
    sql = "UPDATE checkpoints SET public=? WHERE uri=? AND (expires_at IS NULL OR expires_at>?)"
    return self.execute(sql, (int(public), uri, now)).rowcount > 0

  def delete_checkpoint(self, uri: str, now: float) -> bool:
    parse_uri(uri)
    sql = "DELETE FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)"
    return self.execute(sql, (uri, now)).rowcount > 0

  def get_checkpoint(self, uri: str, now: float) -> Checkpoint | None:
    parse_uri(uri)
    sql = "SELECT uri, version, size, time, expires_at, owned, public, meta FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)"
    row = self.one(sql, (uri, now))
    return _ckpt_row(row) if row else None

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
    return [_ckpt_row(row) for row in rows]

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
    sql = f"SELECT c.uri, c.version, c.size, c.time, c.expires_at, c.owned, c.public, c.meta, s.meta, s.user_meta FROM checkpoints c LEFT JOIN runs r ON c.run_id = r.id LEFT JOIN sessions s ON r.session_id = s.id WHERE {' AND '.join(where)} ORDER BY c.time DESC, c.uri DESC"
    if not user_metadata:
      sql += " LIMIT ?"
      params.append(limit + 1)
    matched: list[Checkpoint] = []
    for row in self.execute(sql, tuple(params)):
      ckpt = _ckpt_row(row[:8])
      if user_metadata:
        s_meta, s_umeta = json.loads(row[8] or "{}"), json.loads(row[9] or "{}")
        sess_umeta = {str(k): str(v) for k, v in (s_umeta or s_meta).items()}
        umeta = ckpt.meta.get("user_metadata") or sess_umeta
        if any(umeta.get(k) != v for k, v in user_metadata.items()):
          continue
      matched.append(ckpt)
      if len(matched) > limit:
        break
    has_more = len(matched) > limit
    page = matched[:limit]
    return page, ((page[-1].time, page[-1].uri) if has_more else None)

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
    sql = "DELETE FROM runs WHERE deleted_at>0 AND deleted_at<=? AND id NOT IN (SELECT run_id FROM commands)"
    self.execute(sql, (stale,))

  def vacuum(self, pages: int = 256) -> None:
    self.execute(f"PRAGMA incremental_vacuum({int(pages)})")
