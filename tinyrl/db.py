"""Sole SQLite WAL ledger (`SCHEMA_VERSION = 3`, `sqlite3.Row`, normalized indexed columns, zero Python shadows)."""

from __future__ import annotations

import json
import os
import sqlite3
import time

import msgspec

from tinyrl.types import COUNTERS, Checkpoint, Cmd, Op, Reply, Role, Run, RunStatus, TrainCmd, TrainingRun, parse_uri

SCHEMA_VERSION, MAX_FENCED = 3, 1024
CHECKPOINT_KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}
encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode
_ALIVE = "(expires_at IS NULL OR expires_at>?)"
_CMD_COLS = (
  "seq, id, run_id, op, cost, uri, stab, owner_wid, owner_node, owner_boot, claimed_at, gpus, snapshot, version"
)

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


def _str_meta(meta_j: str, umeta_j: str) -> dict[str, str] | None:
  raw = json.loads(umeta_j or "{}") or json.loads(meta_j or "{}")
  return {str(k): str(v) for k, v in raw.items()} or None


def _owner(r: sqlite3.Row):
  return (r["owner_wid"], r["owner_node"], r["owner_boot"]) if r["owner_wid"] is not None else None


def _run(r: sqlite3.Row) -> TrainingRun:
  args = (r["id"], r["base_model"], r["rank"], r["session_id"], None, json.loads(r["lora"]))
  run = Run(*args, bool(r["exclusive"]), Role.TRAINER, None, r["gpus"], r["account"])
  cnt = {k: r[k] for k in COUNTERS}
  return TrainingRun(run, r["created"], RunStatus(r["status"]), _owner(r), r["snapshot"], r["deleted_at"], cnt)


def _cmd(r: sqlite3.Row, body: bytes | None = None) -> TrainCmd:
  stab = decode(r["stab"]) if (body is not None and r["stab"]) else None
  cmd = Cmd(r["run_id"], r["id"].partition("/")[2], Op(r["op"]), body or b"", r["cost"], stab)
  gpus = tuple(int(x) for x in r["gpus"].split(",") if x)
  return TrainCmd(r["seq"], cmd, r["uri"], _owner(r), r["claimed_at"], gpus, r["snapshot"], r["version"])


def _ckpt(r: sqlite3.Row) -> Checkpoint:
  meta = json.loads(r["meta"])
  if r["public"] or "public" in meta:
    meta["public"] = bool(r["public"])
  return Checkpoint(r["uri"], r["version"], r["size"], r["time"], r["expires_at"], bool(r["owned"]), meta)


def _where(eq=(), ins=(), raw=()) -> tuple[str, list]:
  parts, params = list(raw), []
  for col, val in eq:
    if val is not None:
      parts.append(f"{col}=?")
      params.append(val)
  for col, vals in ins:
    if vals:
      parts.append(f"{col} IN ({','.join('?' * len(vals))})")
      params.extend(vals)
  return (f"WHERE {' AND '.join(parts)}" if parts else ""), params


class DB:
  def __init__(self, path: str):
    if path != ":memory:":
      os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    self.conn = sqlite3.connect(path, isolation_level="IMMEDIATE")
    self.conn.row_factory = sqlite3.Row
    try:
      if (ver := self.one("PRAGMA user_version")[0]) > SCHEMA_VERSION:
        raise RuntimeError(f"database schema version {ver} is newer than supported {SCHEMA_VERSION}")
      has_kv = self.one("SELECT 1 FROM sqlite_master WHERE type='table' AND name='kv'")
      if has_kv and self.one("SELECT 1 FROM kv LIMIT 1"):
        raise RuntimeError(f"database {path} uses legacy KV schema; delete or reset it before starting")
      for p in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000", "auto_vacuum=INCREMENTAL"):
        self.conn.execute(f"PRAGMA {p}")
      self.conn.executescript(f"BEGIN IMMEDIATE; {SCHEMA_SQL} PRAGMA user_version={SCHEMA_VERSION}; COMMIT;")
    except BaseException:
      self.conn.close()
      raise
    self.execute, self.close = self.conn.execute, self.conn.close

  def __enter__(self):
    return self.conn.__enter__()

  def __exit__(self, *exc):
    return self.conn.__exit__(*exc)

  def one(self, sql: str, params: tuple = ()):
    return self.conn.execute(sql, params).fetchone()

  def _paginate(self, sql: str, params: list, limit: int, py_filter: bool, build, cursor_fn):
    if not py_filter:
      sql, params = f"{sql} LIMIT ?", [*params, limit + 1]
    matched = []
    for row in self.execute(sql, tuple(params)):
      if (item := build(row)) is not None:
        matched.append(item)
        if len(matched) > limit:
          break
    page = matched[:limit]
    return page, (cursor_fn(page[-1]) if len(matched) > limit else None)

  # --- sessions & custom losses ---

  def save_session(self, sid, now, meta=None, *, finish=False, **kw) -> None:
    prev = self.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if finish and (prev is None or not prev["active"]):
      return
    p = dict(prev) if prev else {}
    mj = json.dumps(meta) if (not finish and meta) else p.get("meta", "{}")
    um = kw.get("user_metadata")
    uj = json.dumps(um) if (not finish and um is not None) else p.get("user_meta", "{}")
    dname = kw.get("display_name") if kw.get("display_name") is not None else p.get("display_name")
    reason = kw.get("finish_reason") if kw.get("finish_reason") is not None else p.get("finish_reason")
    proj = kw.get("project_id") or p.get("project_id", "default")
    vals = (sid, 1, 0.0 if finish else now, p.get("created", round(now, 6)), proj, dname, reason, mj, uj)
    self.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?,?)", vals)

  def load_session(self, sid: str) -> dict | None:
    if (r := self.one("SELECT * FROM sessions WHERE id=?", (sid,))) is None:
      return None
    out = {k: r[k] for k in ("seen", "created", "display_name", "finish_reason")}
    out["project_id"], out["metadata"] = r["project_id"] or "default", json.loads(r["meta"])
    return out | {"user_metadata": _str_meta(r["meta"], r["user_meta"])}

  def close_or_touch_session(self, sid: str, now: float | None) -> None:
    if now is None:
      self.execute("UPDATE sessions SET active=0 WHERE id=?", (sid,))
    else:
      self.execute("UPDATE sessions SET seen=? WHERE id=? AND active=1", (now, sid))

  def expired_active_sessions(self, cutoff: float) -> list[str]:
    return [r[0] for r in self.execute("SELECT id FROM sessions WHERE active=1 AND seen<=?", (cutoff,))]

  def session_ids(self) -> set[str]:
    return {r[0] for r in self.execute("SELECT id FROM sessions")}

  def assign_session_project(self, sid: str, project_id: str, now: float) -> bool:
    sql = "UPDATE sessions SET project_id=?, seen=MAX(seen, ?) WHERE id=?"
    return self.execute(sql, (project_id, now, sid)).rowcount > 0

  def list_sessions(self, limit: int = 20, offset: int = 0) -> list[str]:
    sql = "SELECT id FROM sessions ORDER BY created DESC, id ASC LIMIT ? OFFSET ?"
    return [] if limit <= 0 else [r[0] for r in self.execute(sql, (limit, offset))]

  def all_sessions(self) -> dict[str, dict]:
    rows = self.execute("SELECT id, project_id, meta, user_meta FROM sessions")
    return {
      r["id"]: {"project_id": r["project_id"] or "default", "user_metadata": _str_meta(r["meta"], r["user_meta"])}
      for r in rows
    }

  def search_sessions(self, now, *, limit=50, **kw):
    st_types = kw.get("status_types")
    actives = [v for k, v in (("active", 1), ("client_finished", 0)) if k in st_types] if st_types is not None else None
    if st_types is not None and not actives:
      return [], None
    cur, um_want = kw.get("cursor"), kw.get("user_metadata")
    raw = ["(s.created < ? OR (s.created = ? AND s.id < ?))"] if cur is not None else []
    eq = [("s.id", kw.get("session_id") or None), ("s.display_name", kw.get("display_name"))]
    clause, rest = _where(eq, [("s.project_id", kw.get("project_ids")), ("s.active", actives)], raw)
    params = [now, *((cur[0], cur[0], cur[1]) if cur is not None else ()), *rest]
    agg = "SELECT r.session_id AS sid, COUNT(*) AS cnt, COALESCE(SUM(c.size), 0) AS bytes FROM checkpoints c JOIN training_runs r ON c.run_id = r.id WHERE c.expires_at IS NULL OR c.expires_at > ? GROUP BY r.session_id"
    sql = f"SELECT s.*, COALESCE(agg.cnt, 0) AS cnt, COALESCE(agg.bytes, 0) AS bytes FROM sessions s LEFT JOIN ({agg}) agg ON agg.sid = s.id {clause} ORDER BY s.created DESC, s.id DESC"

    def build(r):
      um = _str_meta(r["meta"], r["user_meta"])
      if um_want and any((um or {}).get(k) != v for k, v in um_want.items()):
        return None
      d = {k: r[k] for k in ("created", "finish_reason", "display_name")}
      d.update(session_id=r["id"], project_id=r["project_id"] or "default", active=bool(r["active"]))
      return d | {"user_metadata": um, "checkpoints_count": r["cnt"], "checkpoint_storage_bytes": r["bytes"]}

    return self._paginate(sql, params, limit, bool(um_want), build, lambda x: (x["created"], x["session_id"]))

  def save_custom_loss(self, loss_id: str, session_id: str, spec: dict) -> None:
    self.execute("INSERT OR REPLACE INTO custom_losses VALUES (?,?,?)", (loss_id, session_id, encode(spec)))

  def get_custom_loss(self, loss_id: str) -> dict | None:
    return decode(r[0]) if (r := self.one("SELECT data FROM custom_losses WHERE id=?", (loss_id,))) else None

  # --- training runs & commands ---

  def insert_run(self, tr: TrainingRun) -> None:
    r, ow = tr.run, tr.owner or (None, None, None)
    head = (r.id, r.session, r.account, r.base, r.rank, int(r.exclusive), r.gpus, json.dumps(r.lora), str(tr.status))
    vals = (*head, *ow, tr.snapshot, tr.created, tr.deleted_at, *(tr.counters.get(k, 0) for k in COUNTERS))
    self.execute(f"INSERT OR REPLACE INTO training_runs VALUES ({','.join('?' * 21)})", vals)

  def get_run(self, run_id: str) -> TrainingRun | None:
    return _run(r) if (r := self.one("SELECT * FROM training_runs WHERE id=?", (run_id,))) else None

  def list_runs(self, *, live_only=False, session_id=None, node_id=None, boot_id=None, wid=None) -> list[TrainingRun]:
    eq = (("session_id", session_id), ("owner_node", node_id), ("owner_boot", boot_id), ("owner_wid", wid))
    clause, p = _where(eq, raw=["status != 'deleted'"] if live_only else [])
    return [_run(r) for r in self.execute(f"SELECT * FROM training_runs {clause} ORDER BY id", tuple(p))]

  def live_owners(self) -> set:
    sql = "SELECT DISTINCT owner_wid, owner_node, owner_boot FROM training_runs WHERE status != 'deleted' AND owner_wid IS NOT NULL"
    return {(r[0], r[1], r[2]) for r in self.execute(sql)}

  def update_run_state(self, run_id, *, status, owner, snapshot, deleted_at, counters) -> None:
    cols = ", ".join(f"{k}=?" for k in COUNTERS)
    sql = f"UPDATE training_runs SET status=?, owner_wid=?, owner_node=?, owner_boot=?, snapshot=?, deleted_at=?, {cols} WHERE id=?"
    vals = (str(status), *(owner or (None, None, None)), snapshot, deleted_at, *(counters[k] for k in COUNTERS), run_id)
    self.execute(sql, vals)

  def clear_owners(self, *, run_id=None, node_id=None, boot_id=None, wid=None, lose=True) -> None:
    clause, p = _where((("id", run_id), ("owner_node", node_id), ("owner_boot", boot_id), ("owner_wid", wid)))
    st = ", status=CASE WHEN status='live' THEN 'lost' ELSE status END" if lose else ""
    self.execute(f"UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL{st} {clause}", tuple(p))

  def commit_snapshot(self, run_id: str, owner, version: str | None) -> bool:
    extra = "snapshot=?, status='saved'" if version else "status=CASE WHEN status='live' THEN 'lost' ELSE status END"
    params = (version, run_id, *owner) if version else (run_id, *owner)
    sql = f"UPDATE training_runs SET owner_wid=NULL, owner_node=NULL, owner_boot=NULL, {extra} WHERE id=? AND owner_wid=? AND owner_node=? AND owner_boot=?"
    return self.execute(sql, params).rowcount > 0

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    r = self.one("SELECT req_id FROM dedup WHERE run_id=? AND seq_id=? AND expires>?", (run_id, seq_id, now))
    return r[0] if r else None

  def insert_command(self, run_id, op, body, cost, uri, seq_id, exp, refs, now) -> str:
    stab = self.read_stability(refs, now) if refs else None
    sql = "INSERT INTO commands (id, run_id, op, cost, uri, body, stab) VALUES ('',?,?,?,?,?,?)"
    seq = self.execute(sql, (run_id, str(op), cost, uri, body, encode(stab) if stab else None)).lastrowid
    req_id = f"{run_id}/{time.time_ns() // 1_000_000}-{seq}"
    self.execute("UPDATE commands SET id=? WHERE seq=?", (req_id, seq))
    if seq_id is not None:
      self.execute("INSERT OR REPLACE INTO dedup VALUES (?,?,?,?)", (run_id, seq_id, req_id, exp))
    return req_id

  def _cmds(self, tail: str, params: tuple = (), *, body: bool = False) -> list[TrainCmd]:
    cols = f"{_CMD_COLS}, body" if body else _CMD_COLS
    rows = self.execute(f"SELECT {cols} FROM commands {tail}", params)
    return [_cmd(r, bytes(r["body"]) if body else None) for r in rows]

  def queue_counts(self) -> dict[str, int]:
    return dict(self.execute("SELECT run_id, COUNT(*) FROM commands GROUP BY run_id"))

  def train_heads(self) -> dict[str, TrainCmd]:
    rows = self._cmds("WHERE seq IN (SELECT MIN(seq) FROM commands GROUP BY run_id) AND owner_wid IS NULL")
    return {tc.cmd.run: tc for tc in rows}

  def run_commands(self, run_id: str) -> list[TrainCmd]:
    return self._cmds("WHERE run_id=? ORDER BY seq", (run_id,))

  def head_command(self, run_id: str) -> TrainCmd | None:
    return next(iter(self._cmds("WHERE run_id=? ORDER BY seq LIMIT 1", (run_id,))), None)

  def get_command(self, req_id: str) -> TrainCmd | None:
    return next(iter(self._cmds("WHERE id=?", (req_id,))), None)

  def hydrate_command(self, req_id: str) -> TrainCmd | None:
    return next(iter(self._cmds("WHERE id=?", (req_id,), body=True)), None)

  def claimed_commands(self, node_id=None, boot_id=None, wid=None) -> list[TrainCmd]:
    if node_id is None:
      return self._cmds("WHERE owner_wid IS NOT NULL ORDER BY seq")
    clause, p = _where((("owner_node", node_id), ("owner_boot", boot_id), ("owner_wid", wid)))
    return self._cmds(f"{clause} ORDER BY seq", tuple(p))

  def claim_command(self, req_id, run_id, owner, at, gpus, snapshot, version) -> bool:
    sql = "UPDATE commands SET owner_wid=?, owner_node=?, owner_boot=?, claimed_at=?, gpus=?, snapshot=?, version=? WHERE id=? AND owner_wid IS NULL"
    if self.execute(sql, (*owner, at, ",".join(map(str, gpus)), snapshot, version, req_id)).rowcount == 0:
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
    sql = "SELECT snapshot FROM training_runs WHERE status != 'deleted' AND snapshot IS NOT NULL UNION SELECT snapshot FROM commands WHERE snapshot IS NOT NULL UNION SELECT version FROM commands WHERE version IS NOT NULL"
    vers = {r[0] for r in self.execute(sql)}
    for (stab,) in self.execute("SELECT stab FROM commands WHERE stab IS NOT NULL"):
      vers.update(ref for ref, _, _ in decode(stab).values())
    return vers

  # --- accounts, replies, checkpoints, fencing, stability, gc ---

  def load_accounts(self):
    rows = list(self.execute("SELECT id, service, lag, seen, weight FROM accounts"))
    svc = {a: s for a, s, _, _, _ in rows if s}
    lag = {a: lg for a, _, lg, _, _ in rows if lg}
    seen = {a: sn for a, _, _, sn, _ in rows if sn}
    return svc, lag, seen, {a: w for a, _, _, _, w in rows if w != 1.0}

  def add_service(self, account: str, delta_ms: float) -> None:
    sql = "INSERT INTO accounts (id, service) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET service = service + excluded.service"
    self.execute(sql, (account, delta_ms))

  def save_accounts(self, service, lag, seen, weights) -> None:
    for a in service.keys() | lag.keys() | seen.keys() | weights.keys():
      vals = (a, service.get(a, 0.0), lag.get(a, 0.0), seen.get(a, 0.0), weights.get(a, 1.0))
      self.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?,?,?)", vals)

  def save_reply(self, req_id: str, reply: Reply, expires: float) -> None:
    self.execute("INSERT OR REPLACE INTO replies VALUES (?,?,?)", (req_id, expires, encode(reply)))

  def read_reply(self, req_id: str, now: float, read_ttl: float) -> Reply | None:
    if (r := self.one("SELECT expires, data FROM replies WHERE id=?", (req_id,))) is None or r[0] <= now:
      return None
    self.execute("UPDATE replies SET expires=? WHERE id=?", (min(r[0], now + read_ttl), req_id))
    return decode(r[1], type=Reply)

  def save_checkpoint(self, c: Checkpoint) -> None:
    run_id, cid = parse_uri(c.uri)
    kind = CHECKPOINT_KINDS.get(p := cid.split("/", 1)[0], p)
    head = (c.uri, run_id, kind, c.version, c.size, round(c.time or time.time(), 6), c.expires_at, int(c.owned))
    tail = (int(bool(c.meta.get("public", False))), c.meta.get("base"), c.meta.get("project_id"), json.dumps(c.meta))
    self.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (*head, *tail))

  def update_checkpoint(self, uri: str, col: str, val, now: float) -> bool:
    parse_uri(uri)
    return self.execute(f"UPDATE checkpoints SET {col}=? WHERE uri=? AND {_ALIVE}", (val, uri, now)).rowcount > 0

  def delete_checkpoint(self, uri: str, now: float) -> bool:
    parse_uri(uri)
    return self.execute(f"DELETE FROM checkpoints WHERE uri=? AND {_ALIVE}", (uri, now)).rowcount > 0

  def get_checkpoint(self, uri: str, now: float) -> Checkpoint | None:
    parse_uri(uri)
    r = self.one(f"SELECT * FROM checkpoints WHERE uri=? AND {_ALIVE}", (uri, now))
    return _ckpt(r) if r else None

  def list_checkpoints(self, now: float, run: str | None = None) -> list[Checkpoint]:
    tail = f"WHERE {_ALIVE} ORDER BY time DESC" if run is None else f"WHERE run_id=? AND {_ALIVE} ORDER BY time ASC"
    rows = self.execute(f"SELECT * FROM checkpoints {tail}", (now,) if run is None else (run, now))
    return [_ckpt(r) for r in rows]

  def search_checkpoints(self, now, *, limit=50, **kw):
    cur, um_want = kw.get("cursor"), kw.get("user_metadata")
    proj = "COALESCE(NULLIF(c.project_id, ''), NULLIF(s.project_id, ''), 'default')"
    raw = ["(c.expires_at IS NULL OR c.expires_at > ?)"]
    if cur is not None:
      raw.append("(c.time < ? OR (c.time = ? AND c.uri < ?))")
    ins = [("c.base_model", kw.get("base_models")), (proj, kw.get("project_ids"))]
    clause, rest = _where([("c.kind", kw.get("checkpoint_type") or None)], ins, raw)
    params = [now, *((cur[0], cur[0], cur[1]) if cur is not None else ()), *rest]
    sql = f"SELECT c.*, s.meta AS s_meta, s.user_meta AS s_umeta FROM checkpoints c LEFT JOIN training_runs r ON c.run_id = r.id LEFT JOIN sessions s ON r.session_id = s.id {clause} ORDER BY c.time DESC, c.uri DESC"

    def build(r):
      ckpt = _ckpt(r)
      if um_want:
        um = ckpt.meta.get("user_metadata") or _str_meta(r["s_meta"] or "{}", r["s_umeta"] or "{}") or {}
        if any(um.get(k) != v for k, v in um_want.items()):
          return None
      return ckpt

    return self._paginate(sql, params, limit, bool(um_want), build, lambda c: (c.time, c.uri))

  def add_fenced(self, boot_id: str) -> None:
    self.execute("INSERT OR IGNORE INTO fenced (boot_id) VALUES (?)", (boot_id,))
    self.execute("DELETE FROM fenced WHERE seq <= (SELECT COALESCE(MAX(seq), 0) - ? FROM fenced)", (MAX_FENCED,))

  def is_fenced(self, boot_id: str) -> bool:
    return self.one("SELECT 1 FROM fenced WHERE boot_id=?", (boot_id,)) is not None

  def record_stability(self, slices: dict, expires: float, budget: int) -> None:
    if not slices:
      return
    row = self.one("SELECT start_byte + MAX(1, length) FROM stability ORDER BY start_byte DESC LIMIT 1")
    start = end = row[0] if row else 0
    for sid, (ref, off, ln) in slices.items():
      start, end = end, end + max(1, ln)
      self.execute("INSERT OR REPLACE INTO stability VALUES (?,?,?,?,?,?)", (sid, ref, off, ln, expires, start))
    self.execute("DELETE FROM stability WHERE start_byte < ?", (min(start, end - budget),))

  def read_stability(self, seq_ids: set[str], now: float) -> dict:
    sql = "SELECT ref, offset, length FROM stability WHERE seq_id=? AND expires>?"
    return {s: tuple(r) for s in seq_ids if (r := self.one(sql, (s, now))) is not None}

  def active_stability_refs(self, now: float) -> set[str]:
    return {r[0] for r in self.execute("SELECT DISTINCT ref FROM stability WHERE expires>?", (now,))}

  def gc(self, now: float, session_ttl: float) -> None:
    for table in ("replies", "dedup", "stability"):
      self.execute(f"DELETE FROM {table} WHERE expires<=?", (now,))
    self.execute("DELETE FROM checkpoints WHERE expires_at IS NOT NULL AND expires_at<=?", (now,))
    stale = now - session_ttl
    self.execute("DELETE FROM sessions WHERE active=0 AND seen<=?", (stale,))
    sql = "DELETE FROM training_runs WHERE deleted_at>0 AND deleted_at<=? AND id NOT IN (SELECT run_id FROM commands)"
    self.execute(sql, (stale,))

  def vacuum(self, pages: int = 256) -> None:
    self.execute(f"PRAGMA incremental_vacuum({int(pages)})")
