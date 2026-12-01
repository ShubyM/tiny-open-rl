"""Transactional SQLite WAL store backing rollback-safe write-through `Table` dicts and raw blobs."""

from __future__ import annotations

import json
import os
import sqlite3
import time

import msgspec

from tinyrl.control.upgrade import upgrade

PRAGMAS = "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000; PRAGMA auto_vacuum=INCREMENTAL"
DDL = """
CREATE TABLE IF NOT EXISTS kv (ns TEXT, k TEXT, v BLOB, PRIMARY KEY (ns, k));
CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, expires REAL NOT NULL, value BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS history_expiry ON history (expires);
CREATE TABLE IF NOT EXISTS stability (sequence TEXT PRIMARY KEY, blob BLOB NOT NULL, expires REAL NOT NULL, start_byte INTEGER UNIQUE NOT NULL);
CREATE INDEX IF NOT EXISTS stability_expiry ON stability (expires);
"""


class DB:
  def __init__(self, path: str):
    if path != ":memory:":
      os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    self.conn, self.tables = sqlite3.connect(path, isolation_level="IMMEDIATE"), []
    self.depth = 0
    self.data_version = -1
    try:
      upgrade(self.conn, PRAGMAS, DDL)
    except BaseException:
      self.conn.close()
      raise

  def refresh(self):
    if not self.conn.in_transaction:
      with self.conn:
        self.conn.execute("BEGIN")
        self.refresh()
      return
    version = self.conn.execute("PRAGMA data_version").fetchone()[0]
    if self.data_version != version:
      for table in self.tables:
        table.reload()
      self.data_version = version

  def __enter__(self):
    if not self.depth:
      if not self.conn.in_transaction:
        self.conn.execute("BEGIN IMMEDIATE")
      self.refresh()
      self.failure = None
    self.depth += 1
    return self.conn

  def __exit__(self, exc_type, exc, tb):
    self.depth -= 1
    if exc is not None:
      self.failure = exc
    if self.depth:
      return False
    try:
      if self.failure is not None:
        raise self.failure
      self.conn.commit()
    except BaseException:
      self.conn.rollback()
      for table in self.tables:
        table.reload()
      raise

  def remember(self, key, value, expires):
    self.conn.execute("INSERT OR REPLACE INTO history VALUES (?,?,?)", (key, expires, msgspec.msgpack.encode(value)))

  def recall(self, key, cls, read_ttl=None):
    now = time.time()
    row = self.conn.execute("SELECT value,expires FROM history WHERE id=? AND expires>?", (key, now)).fetchone()
    if row:
      if read_ttl is not None and row[1] > now + read_ttl:
        with self:
          self.conn.execute("UPDATE history SET expires=? WHERE id=? AND expires=?", (now + read_ttl, key, row[1]))
      return msgspec.msgpack.decode(row[0], type=cls)

  def expire(self, now):
    self.conn.execute("DELETE FROM history WHERE expires<=?", (now,))
    self.conn.execute("DELETE FROM stability WHERE expires<=?", (now,))

  def get_blob(self, key: str) -> bytes | None:
    row = self.conn.execute("SELECT v FROM kv WHERE ns='blobs' AND k=?", (key,)).fetchone()
    return bytes(row[0]) if row and row[0] is not None else None

  def put_blob(self, key: str, body: bytes) -> None:
    self.conn.execute("INSERT OR REPLACE INTO kv VALUES ('blobs', ?, ?)", (key, body))

  def del_blob(self, key: str) -> None:
    self.conn.execute("DELETE FROM kv WHERE ns='blobs' AND k=?", (key,))

  def record_stability(self, blobs: dict, expires: float, budget: int) -> None:
    # Monotone byte offsets let SQLite evict the oldest records by index without scanning their payloads.
    last = self.conn.execute(
      "SELECT start_byte + max(1,CASE typeof(blob) WHEN 'text' THEN json_extract(blob,'$[2]') ELSE length(blob) END) FROM stability ORDER BY start_byte DESC LIMIT 1"
    ).fetchone()
    start = end = last[0] if last else 0
    for sid, raw in blobs.items():
      length = len(raw) if isinstance(raw, bytes) else raw[2]
      start, end = end, end + max(1, length)
      value = raw if isinstance(raw, bytes) else json.dumps(raw)
      self.conn.execute("INSERT OR REPLACE INTO stability VALUES (?, ?, ?, ?)", (sid, value, expires, start))
    self.conn.execute("DELETE FROM stability WHERE start_byte < ?", (min(start, end - budget),))

  def read_stability(self, sequences: set[str], now: float) -> dict:
    rows = self.conn.execute(
      "SELECT sequence,blob FROM stability WHERE sequence IN (SELECT value FROM json_each(?)) AND expires>?",
      (json.dumps(list(sequences)), now),
    )
    return {sid: tuple(json.loads(raw)) if isinstance(raw, str) else raw for sid, raw in rows}

  def stability_versions(self, now):
    return {
      r
      for (r,) in self.conn.execute(
        "SELECT DISTINCT json_extract(blob,'$[0]') FROM stability WHERE typeof(blob)='text' AND expires>?", (now,)
      )
    }

  def vacuum(self) -> None:
    self.conn.execute("PRAGMA incremental_vacuum(256)")


class Table(dict):
  def __init__(self, db: DB, ns: str, cls=None, *, volatile=None):
    self.db, self.ns, self.volatile = db, ns, volatile
    self.dec = (lambda v: msgspec.msgpack.decode(v, type=cls)) if cls else msgspec.msgpack.decode
    db.tables.append(self)
    self.reload()

  def reload(self) -> None:
    local = {k: v for k, v in self.items() if self.volatile(v)} if self.volatile else {}
    self.clear()
    self.update((k, self.dec(v)) for k, v in self.db.conn.execute("SELECT k, v FROM kv WHERE ns=?", (self.ns,)))

    self.update(local)

  def __setitem__(self, key: str, value) -> None:
    if self.volatile and self.volatile(value):
      return super().__setitem__(key, value)
    self.db.conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?, ?)", (self.ns, key, msgspec.msgpack.encode(value)))
    super().__setitem__(key, value)

  def __delitem__(self, key: str) -> None:
    if not self.volatile or not self.volatile(self[key]):
      self.db.conn.execute("DELETE FROM kv WHERE ns=? AND k=?", (self.ns, key))
    super().__delitem__(key)

  def pop(self, key: str, *default):
    if key in self:
      self.db.conn.execute("DELETE FROM kv WHERE ns=? AND k=?", (self.ns, key))
    return super().pop(key, *default)

  def save(self, key: str) -> None:
    self[key] = self[key]
