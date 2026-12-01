"""One-time conversion of the SQLite Bus rows to the Ledger format."""

from __future__ import annotations

import json
import sqlite3
import time

import msgspec

from tinyrl.types import Checkpoint, Cmd, Op, Reply, Run

SCHEMA_VERSION = 12


def run_row(row: dict) -> dict:
  run = row["record"]
  snapshot = row["snap"][1] if row["snap"] else None
  if not row["live"]:
    status = "deleted"
  elif snapshot:
    status = "saved"
  elif row["pos"]:
    status = "live" if row["owner"] else "lost"
  else:
    status = "fresh"
  return {
    "created": run.pop("created"),
    "run": run,
    "owner": row["owner"],
    "status": status,
    "snapshot": snapshot,
    "clients": row["clients"],
    "counters": row["counters"],
    "deleted_at": time.time() if status == "deleted" else 0.0,
  }


def command_row(conn: sqlite3.Connection, key: str, row: dict) -> dict:
  cmd = dict(run=row["run"], entry_id=row["eid"], op=row["op"], cost=row["cost"], body=b"")
  item = dict(cmd=cmd, seq=row["seq"])
  if cmd["op"] == "load_weights":
    body = conn.execute("SELECT v FROM kv WHERE ns='blobs' AND k=?", (f"c:{key}",)).fetchone()
    try:
      uri = json.loads(body[0])["uri"]
      if isinstance(uri, str):
        item["uri"] = uri
    except (ValueError, TypeError, KeyError):
      pass  # Invalid input will fail the request when it reaches the queue head.
  if assignment := row.get("assignment"):
    turn = msgspec.msgpack.decode(assignment)
    item["owner"] = [turn["worker"], row["node"], row["boot"]]
    item.update(snapshot=turn["args"].get("saved"), version=turn["args"].get("version"), block=turn["gpus"])
  return item


def schema_version(conn: sqlite3.Connection) -> int:
  version = conn.execute("PRAGMA user_version").fetchone()[0]
  if version not in (0, 1, 3, 10, 11, SCHEMA_VERSION):
    raise ValueError(f"unsupported ledger database version {version}")
  return version


def upgrade_bus(conn: sqlite3.Connection) -> None:
  for ns in ("runs", "cmds", "checkpoints"):
    for key, raw in conn.execute("SELECT k,v FROM kv WHERE ns=?", (ns,)).fetchall():
      row = msgspec.msgpack.decode(raw)
      if ns == "runs" and "record" in row:
        row = run_row(row)
      elif ns == "cmds" and "eid" in row:
        row = command_row(conn, key, row)
      elif ns == "checkpoints" and "tinker_path" in row:
        row = Checkpoint(
          key,
          row["version"],
          row["size_bytes"],
          row["time"],
          row["expires_at"],
          row["owned"],
          {"legacy_header": True},
        )
      else:
        continue
      conn.execute("UPDATE kv SET v=? WHERE ns=? AND k=?", (msgspec.msgpack.encode(row), ns, key))


def import_pr139(conn: sqlite3.Connection) -> None:
  """Translate the normalized version-3 tables using the same transaction as the schema switch."""

  def put(namespace, key, value):
    conn.execute("INSERT INTO kv VALUES (?,?,?)", (namespace, key, msgspec.msgpack.encode(value)))

  def rows(table, columns="*"):
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute(f"SELECT {columns} FROM {table}")

  def owner(row):
    return tuple(row[k] for k in ("owner_wid", "owner_node", "owner_boot")) if row["owner_wid"] is not None else None

  for s in rows("sessions"):
    fields = {k: s[k] for k in ("created", "seen", "project_id", "display_name", "finish_reason")}
    put(
      "sessions",
      s["id"],
      fields | dict(active=bool(s["active"]), metadata=json.loads(s["meta"]), user_metadata=json.loads(s["user_meta"])),
    )
  for r in rows("training_runs"):
    run = Run(
      r["id"],
      r["base_model"],
      r["rank"],
      r["session_id"],
      lora=json.loads(r["lora"]),
      exclusive=bool(r["exclusive"]),
      gpus=r["gpus"],
      account=r["account"],
    )
    fields = {k: r[k] for k in ("created", "status", "snapshot", "deleted_at")}
    counters = {k: r[k] for k in ("steps", "failed", "cmds", "tokens", "busy_ms", "wait_ms")}
    put("runs", run.id, fields | dict(run=run, owner=owner(r), counters=counters))
  for c in rows(
    "commands", "seq,id,run_id,op,cost,uri,stab,owner_wid,owner_node,owner_boot,claimed_at,gpus,snapshot,version"
  ):
    rid, cid = c["run_id"], c["id"]
    cmd = Cmd(
      rid,
      cid.removeprefix(rid + "/"),
      Op(c["op"]),
      b"",
      c["cost"],
      msgspec.msgpack.decode(c["stab"]) if c["stab"] else None,
    )
    fields = {k: c[k] for k in ("seq", "uri", "claimed_at", "snapshot", "version")}
    put("cmds", cid, fields | dict(cmd=cmd, owner=owner(c), block=tuple(int(g) for g in c["gpus"].split(",") if g)))
  conn.execute("INSERT INTO kv SELECT 'blobs','c:'||id,body FROM commands")
  for c in rows("checkpoints"):
    meta = json.loads(c["meta"])
    if c["public"] or "public" in meta:
      meta["public"] = bool(c["public"])
    for field, col in (("base", "base_model"), ("project_id", "project_id")):
      if c[col] is not None:
        meta[field] = c[col]
    put(
      "checkpoints",
      c["uri"],
      Checkpoint(c["uri"], c["version"], c["size"], c["time"], c["expires_at"], bool(c["owned"]), meta),
    )
  for key, expires, data in conn.execute("SELECT id,expires,data FROM replies"):
    msgspec.msgpack.decode(data, type=Reply)
    conn.execute("INSERT INTO history VALUES (?,?,?)", ("r:" + key, expires, data))
  for run, seq, req, expires in conn.execute("SELECT run_id,seq_id,req_id,expires FROM dedup"):
    conn.execute("INSERT INTO history VALUES (?,?,?)", (f"s:{run}:{seq}", expires, msgspec.msgpack.encode(req)))
  accounts = list(rows("accounts"))
  put("meta", "service", {r["id"]: r["service"] for r in accounts})
  put(
    "meta",
    "plan",
    {k: {r["id"]: r[col] for r in accounts} for k, col in (("lag", "lag"), ("seen", "seen"), ("weights", "weight"))},
  )
  live_boots = conn.execute(
    "SELECT owner_node,owner_boot FROM training_runs WHERE status != 'deleted' AND owner_node IS NOT NULL "
    "UNION SELECT owner_node,owner_boot FROM commands WHERE owner_node IS NOT NULL"
  )
  put("meta", "live_boots", dict(live_boots))
  put("meta", "expired_boots", [row[0] for row in conn.execute("SELECT boot_id FROM fenced ORDER BY seq")])
  put(
    "meta", "seq", conn.execute("SELECT COALESCE(MAX(seq),0) FROM sqlite_sequence WHERE name='commands'").fetchone()[0]
  )
  conn.execute("INSERT INTO kv SELECT 'custom_losses',id,data FROM custom_losses")
  conn.execute(
    "INSERT INTO stability SELECT seq_id,json_array(ref,offset,length),expires,start_byte FROM old_stability"
  )
  for table in (
    "sessions",
    "training_runs",
    "commands",
    "checkpoints",
    "replies",
    "dedup",
    "accounts",
    "fenced",
    "custom_losses",
    "old_stability",
  ):
    conn.execute(f"DROP TABLE {table}")


def upgrade(conn: sqlite3.Connection, pragmas: str, ddl: str) -> None:
  schema_version(conn)  # Reject unsupported files before touching their schema or journal mode.
  deadline = time.monotonic() + 5
  while True:
    try:
      conn.executescript(pragmas)
      break
    except sqlite3.OperationalError as e:
      if e.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
        raise
      time.sleep(0.01)
  with conn:
    conn.execute("BEGIN IMMEDIATE")
    version = schema_version(conn)  # A concurrent first open may have completed the migration.
    if version == SCHEMA_VERSION:
      return
    if version == 3:
      conn.execute("ALTER TABLE stability RENAME TO old_stability")
    for statement in ddl.strip().rstrip(";").split(";"):
      conn.execute(statement)
    if version == 0:
      upgrade_bus(conn)
    if version == 3:
      import_pr139(conn)
    else:
      # Legacy results split their metadata and body over two KV entries. Read one body at a time.
      query = "SELECT m.k,m.v,b.v FROM kv m JOIN kv b ON b.ns='blobs' AND b.k='r:'||m.k WHERE m.ns='replies'"
      for key, header, body in conn.execute(query):
        ok, content, expires = msgspec.msgpack.decode(header)[:3]
        conn.execute(
          "INSERT INTO history VALUES (?,?,?)", ("r:" + key, expires, msgspec.msgpack.encode(Reply(ok, content, body)))
        )
      for key, raw in conn.execute("SELECT k,v FROM kv WHERE ns='seen'"):
        req, expires = msgspec.msgpack.decode(raw)
        conn.execute("INSERT INTO history VALUES (?,?,?)", ("s:" + key, expires, msgspec.msgpack.encode(req)))
      conn.execute("DELETE FROM kv WHERE ns IN ('replies','seen') OR (ns='blobs' AND k GLOB 'r:*')")
    for rid, raw in conn.execute("SELECT k,v FROM kv WHERE ns='runs'").fetchall():
      row = msgspec.msgpack.decode(raw)
      if "source" in row:
        continue
      status = row.pop("status", "fresh")
      owner, rev, snap = row.pop("owner", None), row.pop("revision", None), row.pop("snapshot", None)
      if status == "live":
        source = {"type": "OnTrainer", "owner": owner, "revision": rev} if owner else "lost"
      else:
        source = {"type": "InStore", "version": snap} if status == "saved" else status
      conn.execute("UPDATE kv SET v=? WHERE ns='runs' AND k=?", (msgspec.msgpack.encode(row | {"source": source}), rid))
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
