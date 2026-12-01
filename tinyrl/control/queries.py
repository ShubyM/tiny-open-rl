"""SQL queries for the SDK session, training run and checkpoint responses."""

import datetime
import json
import time
from contextlib import ExitStack, contextmanager

import msgspec


def iso(t):
  return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat() if t else None


def user_metadata(user, tags):
  return {str(k): str(v) for k, v in (user or tags or {}).items()} or None


VISIBLE_CHECKPOINT = "(c.expires_at IS NULL OR c.expires_at>:now)"


def stored_metadata(user, tags):
  return user_metadata(msgspec.json.decode(user), msgspec.json.decode(tags)) if user is not None else None


def checkpoint_doc(row, now):
  return {
    "tinker_path": row.uri,
    "checkpoint_id": row.uri[len(row.run_id) + len("tinker:///") :],
    "checkpoint_type": row.kind,
    "size_bytes": row.size,
    "time": iso(row.time or now),
    "expires_at": iso(row.expires_at),
    "public": bool(row.public),
    "base_model": row.base_model,
    "user_metadata": msgspec.json.decode(row.meta).get("user_metadata"),
  }


def session_doc(row):
  doc = dict(row)
  reason = doc.pop("finish_reason")
  reason = reason if reason in ("interrupted", "errored") else "success"
  doc["status"] = (
    {"type": "active"} if doc.pop("active") else {"type": "client_finished", "detail": None, "reason": {"type": reason}}
  )
  doc["created_at"] = iso(round(doc["created_at"], 6))
  doc["user_metadata"] = stored_metadata(doc.pop("user_meta"), doc.pop("meta"))
  return doc


def register_search_functions(conn):
  conn.create_function("micros", 1, lambda x: round(x, 6), deterministic=True)

  def matches(actual, wanted):
    return all((actual or {}).get(k) == v for k, v in msgspec.json.decode(wanted).items())

  conn.create_function("matches", 2, lambda raw, wanted: matches(msgspec.json.decode(raw), wanted))
  conn.create_function("session_matches", 3, lambda user, tags, wanted: matches(stored_metadata(user, tags), wanted))


@contextmanager
def read_snapshot(db):
  """All parts of an SDK resource see the same SQLite commit."""
  with ExitStack() as cleanup:
    if not db.in_transaction:
      db.execute("BEGIN")
      cleanup.callback(db.rollback)
    yield


@contextmanager
def page(db, fields, source, order, params, limit, offset):
  with read_snapshot(db):
    n = db.execute("SELECT count(*) " + source, params).fetchone()[0]
    lo, hi, _ = slice(offset, offset + max(0, limit)).indices(n)
    rows = db.execute(
      f"SELECT {fields} {source} ORDER BY {order} LIMIT :n OFFSET :skip", params | {"n": max(0, hi - lo), "skip": lo}
    )
    yield rows, {"total_count": n, "offset": offset, "limit": limit}


def training_runs(db, run_id=None, project=None, limit=20, offset=0):
  source = "FROM training_runs r LEFT JOIN sessions s ON s.id=r.session_id"
  now = time.time()
  params = {"run": run_id, "project": project, "now": now}
  if run_id:
    source += " WHERE r.id=:run"
  elif project:
    source += f""" WHERE coalesce(s.project_id,(SELECT c.project_id FROM checkpoints c WHERE c.run_id=r.id
      AND c.project_id!='' AND {VISIBLE_CHECKPOINT} ORDER BY c.time DESC,c.uri DESC LIMIT 1),'default')=:project"""

  # At equal timestamps, the single-run response uses insertion order and the list uses URI order.
  tie_break = "c.rowid" if run_id else "c.uri DESC"

  def latest_checkpoint(run, folder):
    # The folder starts after tinker://<run>/. SQLite numbers characters from 1.
    checkpoint = db.one(
      f"""SELECT c.* FROM checkpoints c INDEXED BY sdk_checkpoint_owner
          WHERE c.run_id=:run AND substr(c.uri,length(:run)+11,length(:folder))=:folder
            AND {VISIBLE_CHECKPOINT}
          ORDER BY c.time DESC,{tie_break} LIMIT 1""",
      {"run": run, "folder": folder, "now": now},
    )
    return checkpoint_doc(checkpoint, now) if checkpoint else None

  fields = "r.id,r.base_model,r.account,r.rank,r.status,r.owner_wid,r.created,s.user_meta,s.meta"
  with page(db, fields, source, "r.created DESC,r.id", params, limit, offset) as (rows, cursor):
    runs = [
      {
        "training_run_id": row.id,
        "base_model": row.base_model,
        "model_owner": row.account or "local",
        "is_lora": row.rank > 0,
        "lora_rank": row.rank or None,
        "corrupted": row.status == "lost" or (row.status == "live" and row.owner_wid is None),
        "last_request_time": iso(row.created or now),
        "last_checkpoint": latest_checkpoint(row.id, "weights/"),
        "last_sampler_checkpoint": latest_checkpoint(row.id, "sampler_weights/"),
        "user_metadata": stored_metadata(row.user_meta, row.meta),
      }
      for row in rows
    ]
    return {"training_runs": runs, "cursor": cursor}


def checkpoints(db, run=None, limit=100, offset=0):
  params = {"run": run, "now": time.time()}
  source = f"FROM checkpoints c WHERE {VISIBLE_CHECKPOINT}"
  if run is not None:
    rows = db.checkpoint_rows(run, now=params["now"])
    return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows]}
  with page(db, "c.*", source, "c.time DESC,c.uri DESC", params, limit, offset) as (rows, cursor):
    return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows], "cursor": cursor}


def search(db, kind, q):
  sessions = kind == "sessions"
  cursor_id_key = "last_session_id" if sessions else "last_checkpoint_uuid"
  args = {"now": time.time(), "limit": max(1, int(q.get("limit") or 50)) + 1}
  if sessions:
    source, id_column, time_column = "sessions s INDEXED BY sdk_session_page", "s.id", "micros(s.created)"
    session_checkpoints = (
      f"FROM training_runs r JOIN checkpoints c ON c.run_id=r.id WHERE r.session_id=s.id AND {VISIBLE_CHECKPOINT}"
    )
    columns = f"""s.id AS session_id,s.created AS created_at,'local' AS owner,s.display_name,s.active,s.finish_reason,
      coalesce(nullif(s.project_id,''),'default') AS project_id,s.user_meta,s.meta,(SELECT count(*) {session_checkpoints}) AS checkpoints_count,(SELECT coalesce(sum(c.size),0) {session_checkpoints}) AS checkpoint_storage_bytes"""
    where = ["1"]
    fields = {
      "s.id": q.get("session_id") or None,
      "s.display_name": q.get("display_name"),
      "CASE s.active WHEN 1 THEN 'active' ELSE 'client_finished' END": [
        v.get("type") for v in q.get("statuses") or () if isinstance(v, dict)
      ],
    }
    project = "s.project_id"
  else:
    id_column, time_column, columns = "c.uri", "micros(c.time)", "c.*"

    source = "checkpoints c INDEXED BY sdk_checkpoint_page LEFT JOIN training_runs r ON r.id=c.run_id LEFT JOIN sessions s ON s.id=r.session_id"
    fields = {"c.kind": q.get("checkpoint_type") or None, "c.base_model": q.get("base_models")}
    project = "coalesce(nullif(c.project_id,''),s.project_id,'default')"
    where = [VISIBLE_CHECKPOINT]
  fields[project] = q.get("project_ids")
  for i, (key, val) in enumerate(fields.items()):
    if val is not None and val != []:
      args[f"p{i}"] = json.dumps(val if isinstance(val, list) else [val])
      where.append(f"{key} IN (SELECT value FROM json_each(:p{i}))")
  if wanted := q.get("user_metadata"):
    args["meta"] = msgspec.json.encode(wanted)
    if sessions:
      where.append("session_matches(s.user_meta,s.meta,:meta)")
    else:
      where.append("""CASE WHEN coalesce(c.meta->'user_metadata','null') NOT IN ('null','{}') THEN matches(c.meta->'user_metadata',:meta)
        ELSE r.session_id IN (SELECT id FROM sessions WHERE session_matches(user_meta,meta,:meta)) OR (s.id IS NULL AND matches('{}',:meta)) END""")
  if cursor := q.get("cursor"):
    where.append(f"({time_column},{id_column})<(:before,:last)")
    args.update(
      before=round(datetime.datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6),
      last=cursor[cursor_id_key],
    )
  sql = (
    f"SELECT {columns} FROM {source} WHERE "
    + " AND ".join(where)
    + f" ORDER BY {time_column} DESC,{id_column} DESC LIMIT :limit"
  )
  rows = db.execute(sql, args).fetchall()
  more = None
  if len(rows) == args["limit"]:
    rows.pop()
    last = rows[-1]
    timestamp = round(last.created_at if sessions else last.time, 6)
    more = {
      cursor_id_key: last.session_id if sessions else last.uri,
      "last_created_at": datetime.datetime.fromtimestamp(timestamp, datetime.UTC).isoformat(),
    }
  documents = [session_doc(r) for r in rows] if sessions else [checkpoint_doc(r, args["now"]) for r in rows]
  return {kind: documents, "next_cursor": more}
