"""SQL queries for the SDK session, training run and checkpoint responses."""

import datetime
import json
import time
from contextlib import contextmanager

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


def session_doc(db, row, now):
  count, size = db.one(
    f"""SELECT count(*), coalesce(sum(c.size), 0)
        FROM training_runs r JOIN checkpoints c ON c.run_id=r.id
        WHERE r.session_id=:session AND {VISIBLE_CHECKPOINT}""",
    {"session": row.id, "now": now},
  )
  status = {"type": "active"}
  if not row.active:
    reason = row.finish_reason if row.finish_reason in ("interrupted", "errored") else "success"
    status = {"type": "client_finished", "detail": None, "reason": {"type": reason}}
  return {
    "session_id": row.id,
    "created_at": iso(row.page_time),
    "owner": "local",
    "display_name": row.display_name,
    "status": status,
    "project_id": row.project_id or "default",
    "user_metadata": stored_metadata(row.user_meta, row.meta),
    "checkpoints_count": count,
    "checkpoint_storage_bytes": size,
  }


def register_search_functions(conn):
  def matches(actual, wanted):
    return all((actual or {}).get(k) == v for k, v in msgspec.json.decode(wanted).items())

  def session_matches(user, tags, wanted):
    return matches(stored_metadata(user, tags), wanted)

  def checkpoint_matches(meta, wanted, has_session):
    metadata = msgspec.json.decode(meta).get("user_metadata")
    if has_session and (metadata is None or metadata == {}):
      return None  # This checkpoint inherits its session's metadata.
    return matches(metadata, wanted)

  conn.create_function("micros", 1, lambda x: round(x, 6), deterministic=True)
  conn.create_function("session_matches", 3, session_matches)
  conn.create_function("checkpoint_matches", 3, checkpoint_matches)


@contextmanager
def read_snapshot(db):
  """All parts of an SDK resource see the same SQLite commit."""
  if db.in_transaction:
    yield
    return
  db.execute("BEGIN")
  try:
    yield
  finally:
    db.rollback()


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


def search_page(db, sql, params, filters, request, cursor_key):
  """The query supplies page_time and page_id in the order of its SQLite index."""
  for i, (column, values) in enumerate(filters.items()):
    if values is None or values == []:
      continue
    param = f"filter{i}"
    params[param] = json.dumps(values if isinstance(values, list) else [values])
    sql += f" AND {column} IN (SELECT value FROM json_each(:{param}))"

  if cursor := request.get("cursor"):
    params["before"] = round(datetime.datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6)
    params["last_id"] = cursor[cursor_key]
    sql += " AND (page_time, page_id) < (:before, :last_id)"

  limit = max(1, int(request.get("limit") or 50))
  params["count"] = limit + 1
  rows = db.execute(sql + " ORDER BY page_time DESC, page_id DESC LIMIT :count", params).fetchall()
  if len(rows) <= limit:
    return rows, None
  rows.pop()
  last = rows[-1]
  return rows, {
    "last_created_at": datetime.datetime.fromtimestamp(last.page_time, datetime.UTC).isoformat(),
    cursor_key: last.page_id,
  }


def search_sessions(db, request):
  sql = "SELECT s.*, micros(s.created) AS page_time, s.id AS page_id FROM sessions s WHERE 1"
  params = {}
  if metadata := request.get("user_metadata"):
    sql += " AND session_matches(s.user_meta, s.meta, :metadata)"
    params["metadata"] = msgspec.json.encode(metadata)
  active = {"active": 1, "client_finished": 0}
  statuses = [active.get(str(s.get("type"))) for s in request.get("statuses") or () if isinstance(s, dict)]
  filters = {
    "s.id": request.get("session_id") or None,
    "s.display_name": request.get("display_name"),
    "s.project_id": request.get("project_ids"),
    "(s.active = 1)": statuses,
  }
  now = time.time()
  with read_snapshot(db):
    rows, cursor = search_page(db, sql, params, filters, request, "last_session_id")
    return {"sessions": [session_doc(db, row, now) for row in rows], "next_cursor": cursor}


def search_checkpoints(db, request):
  sql = "SELECT c.*, micros(c.time) AS page_time, c.uri AS page_id FROM checkpoints c"
  filters = {"c.kind": request.get("checkpoint_type") or None, "c.base_model": request.get("base_models")}
  projects, metadata = request.get("project_ids"), request.get("user_metadata")
  if (projects is not None and projects != []) or metadata:
    sql += " LEFT JOIN training_runs r ON r.id=c.run_id LEFT JOIN sessions s ON s.id=r.session_id"
    filters["coalesce(nullif(c.project_id,''),s.project_id,'default')"] = projects
  sql += f" WHERE {VISIBLE_CHECKPOINT}"
  now = time.time()
  params = {"now": now}
  if metadata:
    # SQLite computes the matching session IDs once, on the first checkpoint that inherits metadata.
    sql += """ AND coalesce(
      checkpoint_matches(c.meta, :metadata, s.id IS NOT NULL),
      s.id IN (SELECT id FROM sessions WHERE session_matches(user_meta, meta, :metadata))
    )"""
    params["metadata"] = msgspec.json.encode(metadata)
  rows, cursor = search_page(db, sql, params, filters, request, "last_checkpoint_uuid")
  return {"checkpoints": [checkpoint_doc(row, now) for row in rows], "next_cursor": cursor}
