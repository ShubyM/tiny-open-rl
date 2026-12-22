"""SQL queries for the SDK session, training run and checkpoint responses."""

import json
import time
from contextlib import contextmanager
from datetime import UTC, datetime

from msgspec.json import decode, encode


def iso(t):
  return datetime.fromtimestamp(t, UTC).isoformat() if t else None


def user_metadata(user, tags=None):
  return {str(k): str(v) for k, v in (user or tags or {}).items()} or None


VISIBLE_CHECKPOINT = "(c.expires_at IS NULL OR c.expires_at>:now)"


def stored_metadata(user, tags):
  return user_metadata(decode(user) or decode(tags)) if user is not None else None


def checkpoint_doc(row, now):
  return {
    "tinker_path": row.uri,
    "checkpoint_id": row.uri.removeprefix(f"tinker://{row.run_id}/"),
    "checkpoint_type": row.kind,
    "size_bytes": row.size,
    "time": iso(row.time or now),
    "expires_at": iso(row.expires_at),
    "public": bool(row.public),
    "base_model": row.base_model,
    "user_metadata": json.loads(row.meta).get("user_metadata"),
  }


def session_doc(row, _now):
  count, size = decode(row.checkpoints)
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
    return all((actual or {}).get(k) == v for k, v in decode(wanted).items())

  def session_matches(user, tags, wanted):
    return matches(stored_metadata(user, tags), wanted)

  def checkpoint_matches(meta, wanted, has_session):
    metadata = decode(meta).get("user_metadata")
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
    n = db.scalar("SELECT count(*) " + source, params)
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

  def latest(folder):
    return f"""(SELECT c.uri FROM checkpoints c INDEXED BY sdk_checkpoint_owner
      WHERE c.run_id=r.id AND instr(c.uri,'tinker://'||r.id||'/{folder}/')=1 AND {VISIBLE_CHECKPOINT}
      ORDER BY c.time DESC,{tie_break} LIMIT 1)"""

  fields = f"""r.id,r.base_model,r.account,r.rank,r.status,r.owner_wid,r.created,s.user_meta,s.meta,
    {latest("weights")} AS weights,{latest("sampler_weights")} AS sampler"""
  with page(db, fields, source, "r.created DESC,r.id", params, limit, offset) as (rows, cursor):
    # Fetch metadata for the whole page in the same read transaction.
    rows = rows.fetchall()
    uris = [uri for row in rows for uri in (row.weights, row.sampler) if uri]
    query = "SELECT c.* FROM checkpoints c WHERE uri IN (SELECT value FROM json_each(?))"
    docs = {c.uri: checkpoint_doc(c, now) for c in db.sql(query, (json.dumps(uris),))} if uris else {}
    runs = [
      {
        "training_run_id": row.id,
        "base_model": row.base_model,
        "model_owner": row.account or "local",
        "is_lora": row.rank > 0,
        "lora_rank": row.rank or None,
        "corrupted": row.status == "lost" or (row.status == "live" and row.owner_wid is None),
        "last_request_time": iso(row.created or now),
        "last_checkpoint": docs.get(row.weights),
        "last_sampler_checkpoint": docs.get(row.sampler),
        "user_metadata": stored_metadata(row.user_meta, row.meta),
      }
      for row in rows
    ]
    return {"training_runs": runs, "cursor": cursor}


def checkpoints(db, run=None, limit=100, offset=0):
  now = time.time()
  if run is not None:
    query = f"SELECT c.* FROM checkpoints c WHERE {VISIBLE_CHECKPOINT} AND c.run_id=:run ORDER BY c.time,c.rowid"
    return {"checkpoints": [checkpoint_doc(r, now) for r in db.sql(query, {"run": run, "now": now})]}
  source = f"FROM checkpoints c WHERE {VISIBLE_CHECKPOINT}"
  with page(db, "c.*", source, "c.time DESC,c.uri DESC", {"now": now}, limit, offset) as (rows, cursor):
    return {"checkpoints": [checkpoint_doc(r, now) for r in rows], "cursor": cursor}


def search_page(db, request, sql, filters, resource, cursor_key, document):
  """The query supplies page_time and page_id in the order of its SQLite index."""
  params = {"now": time.time()}
  if metadata := request.get("user_metadata"):
    params["metadata"] = encode(metadata)
  for i, (column, values) in enumerate(filters.items()):
    if values in (None, []):
      continue
    param = f"filter{i}"
    params[param] = json.dumps(values if isinstance(values, list) else [values])
    sql += f" AND {column} IN (SELECT value FROM json_each(:{param}))"

  if cursor := request.get("cursor"):
    params["before"] = round(datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6)
    params["last_id"] = cursor[cursor_key]
    sql += " AND (page_time, page_id) < (:before, :last_id)"

  limit = max(1, int(request.get("limit") or 50))
  params["count"] = limit + 1
  rows = db.sql(sql + " ORDER BY page_time DESC, page_id DESC LIMIT :count", params).fetchall()
  cursor = None
  if len(rows) > limit:
    rows.pop()
    last = rows[-1]
    created = datetime.fromtimestamp(last.page_time, UTC).isoformat()
    cursor = {"last_created_at": created, cursor_key: last.page_id}
  return {resource: [document(row, params["now"]) for row in rows], "next_cursor": cursor}


def search_sessions(db, request):
  # Read both aggregates from a single indexed scan per page row in this query's snapshot.
  sql = f"""SELECT s.*, micros(s.created) AS page_time, s.id AS page_id,
    (SELECT json_array(count(*),coalesce(sum(c.size),0))
     FROM training_runs r JOIN checkpoints c ON c.run_id=r.id
     WHERE r.session_id=s.id AND {VISIBLE_CHECKPOINT}) AS checkpoints
    FROM sessions s WHERE 1"""
  if request.get("user_metadata"):
    sql += " AND session_matches(s.user_meta, s.meta, :metadata)"
  active = {"active": 1, "client_finished": 0}
  statuses = [active.get(str(s.get("type"))) for s in request.get("statuses") or () if isinstance(s, dict)]
  filters = {
    "s.id": request.get("session_id") or None,
    "s.display_name": request.get("display_name"),
    "s.project_id": request.get("project_ids"),
    "(s.active = 1)": statuses,
  }
  return search_page(db, request, sql, filters, "sessions", "last_session_id", session_doc)


def search_checkpoints(db, request):
  sql = "SELECT c.*, micros(c.time) AS page_time, c.uri AS page_id FROM checkpoints c"
  filters = {"c.kind": request.get("checkpoint_type") or None, "c.base_model": request.get("base_models")}
  projects, metadata = request.get("project_ids"), request.get("user_metadata")
  if projects not in (None, []) or metadata:
    sql += " LEFT JOIN training_runs r ON r.id=c.run_id LEFT JOIN sessions s ON s.id=r.session_id"
    filters["coalesce(nullif(c.project_id,''),s.project_id,'default')"] = projects
  sql += f" WHERE {VISIBLE_CHECKPOINT}"
  if metadata:
    # SQLite computes the matching session IDs once, on the first checkpoint that inherits metadata.
    sql += """ AND coalesce(
      checkpoint_matches(c.meta, :metadata, s.id IS NOT NULL),
      s.id IN (SELECT id FROM sessions WHERE session_matches(user_meta, meta, :metadata))
    )"""
  return search_page(db, request, sql, filters, "checkpoints", "last_checkpoint_uuid", checkpoint_doc)
