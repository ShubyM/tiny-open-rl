"""SQLite projections of the canonical session, model and checkpoint records."""

import datetime
import json
import time
from contextlib import ExitStack, contextmanager

import msgspec

KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}


def iso(t):
  return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat() if t else None


def user_metadata(user, tags):
  return {str(k): str(v) for k, v in (user or tags or {}).items()} or None


VISIBLE = "(c.expires_at IS NULL OR c.expires_at>:now)"
CHECKPOINT_ID = "substr(c.uri,length(c.run_id)+11)"  # The path following tinker://<run>/.
CHECKPOINT_FIELDS = f"""c.uri AS tinker_path,{CHECKPOINT_ID} AS checkpoint_id,
  c.kind AS checkpoint_type,c.size AS size_bytes,c.time,c.expires_at,c.public,c.base_model,c.meta->'user_metadata' AS user_metadata"""


def stored_metadata(user, tags):
  return user_metadata(msgspec.json.decode(user), msgspec.json.decode(tags)) if user is not None else None


def checkpoint_doc(row, now):
  doc = dict(row)
  doc["time"] = iso(doc["time"] or now)
  doc["expires_at"] = iso(doc["expires_at"])
  doc["public"] = bool(doc["public"])
  doc["user_metadata"] = msgspec.json.decode(doc["user_metadata"]) if doc["user_metadata"] else None
  return doc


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


def index_catalog(conn):
  conn.create_function("micros", 1, lambda x: round(x, 6), deterministic=True)

  def matches(actual, wanted):
    return all((actual or {}).get(k) == v for k, v in msgspec.json.decode(wanted).items())

  conn.create_function("matches", 2, lambda raw, wanted: matches(msgspec.json.decode(raw), wanted))
  conn.create_function("session_matches", 3, lambda user, tags, wanted: matches(stored_metadata(user, tags), wanted))


@contextmanager
def page(db, fields, source, order, params, limit, offset):
  """The count, page and its latest-checkpoint lookups share one read snapshot."""
  with ExitStack() as cleanup:
    if not db.in_transaction:
      db.execute("BEGIN")
      cleanup.callback(db.rollback)
    n = db.execute("SELECT count(*) " + source, params).fetchone()[0]
    lo, hi, _ = slice(offset, offset + max(0, limit)).indices(n)
    rows = db.execute(
      f"SELECT {fields} {source} ORDER BY {order} LIMIT :n OFFSET :skip", params | {"n": max(0, hi - lo), "skip": lo}
    )
    yield rows, {"total_count": n, "offset": offset, "limit": limit}


def training_runs(ledger, run_id=None, project=None, limit=20, offset=0):
  source = "FROM training_runs r LEFT JOIN sessions s ON s.id=r.session_id"
  now = time.time()
  params = {"run": run_id, "project": project, "now": now}
  if run_id:
    source += " WHERE r.id=:run"
  elif project:
    source += f""" WHERE coalesce(s.project_id,(SELECT c.project_id FROM checkpoints c WHERE c.run_id=r.id
      AND c.project_id!='' AND {VISIBLE} ORDER BY c.time DESC,c.uri DESC LIMIT 1),'default')=:project"""

  def latest(kind):
    tie = "c.rowid" if run_id else "c.uri DESC"
    return f"""(SELECT c.uri FROM checkpoints c WHERE c.run_id=r.id AND {CHECKPOINT_ID} GLOB '{kind}/*'
             AND {VISIBLE} ORDER BY c.time DESC,{tie} LIMIT 1)"""

  fields = f"""r.id AS training_run_id,r.base_model,coalesce(nullif(r.account,''),'local') AS model_owner,
    r.rank>0 AS is_lora,nullif(r.rank,0) AS lora_rank,r.status='lost' OR (r.status='live' AND r.owner_wid IS NULL) AS corrupted,
    r.created AS last_request_time,s.user_meta,s.meta,{latest("weights")} AS last_checkpoint,{latest("sampler_weights")} AS last_sampler_checkpoint"""
  with page(ledger.db, fields, source, "r.created DESC,r.id", params, limit, offset) as (rows, cursor):
    runs = [dict(r) for r in rows]
    links = ("last_checkpoint", "last_sampler_checkpoint")
    uris = [r[k] for r in runs for k in links if r[k]]
    found = ledger.sql(
      f"SELECT {CHECKPOINT_FIELDS} FROM checkpoints c WHERE c.uri IN (SELECT value FROM json_each(?))",
      (json.dumps(uris),),
    )
    checkpoints = {r.tinker_path: checkpoint_doc(r, now) for r in found}
    for r in runs:
      r.update(
        is_lora=bool(r["is_lora"]), corrupted=bool(r["corrupted"]), last_request_time=iso(r["last_request_time"] or now)
      )
      r["user_metadata"] = stored_metadata(r.pop("user_meta"), r.pop("meta"))
      for key in links:
        r[key] = checkpoints.get(r[key])
    return {"training_runs": runs, "cursor": cursor}


def checkpoints(ledger, run=None, limit=100, offset=0):
  params = {"run": run, "now": time.time()}
  source = f"FROM checkpoints c WHERE {VISIBLE}"
  if run is not None:
    rows = ledger.sql(f"SELECT {CHECKPOINT_FIELDS} {source} AND c.run_id=:run ORDER BY c.time,c.rowid", params)
    return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows]}
  with page(ledger.db, CHECKPOINT_FIELDS, source, "c.time DESC,c.uri DESC", params, limit, offset) as (rows, cursor):
    return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows], "cursor": cursor}


def search(ledger, kind, q):
  sessions = kind == "sessions"
  clock = "last_session_id" if sessions else "last_checkpoint_uuid"
  args = {"now": time.time(), "limit": max(1, int(q.get("limit") or 50)) + 1}
  if sessions:
    source, uid, t = "sessions s INDEXED BY sdk_session_page", "s.id", "micros(s.created)"
    group = f"FROM training_runs r JOIN checkpoints c ON c.run_id=r.id WHERE r.session_id=s.id AND {VISIBLE}"
    columns = f"""s.id AS session_id,s.created AS created_at,'local' AS owner,s.display_name,s.active,s.finish_reason,
      coalesce(nullif(s.project_id,''),'default') AS project_id,s.user_meta,s.meta,(SELECT count(*) {group}) AS checkpoints_count,(SELECT coalesce(sum(c.size),0) {group}) AS checkpoint_storage_bytes"""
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
    uid, t, columns = "c.uri", "micros(c.time)", CHECKPOINT_FIELDS

    source = "checkpoints c INDEXED BY sdk_checkpoint_page LEFT JOIN training_runs r ON r.id=c.run_id LEFT JOIN sessions s ON s.id=r.session_id"
    fields = {"c.kind": q.get("checkpoint_type") or None, "c.base_model": q.get("base_models")}
    project = "coalesce(nullif(c.project_id,''),s.project_id,'default')"
    where = [VISIBLE]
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
    where.append(f"({t},{uid})<(:before,:last)")
    args.update(
      before=round(datetime.datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6), last=cursor[clock]
    )
  sql = f"SELECT {columns} FROM {source} WHERE " + " AND ".join(where) + f" ORDER BY {t} DESC,{uid} DESC LIMIT :limit"
  rows = ledger.db.execute(sql, args).fetchall()
  more = None
  if len(rows) == args["limit"]:
    rows.pop()
    last = rows[-1]
    timestamp = round(last.created_at if sessions else last.time, 6)
    more = {
      clock: last.session_id if sessions else last.tinker_path,
      "last_created_at": datetime.datetime.fromtimestamp(timestamp, datetime.UTC).isoformat(),
    }
  documents = [session_doc(r) for r in rows] if sessions else [checkpoint_doc(r, args["now"]) for r in rows]
  return {kind: documents, "next_cursor": more}
