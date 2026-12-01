"""SQLite projections of the canonical session, model and checkpoint records."""

import datetime
import json
import time
from contextlib import ExitStack

import msgspec

KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}


def iso(t):
  return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat() if t else None


def user_metadata(s):
  return {str(k): str(v) for k, v in (s.get("user_metadata") or s.get("metadata") or {}).items()} or None


MODEL_DOC = """json_object('training_run_id',r.id,'base_model',r.base_model,
  'model_owner',coalesce(nullif(r.account,''),'local'),'is_lora',json(CASE WHEN r.rank>0 THEN 'true' ELSE 'false' END),
  'lora_rank',nullif(r.rank,0),'corrupted',json(CASE WHEN r.status='lost' OR (r.status='live' AND r.owner_wid IS NULL) THEN 'true' ELSE 'false' END),
  'last_request_time',iso(coalesce(nullif(r.created,0),:now)))"""
SESSION_DOC = """json_object('session_id',s.id,'created_at',iso(micros(s.created)),'owner','local','display_name',s.display_name,
  'status',json(CASE WHEN s.active THEN '{"type":"active"}' ELSE json_object('type','client_finished','detail',NULL,'reason',json_object('type',CASE WHEN s.finish_reason IN ('interrupted','errored') THEN s.finish_reason ELSE 'success' END)) END),
  'project_id',coalesce(nullif(s.project_id,''),'default'),'user_metadata',json(sdk_meta(s.user_meta,s.meta)))"""
WEIGHTS_DOC = """json_object('tinker_path',c.uri,'checkpoint_id',substr(c.uri,length(c.run_id)+11),'checkpoint_type',c.kind,
  'size_bytes',c.size,'time',iso(coalesce(nullif(c.time,0),:now)),'expires_at',iso(c.expires_at),'public',json(CASE c.public WHEN 0 THEN 'false' ELSE 'true' END),
  'base_model',c.base_model,'user_metadata',json(c.meta->'user_metadata'))"""
VISIBLE = "(c.expires_at IS NULL OR c.expires_at>:now)"


def index_catalog(conn):
  conn.create_function("micros", 1, lambda x: round(x, 6), deterministic=True)
  conn.create_function("iso", 1, iso)

  def sdk_meta(user, tags):
    return json.dumps(user_metadata({"user_metadata": json.loads(user), "metadata": json.loads(tags)}))

  conn.create_function("sdk_meta", 2, sdk_meta)
  conn.create_function(
    "matches",
    2,
    lambda raw, wanted: all(
      (msgspec.json.decode(raw) or {}).get(k) == v for k, v in msgspec.json.decode(wanted).items()
    ),
  )


def page(sql, kind, doc, source, order, params, limit, offset):
  with ExitStack() as cleanup:
    if not sql.in_transaction:
      cleanup.enter_context(sql)
      sql.execute("BEGIN")
    n = sql.execute("SELECT count(*) " + source, params).fetchone()[0]
    lo, hi, _ = slice(offset, offset + max(0, limit)).indices(n)
    rows = sql.execute(
      f"SELECT {doc} {source} ORDER BY {order} LIMIT :n OFFSET :skip", params | {"n": max(0, hi - lo), "skip": lo}
    )
    return {
      kind: [msgspec.json.decode(v) for (v,) in rows],
      "cursor": {"total_count": n, "offset": offset, "limit": limit},
    }


def training_runs(ledger, run_id=None, project=None, limit=20, offset=0):
  source = "FROM training_runs r LEFT JOIN sessions s ON s.id=r.session_id"
  params = {
    "run": run_id,
    "project": project,
    "now": time.time(),
    "training": "weights/",
    "sampler": "sampler_weights/",
  }
  if run_id:
    source += " WHERE r.id=:run"
  elif project:
    source += f""" WHERE coalesce(s.project_id,(SELECT c.project_id FROM checkpoints c WHERE c.run_id=+r.id
      AND c.project_id!='' AND {VISIBLE} ORDER BY c.time DESC,c.uri DESC LIMIT 1),'default')=:project"""

  def latest(kind):
    tie = "c.rowid" if run_id else "c.uri DESC"
    return f"""(SELECT {WEIGHTS_DOC} FROM checkpoints c WHERE c.run_id=+r.id AND substr(c.uri,length(c.run_id)+11,length(:{kind}))=:{kind} AND {VISIBLE}
                             ORDER BY c.time DESC,{tie} LIMIT 1)"""

  doc = f"""json_set({MODEL_DOC},'$.last_checkpoint',json({latest("training")}),'$.last_sampler_checkpoint',json({latest("sampler")}),
                  '$.user_metadata',json(CASE WHEN s.id IS NOT NULL THEN sdk_meta(s.user_meta,s.meta) END))"""
  return page(ledger.db.conn, "training_runs", doc, source, "r.created DESC,r.id", params, limit, offset)


def checkpoints(ledger, run=None, limit=100, offset=0):
  params = {"run": run, "now": time.time()}
  source = f"FROM checkpoints c WHERE {VISIBLE}"
  if run is None:
    return page(ledger.db.conn, "checkpoints", WEIGHTS_DOC, source, "c.time DESC,c.uri DESC", params, limit, offset)
  rows = ledger.db.conn.execute(f"SELECT {WEIGHTS_DOC} {source} AND c.run_id=:run ORDER BY c.time,c.rowid", params)
  return {"checkpoints": [msgspec.json.decode(v) for (v,) in rows]}


def search(ledger, kind, q):
  sessions = kind == "sessions"
  clock = "last_session_id" if sessions else "last_checkpoint_uuid"
  args = {"now": time.time(), "limit": max(1, int(q.get("limit") or 50)) + 1}
  if sessions:
    source, uid, t = "sessions s INDEXED BY sdk_session_page", "s.id", "micros(s.created)"
    group = f"FROM training_runs r JOIN checkpoints c ON c.run_id=r.id WHERE r.session_id=s.id AND {VISIBLE}"
    doc = f"json_set({SESSION_DOC},'$.checkpoints_count',(SELECT count(*) {group}),'$.checkpoint_storage_bytes',(SELECT coalesce(sum(c.size),0) {group}))"
    where = ["1"]
    fields = {
      "s.id": q.get("session_id") or None,
      "s.display_name": q.get("display_name"),
      "CASE s.active WHEN 1 THEN 'active' ELSE 'client_finished' END": [
        v.get("type") for v in q.get("statuses") or () if isinstance(v, dict)
      ],
    }
    project = "s.project_id"
    meta = "sdk_meta(s.user_meta,s.meta)"
  else:
    uid, t, doc = "c.uri", "micros(c.time)", WEIGHTS_DOC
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
      where.append(f"matches({meta},:meta)")
    else:
      where.append("""CASE WHEN coalesce(c.meta->'user_metadata','null') NOT IN ('null','{}') THEN matches(c.meta->'user_metadata',:meta)
        ELSE r.session_id IN (SELECT id FROM sessions WHERE matches(sdk_meta(user_meta,meta),:meta)) OR (s.id IS NULL AND matches('{}',:meta)) END""")
  if cursor := q.get("cursor"):
    where.append(f"({t},{uid})<(:before,:last)")
    args.update(
      before=round(datetime.datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6), last=cursor[clock]
    )
  sql = (
    f"SELECT {uid},{t},{doc} FROM {source} WHERE " + " AND ".join(where) + f" ORDER BY {t} DESC,{uid} DESC LIMIT :limit"
  )
  rows = ledger.db.conn.execute(sql, args).fetchall()
  more = None
  if len(rows) == args["limit"]:
    rows.pop()
    more = {clock: rows[-1][0], "last_created_at": iso(rows[-1][1])}
  return {kind: [msgspec.json.decode(doc) for _, _, doc in rows], "next_cursor": more}
