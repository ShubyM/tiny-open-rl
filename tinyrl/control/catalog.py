"""SQLite projections of the canonical session, model and checkpoint records."""

import datetime
import json
import time
import uuid
from contextlib import ExitStack, contextmanager

import msgspec

from tinyrl.types import LORA_TARGETS, Checkpoint, Run, parse_uri

KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}


def iso(t):
  return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat() if t else None


def user_metadata(user, tags):
  return {str(k): str(v) for k, v in (user or tags or {}).items()} or None


VISIBLE = "(c.expires_at IS NULL OR c.expires_at>:now)"
CHECKPOINT_ID = "substr(c.uri,length(c.run_id)+11)"  # The path following tinker://<run>/.


def stored_metadata(user, tags):
  return user_metadata(msgspec.json.decode(user), msgspec.json.decode(tags)) if user is not None else None


def checkpoint_from_row(row):
  meta = json.loads(row.meta)
  if row.public or "public" in meta:
    meta["public"] = bool(row.public)
  if row.base_model is not None:
    meta["base"] = row.base_model
  if row.project_id is not None:
    meta["project_id"] = row.project_id
  return Checkpoint(row.uri, row.version, row.size, row.time, row.expires_at, bool(row.owned), meta)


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


def register_catalog_functions(conn):
  conn.create_function("micros", 1, lambda x: round(x, 6), deterministic=True)

  def matches(actual, wanted):
    return all((actual or {}).get(k) == v for k, v in msgspec.json.decode(wanted).items())

  conn.create_function("matches", 2, lambda raw, wanted: matches(msgspec.json.decode(raw), wanted))
  conn.create_function("session_matches", 3, lambda user, tags, wanted: matches(stored_metadata(user, tags), wanted))


@contextmanager
def snapshot(db):
  """All parts of an SDK resource see the same SQLite commit."""
  with ExitStack() as cleanup:
    if not db.in_transaction:
      db.execute("BEGIN")
      cleanup.callback(db.rollback)
    yield


@contextmanager
def page(db, fields, source, order, params, limit, offset):
  with snapshot(db):
    n = db.execute("SELECT count(*) " + source, params).fetchone()[0]
    lo, hi, _ = slice(offset, offset + max(0, limit)).indices(n)
    rows = db.execute(
      f"SELECT {fields} {source} ORDER BY {order} LIMIT :n OFFSET :skip", params | {"n": max(0, hi - lo), "skip": lo}
    )
    yield rows, {"total_count": n, "offset": offset, "limit": limit}


class Catalog:
  """Durable SDK resources share the native SQLite rows used by training and checkpoint publication."""

  def __init__(self, db, samplers):
    self.db, self.samplers = db, samplers

  def training_runs(self, run_id=None, project=None, limit=20, offset=0):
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
    with page(self.db, fields, source, "r.created DESC,r.id", params, limit, offset) as (rows, cursor):
      runs = [dict(r) for r in rows]
      links = ("last_checkpoint", "last_sampler_checkpoint")
      uris = [r[k] for r in runs for k in links if r[k]]
      found = self.db.sql(
        "SELECT c.* FROM checkpoints c WHERE c.uri IN (SELECT value FROM json_each(?))",
        (json.dumps(uris),),
      )
      checkpoints = {r.uri: checkpoint_doc(r, now) for r in found}
      for r in runs:
        r.update(
          is_lora=bool(r["is_lora"]),
          corrupted=bool(r["corrupted"]),
          last_request_time=iso(r["last_request_time"] or now),
        )
        r["user_metadata"] = stored_metadata(r.pop("user_meta"), r.pop("meta"))
        for key in links:
          r[key] = checkpoints.get(r[key])
      return {"training_runs": runs, "cursor": cursor}

  def checkpoints(self, run=None, limit=100, offset=0):
    params = {"run": run, "now": time.time()}
    source = f"FROM checkpoints c WHERE {VISIBLE}"
    if run is not None:
      rows = self.checkpoint_rows(run, now=params["now"])
      return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows]}
    with page(self.db, "c.*", source, "c.time DESC,c.uri DESC", params, limit, offset) as (rows, cursor):
      return {"checkpoints": [checkpoint_doc(r, params["now"]) for r in rows], "cursor": cursor}

  def search(self, kind, q):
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
      uid, t, columns = "c.uri", "micros(c.time)", "c.*"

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
    rows = self.db.execute(sql, args).fetchall()
    more = None
    if len(rows) == args["limit"]:
      rows.pop()
      last = rows[-1]
      timestamp = round(last.created_at if sessions else last.time, 6)
      more = {
        clock: last.session_id if sessions else last.uri,
        "last_created_at": datetime.datetime.fromtimestamp(timestamp, datetime.UTC).isoformat(),
      }
    documents = [session_doc(r) for r in rows] if sessions else [checkpoint_doc(r, args["now"]) for r in rows]
    return {kind: documents, "next_cursor": more}

  def add_trainer(self, run, created=None, status="fresh"):
    fields = vars(run) | {"created": created or time.time(), "status": status, "lora": json.dumps(run.lora)}
    self.db.sql(
      """INSERT OR IGNORE INTO training_runs(id,base_model,rank,session_id,lora,exclusive,gpus,account,created,status)
      VALUES(:id,:base,:rank,:session,:lora,:exclusive,:gpus,:account,:created,:status)""",
      fields,
    )

  def heartbeat_session(self, sid, metadata=None, *, project_id=None, display_name=None, user_metadata=None):
    now = time.time()
    self.db.sql(
      """INSERT INTO sessions(id,active,seen,created,project_id,display_name,meta,user_meta)
      VALUES(:sid,1,:seen,:created,coalesce(:project,'default'),:name,coalesce(:tags,'{}'),coalesce(:user,'{}'))
      ON CONFLICT(id) DO UPDATE SET active=1,seen=:seen,finish_reason=NULL,project_id=coalesce(:project,project_id),
      display_name=coalesce(:name,display_name),meta=coalesce(:tags,meta),user_meta=coalesce(:user,user_meta)""",
      dict(
        sid=sid,
        seen=now,
        created=round(now, 6),
        project=project_id,
        name=display_name,
        tags=json.dumps(metadata) if metadata else None,
        user=json.dumps(user_metadata) if user_metadata is not None else None,
      ),
    )

  def finish_session(self, sid, reason):
    self.db.sql("UPDATE sessions SET seen=0,finish_reason=? WHERE id=? AND active", (reason or "success", sid))

  def session_ids(self, limit, offset):
    return [
      sid
      for (sid,) in self.db.sql(
        "SELECT id FROM sessions ORDER BY created DESC,id LIMIT ? OFFSET ?", (max(0, limit), max(0, offset))
      )
    ]

  def get_session(self, sid):
    with snapshot(self.db):
      if r := self.db.one("SELECT * FROM sessions WHERE id=?", (sid,)):
        trainers = [r for (r,) in self.db.sql("SELECT id FROM training_runs WHERE session_id=? ORDER BY id", (sid,))]
        samplers = sorted(r for r, row in self.samplers.items() if row.model.session == sid)
        return {k: r[k] for k in ("created", "seen", "project_id", "display_name", "finish_reason")} | dict(
          active=bool(r.active),
          session_id=sid,
          metadata=json.loads(r.meta),
          user_metadata=json.loads(r.user_meta),
          live=time.time() - r.seen < 30,
          runs=sorted(trainers + samplers),
          training_run_ids=trainers,
          sampler_ids=samplers,
        )

  def session_metadata(self, sid):
    return json.loads(r[0]) if (r := self.db.one("SELECT meta FROM sessions WHERE id=?", (sid,))) else {}

  def assign_project(self, sid, project):
    return bool(self.db.sql("UPDATE sessions SET seen=?,project_id=? WHERE id=?", (time.time(), project, sid)).rowcount)

  def put_checkpoint(self, checkpoint, run=None):
    if run is not None:
      checkpoint = checkpoint.for_run(run)
    rid, cid = parse_uri(checkpoint.uri)
    kind = cid.partition("/")[0]
    meta = checkpoint.meta
    fields = dict(
      run_id=rid,
      kind=KINDS.get(kind, kind),
      public=bool(meta.get("public")),
      base=meta.get("base"),
      project=meta.get("project_id"),
      meta=json.dumps({k: v for k, v in meta.items() if k not in ("base", "project_id") or v is None}),
    )
    self.db.sql(
      """INSERT OR REPLACE INTO checkpoints(uri,run_id,kind,version,size,time,expires_at,owned,public,base_model,project_id,meta)
         VALUES(:uri,:run_id,:kind,:version,:size,:time,:expires_at,:owned,:public,:base,:project,:meta)""",
      vars(checkpoint) | fields,
    )
    return checkpoint.uri

  def _bind_weights(self, run, checkpoint):
    self.add_trainer(run, checkpoint.time, "saved")
    return self.put_checkpoint(checkpoint, run)

  def checkpoint_rows(self, run=None, *, now=None):
    where = " AND c.run_id=:run" if run is not None else ""
    order = "c.time,c.rowid" if run is not None else "c.time DESC,c.uri DESC"
    return self.db.sql(
      f"SELECT c.* FROM checkpoints c WHERE {VISIBLE}{where} ORDER BY {order}",
      {"run": run, "now": time.time() if now is None else now},
    )

  def get_checkpoint(self, uri):
    parse_uri(uri)
    if r := self.db.one(
      "SELECT * FROM checkpoints WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (uri, time.time())
    ):
      return checkpoint_from_row(r)

  def definition(self, checkpoint):
    rid, _ = parse_uri(checkpoint.uri)
    row = self.db.one("SELECT * FROM training_runs WHERE id=?", (rid,))
    return checkpoint.definition(row.model if row else None)

  def import_weights(self, uid, request, version, size):
    lora = request.get("lora_config") or {}
    rank = int(lora.get("rank", 16))
    run = Run(str(uuid.UUID(uid)), request["base_model"], rank, lora=lora)
    meta = {
      "optimizer": False,
      "flags": {k: bool(lora.get(k, True)) for k in LORA_TARGETS},
    }
    if project := request.get("destination_project_id"):
      meta["project_id"] = project
    c = Checkpoint(f"tinker://{run.id}/external_weights/uploaded", version, size, time.time(), meta=meta)
    with self.db:
      return self._bind_weights(run, c)

  def copy_weights(self, req, ttl):
    sid, seq = req.get("session_id"), req.get("model_seq_id")
    rid = f"{sid}-{seq}" if sid and seq is not None else str(uuid.uuid4())
    with self.db:
      if (src := self.get_checkpoint(req["source_path"])) is None:
        raise LookupError(f"no checkpoint {req['source_path']}")
      _, kind = parse_uri(src.uri)
      base, rank, lora = self.definition(src)
      run = Run(rid, base, rank or 0, sid or "", lora=lora)
      uri = f"tinker://{rid}/{kind.partition('/')[0]}/copy-{uuid.uuid4().hex[:8]}"
      project = req.get("destination_project_id")
      meta = src.meta | ({"project_id": project} if project else {})
      now = time.time()
      return self._bind_weights(run, Checkpoint(uri, src.version, src.size, now, now + ttl if ttl else None, meta=meta))

  def _edit_checkpoint(self, uri, operation, values=()):
    parse_uri(uri)
    return (
      self.db.sql(
        operation + " WHERE uri=? AND (expires_at IS NULL OR expires_at>?)", (*values, uri, time.time())
      ).rowcount
      > 0
    )

  def publish_checkpoint(self, uri, public):
    return self._edit_checkpoint(
      uri,
      "UPDATE checkpoints SET public=?,meta=json_set(meta,'$.public',json(?))",
      (public, "true" if public else "false"),
    )

  def set_checkpoint_ttl(self, uri, ttl):
    return self._edit_checkpoint(uri, "UPDATE checkpoints SET expires_at=?", (time.time() + ttl if ttl else None,))

  def delete_checkpoint(self, uri):
    return self._edit_checkpoint(uri, "DELETE FROM checkpoints")

  def live_versions(self):
    with self.db:
      roots = {v for s in self.samplers.values() for v in s.streams if v}
      roots.update(
        v
        for (v,) in self.db.sql(
          """
        SELECT version FROM checkpoints UNION ALL SELECT snapshot FROM training_runs WHERE status='saved'
        UNION ALL SELECT version FROM commands UNION ALL SELECT snapshot FROM commands
        UNION ALL SELECT version FROM transfers WHERE expires>:now OR (json_type(files)='object' AND writing_draft(token))
        UNION ALL SELECT ref FROM stability WHERE typeof(ref)='text' AND expires>:now
      """,
          {"now": time.time()},
        )
        if v
      )
      for (raw,) in self.db.sql("SELECT stab FROM commands WHERE stab IS NOT NULL"):
        roots.update(ref[0] for ref in msgspec.msgpack.decode(raw).values() if not isinstance(ref, bytes))
      return sorted({v.partition("@")[0] for v in roots})
