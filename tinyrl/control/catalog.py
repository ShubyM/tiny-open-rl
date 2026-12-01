"""SDK catalog views over the sessions, runs and immutable version bindings held by the ledger."""

from __future__ import annotations

import datetime
import time
from collections import defaultdict

from tinyrl.types import Role, RunStatus, parse_uri

KINDS = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}


def iso(t):
  return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat() if t else None


def user_metadata(session):
  return {str(k): str(v) for k, v in (session.get("user_metadata") or session.get("metadata") or {}).items()} or None


def public(c):
  _, name = parse_uri(c.uri)
  prefix = name.partition("/")[0]
  return {
    "tinker_path": c.uri,
    "checkpoint_id": name,
    "checkpoint_type": KINDS.get(prefix, prefix),
    "size_bytes": c.size,
    "time": iso(c.time or time.time()),
    "expires_at": iso(c.expires_at),
    "public": bool(c.meta.get("public")),
    "base_model": c.meta.get("base"),
    "user_metadata": c.meta.get("user_metadata"),
  }


def page(key, items, limit, offset):
  return {
    key: items[offset : offset + limit] if limit > 0 else [],
    "cursor": {"offset": offset, "limit": limit, "total_count": len(items)},
  }


def search(ledger, kind, q):
  sessions = kind == "sessions"
  clock = "last_session_id" if sessions else "last_checkpoint_uuid"
  limit = max(1, int(q.get("limit") or 50))
  cursor = q.get("cursor")
  before = (
    (round(datetime.datetime.fromisoformat(cursor["last_created_at"]).timestamp(), 6), cursor[clock])
    if cursor
    else None
  )
  rows = (
    ((round(s["created"], 6), sid, s) for sid, s in ledger.sessions.items())
    if sessions
    else ((round(c.time, 6), c.uri, c) for c in ledger.visible_checkpoints())
  )
  statuses = {item.get("type") for item in q.get("statuses") or () if isinstance(item, dict)}
  result = []
  after = more = None
  for created, uid, row in sorted(rows, reverse=True):
    if before and (created, uid) >= before:
      continue
    if sessions:
      source = row
      status = "active" if source["active"] else "client_finished"
      if (statuses and status not in statuses) or (q.get("session_id") and q["session_id"] != uid):
        continue
      if q.get("display_name") is not None and q["display_name"] != source.get("display_name"):
        continue
      doc = {
        "session_id": uid,
        "created_at": iso(created),
        "owner": "local",
        "display_name": source.get("display_name"),
      }
      reason = source.get("finish_reason")
      doc["status"] = (
        {"type": status}
        if source["active"]
        else {
          "type": status,
          "detail": None,
          "reason": {"type": reason if reason in ("interrupted", "errored") else "success"},
        }
      )
      source_project = own_meta = None
    else:
      rid, cid = parse_uri(uid)
      prefix = cid.partition("/")[0]
      if q.get("checkpoint_type") and q["checkpoint_type"] != KINDS.get(prefix, prefix):
        continue
      if q.get("base_models") and row.meta.get("base") not in q["base_models"]:
        continue
      run = ledger.runs.get(rid)
      source = ledger.sessions.get(run.run.session, {}) if run else {}
      source_project, own_meta = row.meta.get("project_id"), row.meta.get("user_metadata")
    project = source_project or source.get("project_id") or "default"
    if q.get("project_ids") and project not in q["project_ids"]:
      continue
    meta = own_meta or user_metadata(source)
    if any((meta or {}).get(k) != v for k, v in (q.get("user_metadata") or {}).items()):
      continue
    if len(result) == limit:
      more = after
      break
    if sessions:
      doc.update(project_id=project, user_metadata=meta)
    else:
      doc = public(row)
    result.append(doc)
    after = {"last_created_at": iso(created), clock: uid}
  return {kind: with_totals(ledger, result) if sessions else result, "next_cursor": more}


def with_totals(ledger, sessions):
  by_sid = {s["session_id"]: s for s in sessions}
  for s in sessions:
    s.update(checkpoints_count=0, checkpoint_storage_bytes=0)
  owners = {
    rid: by_sid[row.run.session]
    for rid, row in ledger.runs.items()
    if row.run.role == Role.TRAINER and row.run.session in by_sid
  }
  for c in ledger.visible_checkpoints():
    if s := owners.get(c.uri.removeprefix("tinker://").partition("/")[0]):
      s["checkpoints_count"] += 1
      s["checkpoint_storage_bytes"] += c.size
  return sessions


def training_runs(ledger, run_id=None, project=None, limit=20, offset=0):
  files = defaultdict(list)
  for c in ledger.list_checkpoints(run_id):
    files[parse_uri(c.uri)[0]].append(c)
  rows = []
  candidates = ledger.runs.values() if run_id is None else [ledger.runs.get(run_id)]
  for row in candidates:
    if row is None or row.run.role != Role.TRAINER:
      continue
    run = row.run
    s = ledger.sessions.get(run.session) if run.session else None
    if project:
      fallback = next((c.meta["project_id"] for c in files[run.id] if c.meta.get("project_id")), "default")
      if ((s.get("project_id") or "default") if s else fallback) != project:
        continue
    rows.append(row)
  result = page("training_runs", sorted(rows, key=lambda r: (-r.created, r.run.id)), limit, offset)

  def render(row):
    run = row.run

    def latest(kind):
      prefix = f"tinker://{run.id}/{kind}/"
      c = max((c for c in files[run.id] if c.uri.startswith(prefix)), default=None, key=lambda c: c.time)
      return public(c) if c else None

    return {
      "training_run_id": run.id,
      "base_model": run.base,
      "model_owner": run.account or "local",
      "is_lora": run.rank > 0,
      "lora_rank": run.rank or None,
      "corrupted": row.status == RunStatus.LOST,
      "last_request_time": iso(row.created or time.time()),
      "last_checkpoint": latest("weights"),
      "last_sampler_checkpoint": latest("sampler_weights"),
      "user_metadata": user_metadata(ledger.sessions.get(run.session, {})),
    }

  result["training_runs"] = [render(r) for r in result["training_runs"]]
  return result
