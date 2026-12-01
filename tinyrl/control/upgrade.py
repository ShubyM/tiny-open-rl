"""Recognize databases that the PR139 controller itself can open, before changing their journal or schema."""

SCHEMA_VERSION = 18


def schema_version(conn):
  version = conn.execute("PRAGMA user_version").fetchone()[0]
  if version not in (0, 1, 2, 3, SCHEMA_VERSION):
    raise ValueError(f"unsupported ledger database version {version}")
  if version != SCHEMA_VERSION:
    tables = {t for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "kv" in tables and conn.execute("SELECT 1 FROM kv LIMIT 1").fetchone():
      raise ValueError("populated legacy KV database is unsupported")
    if "commands" in tables and "owner_wid" not in {r[1] for r in conn.execute("PRAGMA table_info(commands)")}:
      raise ValueError("legacy command table is incompatible with PR139")
  return version
