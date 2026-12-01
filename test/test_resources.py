import asyncio
import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from tinyrl.api.gateway import app
from tinyrl.control.ledger import Ledger, RunRow
from tinyrl.storage.store import Store
from tinyrl.types import Checkpoint, Completion, Ev, Role, Run


class TestResources(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.path = Path(tmp.name)
    self.db = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(self.db.aclose)
    self.store = Store((self.path / "bucket").as_uri(), str(self.path / "writer"))
    api = app(self.db, store=self.store)
    self.resources = api.state.resources
    self.addAsyncCleanup(self.resources.close)
    self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test/api/v1/")
    self.addAsyncCleanup(self.http.aclose)

  async def test_a_gateway_sees_another_writers_run_and_completed_future(self):
    from tinyrl.types import Op, Reply

    other = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(other.aclose)
    other.create_run(Run("external-run", "base", 2))
    req = other.submit_command("external-run", Op.CREATE_MODEL, {})
    view = await self.http.get("runs/external-run")
    self.assertEqual(view.status_code, 200, view.text)
    self.assertEqual(view.json()["queued"], 1)
    other.settle(req, None, Completion(Reply(True, "application/json", b'{"done":true}')))
    result = await self.http.post("retrieve_future", json={"request_id": req})
    self.assertEqual(result.json(), {"done": True})

  async def test_legacy_session_search_and_equal_timestamp_cursors(self):
    with self.db.db:
      for sid in ("z", "a"):
        self.db.sessions[sid] = {"created": 1.0, "active": True, "seen": 1.0, "metadata": {"old": 2}}
      self.db.runs["trainer"] = RunRow(Run("trainer", "model", 8, "a"), 1.0)
      self.db.runs["sampler"] = RunRow(Run("sampler", "model", 0, "a", role=Role.SAMPLER), 1.0)
      for name in ("c", "a", "b", "expired"):
        record = Checkpoint(f"tinker://trainer/weights/path/{name}", name, 3, 10.0, 1.0 if name == "expired" else None)
        self.db.checkpoints[record.uri] = record
    self.db.record_event(Ev.RUN_CREATED, {"run": "trainer"})
    self.db.record_event(Ev.RUN_CREATED, {"run": "other"})
    self.assertEqual((await self.http.get("sessions")).json(), {"sessions": ["a", "z"]})
    doc = (await self.http.get("sessions/a")).json()
    self.assertEqual(
      (doc["training_run_ids"], doc["sampler_ids"], doc["user_metadata"]), (["trainer"], ["sampler"], {"old": "2"})
    )
    self.assertEqual((await self.http.put("sessions/a/project", json={"project_id": "new"})).status_code, 200)
    sessions = (await self.http.post("sessions/search", json={"limit": 1})).json()
    self.assertEqual(sessions["sessions"][0]["session_id"], "z")
    second = (await self.http.post("sessions/search", json={"cursor": sessions["next_cursor"]})).json()
    self.assertEqual(
      (second["sessions"][0]["checkpoints_count"], second["sessions"][0]["checkpoint_storage_bytes"]), (3, 9)
    )
    self.assertIsNone(second["next_cursor"])
    q = {"limit": 2, "project_ids": ["new"], "user_metadata": {"old": "2"}}
    first = (await self.http.post("checkpoints/search", json=q)).json()
    self.assertEqual([c["checkpoint_id"] for c in first["checkpoints"]], ["weights/path/c", "weights/path/b"])
    last = (await self.http.post("checkpoints/search", json=q | {"cursor": first["next_cursor"]})).json()
    self.assertEqual([c["checkpoint_id"] for c in last["checkpoints"]], ["weights/path/a"])
    self.assertIsNone(last["next_cursor"])
    all_ckpts = (await self.http.get("checkpoints?limit=2&offset=1")).json()
    self.assertEqual([c["checkpoint_id"] for c in all_ckpts["checkpoints"]], ["weights/path/b", "weights/path/a"])
    link = (await self.http.get("sessions/a/trace_export")).json()["url"]
    events = (await self.http.get(link)).json()["traceEvents"]
    self.assertEqual([e["args"]["run"] for e in events], ["trainer"])
    sid = (
      await self.http.post("create_session", content=b"null", headers={"content-type": "application/json"})
    ).json()["session_id"]
    self.assertRegex(sid, r"^sess-[0-9a-f]{12}$")
    await self.http.post(f"sessions/{sid}/finish", json={"reason": {"type": "interrupted"}})
    self.db.end_session(sid)
    finished = (await self.http.post("sessions/search", json={"statuses": [{"type": "client_finished"}]})).json()
    self.assertEqual(
      finished["sessions"][0]["status"], {"type": "client_finished", "reason": {"type": "interrupted"}, "detail": None}
    )

  async def test_metadata_project_visibility_copy_and_expiry_across_connections(self):
    c = Checkpoint(
      "tinker://r/external_weights/adapter",
      "version@peer",
      9,
      2.0,
      meta={"public": True, "flags": {"train_attn": False}},
    )
    remote = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(remote.aclose)
    with remote.db:
      remote.runs["r"] = RunRow(Run("r", "old", 4, lora={"alpha": 32}), 1.0)
      remote.runs["sid-9"] = RunRow(Run("sid-9", "existing", 2), 1.0)
      remote.checkpoints[c.uri] = c
    query = {
      "source_path": c.uri,
      "session_id": "sid",
      "model_seq_id": 9,
      "destination_project_id": "P",
      "ttl_seconds": 3600,
    }
    copied = (await self.http.post("copy_weights", json=query)).json()["tinker_path"]
    self.assertEqual(self.db.runs["sid-9"].run.base, "existing")
    saved = self.db.checkpoints[copied]
    self.assertEqual(
      (saved.version, saved.meta["public"], saved.meta["rank"], saved.meta["lora_config"]["train_attn"]),
      ("version@peer", True, 4, False),
    )
    self.assertGreater(saved.expires_at, time.time() + 3500)
    search = (await self.http.post("checkpoints/search", json={"project_ids": ["P"]})).json()["checkpoints"]
    self.assertEqual([x["tinker_path"] for x in search], [copied])
    path = "training_runs/r/checkpoints/external_weights/adapter"
    self.assertEqual((await self.http.put(path + "/ttl", json={"ttl_seconds": 59})).status_code, 400)
    self.assertEqual((await self.http.delete(path + "/publish")).status_code, 200)
    self.assertFalse(self.db.checkpoints[c.uri].meta["public"])
    with remote.db:
      remote.checkpoints[c.uri] = replace(remote.checkpoints[c.uri], expires_at=1.0)
    self.assertEqual((await self.http.get("training_runs/r/checkpoints")).json()["checkpoints"], [])
    self.assertEqual((await self.http.post(path + "/publish")).status_code, 404)
    self.assertEqual((await self.http.post("copy_weights", json=query)).status_code, 404)

  async def test_copy_waits_for_delete_and_rolls_back_on_checkpoint_failure(self):
    c = Checkpoint("tinker://train/weights/src", "version", 1, 1.0)
    with self.db.db:
      self.db.checkpoints[c.uri] = c
    cat = self.db
    args = {"source_path": c.uri, "session_id": "dest", "model_seq_id": 7}
    self.db.db.conn.execute(
      "CREATE TEMP TRIGGER reject BEFORE INSERT ON kv WHEN new.ns='checkpoints' BEGIN SELECT RAISE(ABORT,'reject'); END"
    )
    with self.assertRaises(sqlite3.IntegrityError):
      cat.copy_weights(args, None)
    self.assertNotIn("dest-7", self.db.runs)
    ready, deleting, copying = (threading.Event() for _ in range(3))

    def copy():
      ledger = Ledger(str(self.path / "ledger.db"))
      try:
        ledger.db.conn.set_trace_callback(lambda q: copying.set() if q.startswith("BEGIN") else None)
        ready.set()
        self.assertTrue(deleting.wait(5))
        return ledger.copy_weights(args, None)
      finally:
        ledger.db.conn.close()

    with ThreadPoolExecutor(1) as pool:
      result = pool.submit(copy)
      self.assertTrue(ready.wait(5))
      with self.db.db:
        del self.db.checkpoints[c.uri]
        deleting.set()
        self.assertTrue(copying.wait(5))
      with self.assertRaises(LookupError):
        result.result(5)
    self.assertNotIn("dest-7", self.db.runs)

  async def test_upload_publish_retry_survives_cancellation_sweep_and_cache_eviction(self):
    upload = (
      await self.http.post("external_weights_upload_start", json={"base_model": "base", "lora_config": {"rank": 7}})
    ).json()
    uid = upload["upload_id"]
    finish = {"upload_id": uid}
    transfer = self.resources.transfers[uid]
    self.assertEqual((await self.http.post("external_weights_upload_finish", json=finish)).status_code, 400)
    for name, url in upload["urls"].items():
      self.assertEqual((await self.http.put(url, content=name.encode())).status_code, 200)
    self.assertEqual(
      (
        await self.http.put(next(iter(upload["urls"].values())).rsplit("/", 1)[0] + "/other", content=b"bad")
      ).status_code,
      400,
    )
    with patch.object(self.store, "upload_version", side_effect=OSError("bucket offline")):
      with self.assertRaisesRegex(OSError, "bucket offline"):
        await self.http.post("external_weights_upload_finish", json=finish)
    version = transfer.version
    self.assertEqual(self.resources.pins(), {version})
    reader = Store(self.store.root, str(self.path / "reader"))
    entered, proceed = threading.Event(), threading.Event()
    original = self.store.fs.pipe_file

    def hold_manifest(path, data):
      entered.set()
      if not proceed.wait(5):
        raise TimeoutError("no sweep")
      return original(path, data)

    with patch.object(self.store.fs, "pipe_file", side_effect=hold_manifest):
      first = asyncio.create_task(self.http.post("external_weights_upload_finish", json=finish))
      try:
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await first
        self.assertEqual(reader.versions(), {version})
        reader.sweep(reader.versions() - set(self.db.live_versions()), 0)
        second = asyncio.create_task(self.http.post("external_weights_upload_finish", json=finish))
      finally:
        proceed.set()
      result = (await second).json()
    self.assertEqual(result, (await self.http.post("external_weights_upload_finish", json=finish)).json())
    self.assertFalse(transfer.folder.exists())
    self.assertEqual(len(self.db.checkpoints), 1)
    checkpoint = self.db.checkpoints[result["tinker_path"]]
    self.assertEqual(checkpoint.size, sum(map(len, upload["urls"])))
    self.assertEqual(checkpoint.version, version)
    self.assertEqual((await self.http.put(upload["urls"]["adapter_config.json"], content=b"later")).status_code, 409)
    run_id = result["tinker_path"].split("/")[2]
    links = (
      await self.http.get(f"training_runs/{run_id}/checkpoints/external_weights/uploaded/external_weights_urls")
    ).json()["urls"]
    download = links["adapter_model.safetensors"]
    self.assertEqual(self.resources.pins(), {version})
    shutil.rmtree(self.store.objects / version)
    data = await self.http.get(download, headers={"range": "bytes=0-3"})
    self.assertEqual((data.status_code, data.content), (206, b"adap"))
    self.assertEqual((await self.http.get(download.rsplit("/", 1)[0] + "/unknown")).status_code, 404)
    self.resources.collect(float("inf"))
    self.assertEqual(self.resources.pins(), set())
    self.assertEqual((await self.http.get(download)).status_code, 404)
    self.assertEqual((await self.http.post("external_weights_upload_finish", json=finish)).status_code, 404)
