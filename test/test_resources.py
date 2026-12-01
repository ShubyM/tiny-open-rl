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
from tinyrl.control.ledger import Ledger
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

  async def test_page_count_and_docs_survive_a_concurrent_delete(self):
    other = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(other.aclose)
    checkpoint = Checkpoint("tinker://r/weights/model", "v", 7, 100.0)
    with self.db.db:
      self.db.put_checkpoint(checkpoint)

    changed = []

    def remove_after_count(query):
      if not changed and query.startswith("SELECT json_object") and "FROM checkpoints" in query:
        changed.append(other.delete_checkpoint(checkpoint.uri))

    self.db.db.set_trace_callback(remove_after_count)
    try:
      page = (await self.http.get("checkpoints")).json()
    finally:
      self.db.db.set_trace_callback(None)
    self.assertEqual(changed, [True])
    self.assertEqual(page["cursor"]["total_count"], 1)
    self.assertEqual([r["tinker_path"] for r in page["checkpoints"]], [checkpoint.uri])
    self.assertEqual((await self.http.get("checkpoints")).json()["checkpoints"], [])

  async def test_sampler_uses_the_copied_weights_definition_even_when_the_destination_run_exists(self):
    producer = Run("original", "adapter-base", 4, lora={"rank": 4})
    destination = Run("dest-1", "other-base", 0)
    for run in (producer, destination):
      self.db.create_run(run)
    original = Checkpoint("tinker://original/sampler_weights/source", "a" * 32, 8).for_run(producer)
    self.db.put_checkpoint(original)
    copied = await self.http.post(
      "copy_weights", json={"source_path": original.uri, "session_id": "dest", "model_seq_id": 1}
    )
    uri = copied.json()["tinker_path"]
    use = await self.http.post("create_sampling_session", json={"model_path": uri})
    sampler = self.db.model(use.json()["sampling_session_id"])
    self.assertEqual((sampler.base, sampler.spec.lora), ("adapter-base", True))
    self.assertEqual(self.db.model("dest-1"), destination)
    # Saving into an existing name prepares the producing run's sampler, before the new bytes arrive.
    await self.http.post(
      "save_weights_for_sampler", json={"model_id": "dest-1", "path": uri, "sampling_session_seq_id": 2}
    )
    candidates = [s.model for s in self.db.inbox.sessions.values() if s.model.id != sampler.id]
    [pending] = candidates
    self.assertEqual((pending.base, pending.spec.lora), ("other-base", False))

  async def test_latest_weights_respects_namespace_and_same_timestamp_insertion(self):
    self.db.create_run(Run("r", "m", 1))
    with self.db.db:
      for cid, t in (("weights/first", 10.0), ("weights/second", 10.0), ("weights", 20.0), ("training/head", 30.0)):
        checkpoint = Checkpoint(f"tinker://r/{cid}", "v", 1, t)
        self.db.put_checkpoint(checkpoint)
    run = (await self.http.get("training_runs/r")).json()
    self.assertEqual(run["last_checkpoint"]["checkpoint_id"], "weights/first")

  async def test_legacy_session_search_and_equal_timestamp_cursors(self):
    with self.db.db:
      for sid in ("z", "a"):
        self.db.heartbeat_session(sid, {"old": 2})
        self.db.sql("UPDATE sessions SET created=1,seen=1 WHERE id=?", (sid,))
      self.db.insert_model(Run("trainer", "model", 8, "a"), 1.0)
      self.db.insert_model(Run("sampler", "model", 0, "a", role=Role.SAMPLER), 1.0)
      for name in ("c", "a", "b", "expired"):
        record = Checkpoint(f"tinker://trainer/weights/path/{name}", name, 3, 10.0, 1.0 if name == "expired" else None)
        self.db.put_checkpoint(record)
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
      remote.insert_model(Run("r", "old", 4, lora={"alpha": 32}), 1.0)
      remote.insert_model(Run("sid-9", "existing", 2), 1.0)
      remote.put_checkpoint(c)
    query = {
      "source_path": c.uri,
      "session_id": "sid",
      "model_seq_id": 9,
      "destination_project_id": "P",
      "ttl_seconds": 3600,
    }
    copied = (await self.http.post("copy_weights", json=query)).json()["tinker_path"]
    self.assertEqual(self.db.model("sid-9").base, "existing")
    saved = self.db.get_checkpoint(copied)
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
    self.assertFalse(self.db.get_checkpoint(c.uri).meta["public"])
    with remote.db:
      remote.put_checkpoint(replace(remote.get_checkpoint(c.uri), expires_at=1.0))
    self.assertEqual((await self.http.get("training_runs/r/checkpoints")).json()["checkpoints"], [])
    self.assertEqual((await self.http.post(path + "/publish")).status_code, 404)
    self.assertEqual((await self.http.post("copy_weights", json=query)).status_code, 404)

  async def test_copy_waits_for_delete_and_rolls_back_on_checkpoint_failure(self):
    c = Checkpoint("tinker://train/weights/src", "version", 1, 1.0)
    with self.db.db:
      self.db.put_checkpoint(c)
    cat = self.db
    args = {"source_path": c.uri, "session_id": "dest", "model_seq_id": 7}
    self.db.db.execute(
      "CREATE TEMP TRIGGER reject BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT,'reject'); END"
    )
    with self.assertRaises(sqlite3.IntegrityError):
      cat.copy_weights(args, None)
    self.assertIsNone(self.db.model("dest-7"))
    ready, deleting, copying = (threading.Event() for _ in range(3))

    def copy():
      ledger = Ledger(str(self.path / "ledger.db"))
      try:
        ledger.db.set_trace_callback(lambda q: copying.set() if q.startswith("BEGIN") else None)
        ready.set()
        self.assertTrue(deleting.wait(5))
        return ledger.copy_weights(args, None)
      finally:
        ledger.db.close()

    with ThreadPoolExecutor(1) as pool:
      result = pool.submit(copy)
      self.assertTrue(ready.wait(5))
      with self.db.db:
        self.db.delete_checkpoint(c.uri)
        deleting.set()
        self.assertTrue(copying.wait(5))
      with self.assertRaises(LookupError):
        result.result(5)
    self.assertIsNone(self.db.model("dest-7"))

  async def test_another_gateway_cannot_collect_external_weights_during_publication(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      self.assertEqual((await self.http.put(url, content=name.encode())).status_code, 200)
    uid = links["upload_id"]
    peer = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(peer.aclose)
    reader = Store(self.store.root, str(self.path / "reader"))
    entered, resume = threading.Event(), threading.Event()
    original = self.store.fs.pipe_file

    def hold_manifest(path, data):
      entered.set()
      if not resume.wait(5):
        raise TimeoutError("collector did not run")
      return original(path, data)

    transfer = self.resources.uploads[uid]
    transfer.expires = time.time() + 0.08
    with (
      patch.object(self.store.fs, "pipe_file", side_effect=hold_manifest),
      patch("tinyrl.api.resources.PIN_RENEWAL_S", 0.05),
    ):
      finish = asyncio.create_task(self.http.post("external_weights_upload_finish", json={"upload_id": uid}))
      try:
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        version = transfer.version
        await asyncio.sleep(0.15)  # A finish already accepted may outlive its URL.
        self.assertGreater(time.time(), transfer.expires)
        self.assertIn(version, peer.live_versions())
        reader.sweep(reader.versions() - set(peer.live_versions()), 0)
      finally:
        resume.set()
      self.assertEqual((await finish).status_code, 200)
    root = Path(reader.local_folder(version)[0])
    self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, {f: f.encode() for f in links["urls"]})

  async def test_an_upload_republishes_if_a_gateway_loses_its_pin_between_renewals(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      await self.http.put(url, content=name.encode())
    uid = links["upload_id"]
    transfer = self.resources.uploads[uid]
    peer = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(peer.aclose)
    reader = Store(self.store.root, str(self.path / "reader"))
    entered, proceed = threading.Event(), threading.Event()
    publish = self.store.fs.pipe_file

    def hold_first_manifest(path, data):
      if not entered.is_set():
        entered.set()
        if not proceed.wait(5):
          raise TimeoutError("collector did not release the manifest")
      return publish(path, data)

    wall, zero, jump = time.time(), time.monotonic(), 0
    transfer.expires = wall + 1.0
    with (
      patch("time.time", lambda: wall + time.monotonic() - zero + jump),
      patch("tinyrl.api.resources.PIN_RENEWAL_S", 0.05),
      patch.object(self.store.fs, "pipe_file", side_effect=hold_first_manifest),
    ):
      finish = asyncio.create_task(self.http.post("external_weights_upload_finish", json={"upload_id": uid}))
      try:
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        old = transfer.version
        jump = 3
        self.assertNotIn(old, peer.live_versions())
        reader.sweep(reader.versions() - set(peer.live_versions()), 0)
        async with asyncio.timeout(3):
          while old not in peer.live_versions():
            await asyncio.sleep(0.005)
      finally:
        proceed.set()
      self.assertEqual((await finish).status_code, 200)
    self.assertNotEqual(transfer.version, old)
    root = Path(reader.local_folder(transfer.version)[0])
    self.assertEqual((root / "adapter_model.safetensors").read_bytes(), b"adapter_model.safetensors")

  async def test_failed_and_abandoned_transfers_expire_across_gateways(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      await self.http.put(url, content=name.encode())
    uid = links["upload_id"]
    transfer = self.resources.uploads[uid]
    peer = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(peer.aclose)
    transfer.expires = time.time() + 0.15
    with patch.object(self.store, "upload_version", side_effect=OSError("bucket offline")):
      with self.assertRaisesRegex(OSError, "bucket offline"):
        await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    old = transfer.version
    self.assertIn(old, peer.live_versions())
    # The other gateway can expire reservations after a crashed uploader's last renewal, with no owner cleanup.
    self.db.db.pin_transfer("abandoned", "a" * 32, transfer.expires)
    self.assertIn("a" * 32, peer.live_versions())
    await asyncio.sleep(0.16)
    self.assertNotIn(old, peer.live_versions())
    self.assertNotIn("a" * 32, peer.live_versions())
    peer.gc_due = 0
    peer.maintain()
    self.assertEqual(peer.one("SELECT COUNT(*) FROM transfers")[0], 0)

  async def test_replacing_an_upload_after_failure_preserves_the_prior_immutable_files(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    uid = links["upload_id"]
    files = links["urls"]
    for name, url in files.items():
      await self.http.put(url, content=name.encode())
    transfer = self.resources.uploads[uid]
    self.assertNotIn(self.store.objects, transfer.folder.parents)
    with patch.object(self.store, "upload_version", side_effect=OSError("bucket offline")):
      with self.assertRaises(OSError):
        await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    name = "adapter_model.safetensors"
    old = transfer.version
    original = self.store.objects / old / name
    self.assertTrue(original.samefile(transfer.folder / name))
    self.assertEqual((await self.http.put(files[name], content=b"replacement")).status_code, 200)
    self.assertEqual(original.read_bytes(), name.encode())
    self.assertNotIn(old, self.db.live_versions())
    with patch("tinyrl.storage.store.os.link", side_effect=OSError("hard links unavailable")):
      result = await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    self.assertEqual(result.status_code, 200, result.text)
    self.assertNotEqual(transfer.version, old)
    self.assertEqual((self.store.objects / transfer.version / name).read_bytes(), b"replacement")

  async def test_upload_publish_retry_survives_cancellation_sweep_and_cache_eviction(self):
    upload = (
      await self.http.post("external_weights_upload_start", json={"base_model": "base", "lora_config": {"rank": 7}})
    ).json()
    uid = upload["upload_id"]
    finish = {"upload_id": uid}
    transfer = self.resources.uploads[uid]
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
    self.assertEqual(set(self.db.live_versions()), {version})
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
    self.assertEqual(self.db.one("SELECT count(*) FROM checkpoints")[0], 1)
    checkpoint = self.db.get_checkpoint(result["tinker_path"])
    self.assertEqual(checkpoint.size, sum(map(len, upload["urls"])))
    self.assertEqual(checkpoint.version, version)
    self.assertEqual((await self.http.put(upload["urls"]["adapter_config.json"], content=b"later")).status_code, 409)
    run_id = result["tinker_path"].split("/")[2]
    shutil.rmtree(self.store.objects / version)
    with patch.object(self.store.fs, "get_file", side_effect=AssertionError("listing must not download model tensors")):
      links = (
        await self.http.get(f"training_runs/{run_id}/checkpoints/external_weights/uploaded/external_weights_urls")
      ).json()["urls"]
    self.assertFalse((self.store.objects / version).exists())
    download = links["adapter_model.safetensors"]
    peer = Ledger(str(self.path / "ledger.db"))
    self.addAsyncCleanup(peer.aclose)
    self.assertTrue(peer.delete_checkpoint(result["tinker_path"]))
    reader.sweep(reader.versions() - set(peer.live_versions()), 0)
    self.assertEqual(set(self.db.live_versions()), {version})
    data = await self.http.get(download, headers={"range": "bytes=0-3"})
    self.assertEqual((data.status_code, data.content), (206, b"adap"))
    self.assertEqual((await self.http.get(download.rsplit("/", 1)[0] + "/unknown")).status_code, 404)
    self.resources.collect(float("inf"))
    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app(peer, store=reader)), base_url="http://test/api/v1/"
    ) as other:
      resumed = await other.get(download, headers={"range": "bytes=4-7"})
      self.assertEqual((resumed.status_code, resumed.content), (206, b"ter_"))
      with patch("time.time", return_value=time.time() + 7200):
        self.assertEqual(set(peer.live_versions()), set())
        self.assertEqual((await other.get(download)).status_code, 404)
    self.assertEqual((await self.http.post("external_weights_upload_finish", json=finish)).status_code, 404)
