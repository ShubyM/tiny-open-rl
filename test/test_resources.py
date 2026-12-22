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
from tinyrl.control.controller import Controller
from tinyrl.control.samples import SamplingSession
from tinyrl.storage.store import Store
from tinyrl.types import Checkpoint, Completion, Ev, NodeStatus, Role, Run


class TestResources(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.path = Path(tmp.name)
    self.controller = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(self.controller.aclose)
    self.store = Store((self.path / "bucket").as_uri(), str(self.path / "writer"))
    api = app(self.controller, store=self.store)
    self.transfers = api.state.transfers
    self.addAsyncCleanup(self.transfers.close)
    self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test/api/v1/")
    self.addAsyncCleanup(self.http.aclose)

  async def test_a_gateway_sees_another_writers_run_and_completed_future(self):
    from tinyrl.types import Op, Reply

    other = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other.aclose)
    other.create_run(Run("external-run", "base", 2))
    req = other.submit_command("external-run", Op.CREATE_MODEL, {})
    view = await self.http.get("runs/external-run")
    self.assertEqual(view.status_code, 200, view.text)
    self.assertEqual(view.json()["queued"], 1)
    other.complete_command(req, None, Completion(Reply(True, "application/json", b'{"done":true}')))
    result = await self.http.post("retrieve_future", json={"request_id": req})
    self.assertEqual(result.json(), {"done": True})

  async def test_page_count_and_docs_survive_a_concurrent_delete(self):
    other = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other.aclose)
    checkpoint = Checkpoint("tinker://r/weights/model", "v", 7, 100.0)
    with self.controller.db:
      self.controller.db.put_checkpoint(checkpoint)

    changed = []

    def remove_after_count(query):
      if not changed and query.startswith("SELECT") and "FROM checkpoints" in query and "ORDER BY" in query:
        changed.append(other.db.delete_checkpoint(checkpoint.uri))

    self.controller.db.set_trace_callback(remove_after_count)
    try:
      page = (await self.http.get("checkpoints")).json()
    finally:
      self.controller.db.set_trace_callback(None)
    self.assertEqual(changed, [True])
    self.assertEqual(page["cursor"]["total_count"], 1)
    self.assertEqual([r["tinker_path"] for r in page["checkpoints"]], [checkpoint.uri])
    self.assertEqual((await self.http.get("checkpoints")).json()["checkpoints"], [])

  async def test_session_read_sees_metadata_and_trainer_membership_from_the_same_commit(self):
    self.controller.db.heartbeat_session("s", {"rev": "old"})
    other = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other.aclose)
    changes = []

    def create_before_membership_read(query):
      if not changes and query.startswith("SELECT id FROM training_runs WHERE session_id="):
        with other.db:
          other.db.heartbeat_session("s", {"rev": "new"})
          other.create_run(Run("new", "base", 4, "s"))
        changes.append(True)

    self.controller.db.set_trace_callback(create_before_membership_read)
    try:
      before = (await self.http.get("sessions/s")).json()
    finally:
      self.controller.db.set_trace_callback(None)
    self.assertEqual(changes, [True])
    self.assertEqual((before["user_metadata"], before["training_run_ids"]), ({"rev": "old"}, []))
    after = (await self.http.get("sessions/s")).json()
    self.assertEqual((after["user_metadata"], after["training_run_ids"]), ({"rev": "new"}, ["new"]))

  async def test_checkpoint_copies_the_native_definition_when_legacy_metadata_disagrees(self):
    uri = "tinker://r/weights/named"
    self.controller.db.sql(
      """INSERT INTO checkpoints(uri,run_id,kind,version,size,time,owned,base_model,project_id,meta)
         VALUES(?, 'r', 'training', 'immutable', 8, 1, 0, 'real-base', 'real-project', ?)""",
      (uri, '{"base":"obsolete","rank":4,"project_id":"old","public":true}'),
    )
    copied = (await self.http.post("copy_weights", json={"source_path": uri})).json()["tinker_path"]
    row = self.controller.db.one("SELECT base_model,project_id,public,meta FROM checkpoints WHERE uri=?", (copied,))
    self.assertEqual((row.base_model, row.project_id, row.public), ("real-base", "real-project", 0))
    self.assertNotIn('"base"', row.meta)
    self.assertNotIn('"project_id"', row.meta)
    search = await self.http.post("checkpoints/search", json={"project_ids": ["real-project"]})
    self.assertEqual({r["tinker_path"] for r in search.json()["checkpoints"]}, {uri, copied})
    loaded = self.controller.db.get_checkpoint(copied)
    self.assertEqual(
      (loaded.meta["base"], loaded.meta["project_id"], loaded.meta["public"]), ("real-base", "real-project", False)
    )

  async def test_legacy_explicit_null_model_metadata_round_trips_without_superseding_native_columns(self):
    for meta in ({}, {"base": None}, {"project_id": None}, {"base": None, "project_id": None}):
      checkpoint = Checkpoint("tinker://r/weights/null", "v", 1, meta=meta)
      self.controller.db.put_checkpoint(checkpoint)
      self.assertEqual(self.controller.db.get_checkpoint(checkpoint.uri), checkpoint)

  async def test_training_page_batches_checkpoint_reads_across_runs(self):
    db = self.controller.db
    for i in range(5):
      self.controller.create_run(Run(f"r{i}", "base", 2))
      for kind in ("weights", "sampler_weights"):
        db.put_checkpoint(Checkpoint(f"tinker://r{i}/{kind}/current", f"v{i}", i, 10))
    statements = []
    db.set_trace_callback(statements.append)
    try:
      page = (await self.http.get("training_runs", params={"limit": 3, "offset": 1})).json()
    finally:
      db.set_trace_callback(None)

    rows = page["training_runs"]
    self.assertEqual(len(rows), 3)
    for row in rows:
      rid = row["training_run_id"]
      self.assertEqual(row["last_checkpoint"]["tinker_path"], f"tinker://{rid}/weights/current")
      self.assertEqual(row["last_sampler_checkpoint"]["tinker_path"], f"tinker://{rid}/sampler_weights/current")
    # One count, one page and one metadata lookup regardless of how many runs the page contains.
    self.assertLessEqual(sum(sql.startswith("SELECT") for sql in statements), 3)

  async def test_training_page_reads_its_latest_checkpoint_from_the_same_snapshot(self):
    other = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other.aclose)
    self.controller.create_run(Run("r", "base", 2))
    saved = Checkpoint("tinker://r/weights/last", "old", 7, 100)
    self.controller.db.put_checkpoint(saved)
    changes = []

    def overwrite_before_reading_weights(query):
      if not changes and query.startswith("SELECT c.* FROM checkpoints c"):
        changes.append(other.db.put_checkpoint(replace(saved, version="new", size=21)))

    self.controller.db.set_trace_callback(overwrite_before_reading_weights)
    try:
      before = (await self.http.get("training_runs")).json()["training_runs"]
    finally:
      self.controller.db.set_trace_callback(None)
    self.assertEqual(len(changes), 1)
    self.assertEqual(before[0]["last_checkpoint"]["size_bytes"], 7)
    after = (await self.http.get("training_runs/r")).json()
    self.assertEqual(after["last_checkpoint"]["size_bytes"], 21)

  async def test_sampler_uses_the_copied_weights_definition_even_when_the_destination_run_exists(self):
    producer = Run("original", "adapter-base", 4, lora={"rank": 4})
    destination = Run("dest-1", "other-base", 0)
    for run in (producer, destination):
      self.controller.create_run(run)
    original = Checkpoint("tinker://original/sampler_weights/source", "a" * 32, 8).for_run(producer)
    self.controller.db.put_checkpoint(original)
    copied = await self.http.post(
      "copy_weights", json={"source_path": original.uri, "session_id": "dest", "model_seq_id": 1}
    )
    uri = copied.json()["tinker_path"]
    use = await self.http.post("create_sampling_session", json={"model_path": uri})
    sampler = self.controller.model(use.json()["sampling_session_id"])
    self.assertEqual((sampler.base, sampler.spec.lora), ("adapter-base", True))
    self.assertEqual(self.controller.model("dest-1"), destination)
    # Saving into an existing name prepares the producing run's sampler, before the new bytes arrive.
    await self.http.post(
      "save_weights_for_sampler", json={"model_id": "dest-1", "path": uri, "sampling_session_seq_id": 2}
    )
    candidates = [s.model for s in self.controller.queue.sampling_sessions.values() if s.model.id != sampler.id]
    [pending] = candidates
    self.assertEqual((pending.base, pending.spec.lora), ("other-base", False))

  async def test_named_sampler_checks_each_immutable_version_before_gpu_admission(self):
    producer = Run("trainer", "first-base", 4)
    uri = "tinker://trainer/sampler_weights/latest"
    self.controller.create_run(producer)

    def publish(version, run):
      self.controller.db.put_checkpoint(Checkpoint(uri, version, 8).for_run(run))

    async def open_sampler():
      reply = await self.http.post("create_sampling_session", json={"model_path": uri})
      return reply.json()["sampling_session_id"]

    async def sample(sid):
      body = {"sampling_session_id": sid, "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]}}
      return (await self.http.post("asample", json=body)).json()["request_id"]

    publish("first", producer)
    first = await open_sampler()
    for other in (replace(producer, base="second-base"), replace(producer, rank=0)):
      publish("wrong-config", other)
      request = await sample(first)
      reply = (await self.http.post("retrieve_future", json={"request_id": request})).json()
      self.assertIn("changed base model or adapter type", reply["error"])
      plan = await self.controller.take("node", "boot", NodeStatus(1, staged=("wrong-config",)))
      self.assertFalse(any(g.work for g in plan.grants))
    # Same base/engine can load a new adapter version even if that adapter has a different rank.
    publish("compatible", replace(producer, rank=8))
    valid = await sample(first)
    publish("new-full", Run("other", "second-base", 0))
    second = await open_sampler()
    newer = await sample(second)
    first_grants = await self.controller.take("node", "boot", NodeStatus(2, staged=("compatible", "new-full")))
    assigned = {w.request_id: (g.spec.base, g.spec.lora, w.version) for g in first_grants.grants for w in g.work}
    self.assertEqual(assigned[valid], ("first-base", True, "compatible"))
    self.assertEqual(assigned[newer], ("second-base", False, "new-full"))

  async def test_latest_weights_respects_namespace_and_same_timestamp_insertion(self):
    self.controller.create_run(Run("r", "m", 1))
    with self.controller.db:
      for cid, t in (("weights/first", 10.0), ("weights/second", 10.0), ("weights", 20.0), ("training/head", 30.0)):
        checkpoint = Checkpoint(f"tinker://r/{cid}", "v", 1, t)
        self.controller.db.put_checkpoint(checkpoint)
    run = (await self.http.get("training_runs/r")).json()
    self.assertEqual(run["last_checkpoint"]["checkpoint_id"], "weights/first")
    page = (await self.http.get("training_runs")).json()["training_runs"]
    self.assertEqual(page[0]["last_checkpoint"]["checkpoint_id"], "weights/second")

  async def test_search_cursors_page_through_legacy_epoch_timestamps(self):
    for name in ("a", "b"):
      self.controller.db.put_checkpoint(Checkpoint(f"tinker://r/weights/{name}", name, 1))
      self.controller.db.sql("INSERT INTO sessions(id,active,seen,created) VALUES(?,1,0,0)", (name,))
    for resource, key in (("sessions", "session_id"), ("checkpoints", "checkpoint_id")):
      first = (await self.http.post(f"{resource}/search", json={"limit": 1})).json()
      cursor = first["next_cursor"]
      self.assertEqual(cursor["last_created_at"], "1970-01-01T00:00:00+00:00")
      second = (await self.http.post(f"{resource}/search", json={"limit": 1, "cursor": cursor})).json()
      self.assertTrue(first[resource][0][key].endswith("b"))
      self.assertTrue(second[resource][0][key].endswith("a"))
      self.assertIsNone(second["next_cursor"])

  async def test_session_search_counts_checkpoints_in_the_same_snapshot_as_the_session(self):
    db = self.controller.db
    db.heartbeat_session("s", display_name="before")
    self.controller.create_run(Run("trainer", "model", 8, "s"))
    db.put_checkpoint(Checkpoint("tinker://trainer/weights/first", "v1", 7))
    other = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other.aclose)
    row_factory = db.row_factory
    wrote = False

    def write_after_reading_session(cursor, values):
      nonlocal wrote
      row = row_factory(cursor, values)
      if not wrote and "display_name" in row.keys():
        with other.db:
          other.db.heartbeat_session("s", display_name="after")
          other.db.put_checkpoint(Checkpoint("tinker://trainer/weights/second", "v2", 13))
        wrote = True
      return row

    async def session_and_counts():
      response = await self.http.post("sessions/search", json={"session_id": "s"})
      self.assertEqual(response.status_code, 200, response.text)
      [session] = response.json()["sessions"]
      return session["display_name"], session["checkpoints_count"], session["checkpoint_storage_bytes"]

    db.row_factory = write_after_reading_session
    try:
      before = await session_and_counts()
    finally:
      db.row_factory = row_factory
    self.assertTrue(wrote)
    self.assertEqual(before, ("before", 1, 7))
    self.assertEqual(await session_and_counts(), ("after", 2, 20))

  async def test_checkpoint_search_uses_checkpoint_metadata_or_falls_back_to_the_session(self):
    db = self.controller.db
    db.heartbeat_session("s", user_metadata={"team": "session"})
    self.controller.create_run(Run("r", "model", 8, "s"))
    for path, meta in [
      ("r/weights/inherited", {}),
      ("r/weights/empty", {"user_metadata": {}}),
      ("r/sampler_weights/null", {"user_metadata": None}),
      ("r/weights/overridden", {"user_metadata": {"team": "checkpoint"}}),
      ("r/weights/null-value", {"user_metadata": {"team": None}}),
      ("r/weights/missing-key", {"user_metadata": {"other": "value"}}),
      ("orphan/weights/orphan", {}),
      ("r/external_weights/excluded", {"user_metadata": {"team": "checkpoint"}}),
    ]:
      db.put_checkpoint(Checkpoint(f"tinker://{path}", "version", 1, meta=meta))

    for team, expected in [
      ("session", {"weights/inherited", "weights/empty", "sampler_weights/null"}),
      ("checkpoint", {"weights/overridden"}),
      (None, {"weights/null-value", "weights/missing-key", "weights/orphan"}),
    ]:
      with self.subTest(team=team):
        filters = {"user_metadata": {"team": team}, "checkpoint_type": ["training", "sampler"]}
        response = await self.http.post("checkpoints/search", json=filters)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual({c["checkpoint_id"] for c in response.json()["checkpoints"]}, expected)

  async def test_checkpoint_search_distinguishes_an_empty_project_id_from_no_project_filter(self):
    self.controller.db.put_checkpoint(Checkpoint("tinker://r/weights/saved", "v", 1))
    for project_ids, expected in [([], ["weights/saved"]), ("", [])]:
      with self.subTest(project_ids=project_ids):
        response = await self.http.post("checkpoints/search", json={"project_ids": project_ids})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([c["checkpoint_id"] for c in response.json()["checkpoints"]], expected)

  async def test_legacy_session_search_and_equal_timestamp_cursors(self):
    with self.controller.db:
      for sid in ("z", "a"):
        self.controller.db.heartbeat_session(sid, {"old": 2})
        self.controller.db.sql("UPDATE sessions SET created=1,seen=1 WHERE id=?", (sid,))
      self.controller.db.add_trainer(Run("trainer", "model", 8, "a"), 1.0)
      self.controller.samplers["sampler"] = SamplingSession(Run("sampler", "model", 0, "a", role=Role.SAMPLER), 1.0)
      for name in ("c", "a", "b", "expired"):
        record = Checkpoint(f"tinker://trainer/weights/path/{name}", name, 3, 10.0, 1.0 if name == "expired" else None)
        self.controller.db.put_checkpoint(record)
    self.controller.record_event(Ev.RUN_CREATED, "trainer")
    self.controller.record_event(Ev.RUN_CREATED, "other")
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
    self.controller.end_session(sid)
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
    remote = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(remote.aclose)
    with remote.db:
      remote.db.add_trainer(Run("r", "old", 4, lora={"alpha": 32}), 1.0)
      remote.db.add_trainer(Run("sid-9", "existing", 2), 1.0)
      remote.db.put_checkpoint(c)
    query = {
      "source_path": c.uri,
      "session_id": "sid",
      "model_seq_id": 9,
      "destination_project_id": "P",
      "ttl_seconds": 3600,
    }
    copied = (await self.http.post("copy_weights", json=query)).json()["tinker_path"]
    self.assertEqual(self.controller.model("sid-9").base, "existing")
    saved = self.controller.db.get_checkpoint(copied)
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
    self.assertFalse(self.controller.db.get_checkpoint(c.uri).meta["public"])
    with remote.db:
      remote.db.put_checkpoint(replace(remote.db.get_checkpoint(c.uri), expires_at=1.0))
    self.assertEqual((await self.http.get("training_runs/r/checkpoints")).json()["checkpoints"], [])
    self.assertEqual((await self.http.post(path + "/publish")).status_code, 404)
    self.assertEqual((await self.http.post("copy_weights", json=query)).status_code, 404)

  async def test_copy_waits_for_delete_and_rolls_back_on_checkpoint_failure(self):
    c = Checkpoint("tinker://train/weights/src", "version", 1, 1.0)
    with self.controller.db:
      self.controller.db.put_checkpoint(c)
    args = {"source_path": c.uri, "session_id": "dest", "model_seq_id": 7}
    self.controller.db.execute(
      "CREATE TEMP TRIGGER reject BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT,'reject'); END"
    )
    with self.assertRaises(sqlite3.IntegrityError):
      self.controller.db.copy_weights(args, None)
    self.assertIsNone(self.controller.model("dest-7"))
    ready, deleting, copying = (threading.Event() for _ in range(3))

    def copy():
      controller = Controller(str(self.path / "tinyrl.db"))
      try:
        controller.db.set_trace_callback(lambda q: copying.set() if q.startswith("BEGIN") else None)
        ready.set()
        self.assertTrue(deleting.wait(5))
        return controller.db.copy_weights(args, None)
      finally:
        controller.db.close()

    with ThreadPoolExecutor(1) as pool:
      result = pool.submit(copy)
      self.assertTrue(ready.wait(5))
      with self.controller.db:
        self.controller.db.delete_checkpoint(c.uri)
        deleting.set()
        self.assertTrue(copying.wait(5))
      with self.assertRaises(LookupError):
        result.result(5)
    self.assertIsNone(self.controller.model("dest-7"))

  def upload_row(self, token):
    return self.controller.db.one("SELECT * FROM transfers WHERE token=?", (token,))

  def put_expiry(self, token, expires):
    self.controller.db.sql("UPDATE transfers SET expires=? WHERE token=?", (expires, token))

  async def test_upload_urls_support_both_sdk_formats(self):
    body = {"base_model": "base", "supports_urls_v2": True}
    links = (await self.http.post("external_weights_upload_start", json=body)).json()
    self.assertEqual(links["urls_v2"], {name: {"url": url, "headers": {}} for name, url in links["urls"].items()})

  async def test_another_gateway_cannot_collect_external_weights_during_publication(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      self.assertEqual((await self.http.put(url, content=name.encode())).status_code, 200)
    uid = links["upload_id"]
    peer = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(peer.aclose)
    reader = Store(self.store.root, str(self.path / "reader"))
    entered, resume = threading.Event(), threading.Event()
    original = self.store.fs.pipe_file

    def hold_manifest(path, data):
      entered.set()
      if not resume.wait(5):
        raise TimeoutError("collector did not run")
      return original(path, data)

    self.put_expiry(uid, time.time() + 0.08)
    with (
      patch.object(self.store.fs, "pipe_file", side_effect=hold_manifest),
    ):
      finish = asyncio.create_task(self.http.post("external_weights_upload_finish", json={"upload_id": uid}))
      try:
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        version = self.upload_row(uid).version
        await asyncio.sleep(0.15)  # A finish already accepted may outlive its URL.
        self.assertGreater(time.time(), self.upload_row(uid).expires)
        self.assertIn(version, peer.live_versions())
        reader.sweep(reader.versions() - set(peer.live_versions()), 0)
      finally:
        resume.set()
      self.assertEqual((await finish).status_code, 200)
    root = Path(reader.local_folder(version)[0])
    self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, {f: f.encode() for f in links["urls"]})

  async def test_an_active_writer_keeps_its_immutable_version_across_clock_jumps(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      await self.http.put(url, content=name.encode())
    uid = links["upload_id"]
    peer = Controller(str(self.path / "tinyrl.db"))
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
    self.put_expiry(uid, wall + 1.0)
    with (
      patch("time.time", lambda: wall + time.monotonic() - zero + jump),
      patch.object(self.store.fs, "pipe_file", side_effect=hold_first_manifest),
    ):
      finish = asyncio.create_task(self.http.post("external_weights_upload_finish", json={"upload_id": uid}))
      try:
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        old = self.upload_row(uid).version
        jump = 3
        self.assertIn(old, peer.live_versions())
        reader.sweep(reader.versions() - set(peer.live_versions()), 0)
        peer.gc_due = 0
        peer.maintain()
        self.assertIn(old, peer.live_versions())
      finally:
        proceed.set()
      self.assertEqual((await finish).status_code, 200)
    self.assertEqual(self.upload_row(uid).version, "")
    root = Path(reader.local_folder(old)[0])
    self.assertEqual((root / "adapter_model.safetensors").read_bytes(), b"adapter_model.safetensors")

  async def test_cross_device_draft_upload_publishes_without_a_second_cache_copy(self):
    ram = Path("/dev/shm")
    if not ram.is_dir() or ram.stat().st_dev == self.path.stat().st_dev:
      self.skipTest("requires a second local filesystem")
    with tempfile.TemporaryDirectory(dir=ram) as shared:
      controller = Controller(str(Path(shared, "tinyrl.db")))
      gateway = app(controller, store=self.store)
      self.addAsyncCleanup(controller.aclose)
      self.addAsyncCleanup(gateway.state.transfers.close)
      async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway), base_url="http://test/api/v1/"
      ) as client:
        issued = (await client.post("external_weights_upload_start", json={"base_model": "base"})).json()
        for name, url in issued["urls"].items():
          await client.put(url, content=name.encode())
        finish = {"upload_id": issued["upload_id"]}
        with patch.object(self.store.fs, "pipe_file", side_effect=OSError("lost connection")):
          with self.assertRaisesRegex(OSError, "lost connection"):
            await client.post("external_weights_upload_finish", json=finish)
        version = controller.db.one("SELECT version FROM transfers WHERE token=?", (issued["upload_id"],)).version
        self.assertIsNone(self.store.cached_folder(version))
        with self.assertRaisesRegex(ValueError, "has not landed"):
          self.store.local_folder(version)
        reply = await client.post("external_weights_upload_finish", json=finish)
        self.assertEqual(controller.db.get_checkpoint(reply.json()["tinker_path"]).version, version)
        self.assertIsNone(self.store.cached_folder(version))
        folder = Path(self.store.local_folder(version)[0])
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, {n: n.encode() for n in issued["urls"]})

  async def test_other_gateway_writes_and_finishes_an_existing_upload(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    peer = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(peer.aclose)
    reader = Store(self.store.root, str(self.path / "other-cache"))
    second = app(peer, store=reader)
    self.addAsyncCleanup(second.state.transfers.close)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=second), base_url="http://test/api/v1/") as other:
      for name, url in links["urls"].items():
        self.assertEqual((await other.put(url, content=name.encode())).status_code, 200)
      args = {"upload_id": links["upload_id"]}
      a, b = await asyncio.gather(
        self.http.post("external_weights_upload_finish", json=args),
        other.post("external_weights_upload_finish", json=args),
      )
      self.assertEqual((a.status_code, b.status_code), (200, 200))
      self.assertEqual(a.json(), b.json())
      self.assertEqual(peer.db.one("SELECT count(*) FROM checkpoints")[0], 1)
      version = peer.db.get_checkpoint(a.json()["tinker_path"]).version
      folder = Path(self.store.local_folder(version)[0])
      self.assertEqual((folder / "adapter_model.safetensors").read_bytes(), b"adapter_model.safetensors")

  async def test_retry_from_a_fresh_cache_keeps_published_files_readable(self):
    issued = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in issued["urls"].items():
      await self.http.put(url, content=name.encode())
    args = {"upload_id": issued["upload_id"]}
    with patch.object(self.controller.db, "import_weights", side_effect=OSError("controller failed after publication")):
      with self.assertRaisesRegex(OSError, "controller failed"):
        await self.http.post("external_weights_upload_finish", json=args)
    other_store = Store(self.store.root, str(self.path / "fresh-cache"))
    other_controller = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(other_controller.aclose)
    second = app(other_controller, store=other_store)
    self.addAsyncCleanup(second.state.transfers.close)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=second), base_url="http://test/api/v1/") as peer:
      with patch.object(other_store.fs, "put_file", side_effect=AssertionError("a published object is immutable")):
        reply = await peer.post("external_weights_upload_finish", json=args)
      self.assertEqual(reply.status_code, 200)
      version = self.controller.db.get_checkpoint(reply.json()["tinker_path"]).version
      reader = Store(self.store.root, str(self.path / "reader"))
      folder, _ = reader.local_folder(version)
      self.assertEqual(
        {p.name: p.read_bytes() for p in Path(folder).iterdir()}, {n: n.encode() for n in issued["urls"]}
      )

  async def test_failed_and_abandoned_transfers_expire_across_gateways(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    for name, url in links["urls"].items():
      await self.http.put(url, content=name.encode())
    uid = links["upload_id"]
    peer = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(peer.aclose)
    self.put_expiry(uid, time.time() + 0.15)
    with patch.object(self.store, "upload_version", side_effect=OSError("bucket offline")):
      with self.assertRaisesRegex(OSError, "bucket offline"):
        await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    old = self.upload_row(uid).version
    self.assertIn(old, peer.live_versions())
    # The other gateway can expire reservations after a crashed uploader's last renewal, with no owner cleanup.
    self.controller.db.pin_transfer("abandoned", "a" * 32, self.upload_row(uid).expires)
    self.assertIn("a" * 32, peer.live_versions())
    await asyncio.sleep(0.16)
    self.assertNotIn(old, peer.live_versions())
    self.assertNotIn("a" * 32, peer.live_versions())
    peer.gc_due = 0
    peer.maintain()
    self.assertEqual(peer.db.one("SELECT COUNT(*) FROM transfers")[0], 0)

  async def test_replacing_an_upload_after_failure_preserves_the_prior_immutable_files(self):
    links = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    uid = links["upload_id"]
    files = links["urls"]
    for name, url in files.items():
      await self.http.put(url, content=name.encode())
    self.assertNotIn(self.store.objects, (self.controller.db.drafts / uid).parents)
    with patch.object(self.store, "upload_version", side_effect=OSError("bucket offline")):
      with self.assertRaises(OSError):
        await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    name = "adapter_model.safetensors"
    old = self.upload_row(uid).version
    original = self.store.objects / old / name
    self.assertTrue(original.samefile((self.controller.db.drafts / uid) / name))
    self.assertEqual((await self.http.put(files[name], content=b"replacement")).status_code, 200)
    self.assertEqual(original.read_bytes(), name.encode())
    self.assertNotIn(old, self.controller.live_versions())
    with patch("tinyrl.storage.store.os.link", side_effect=OSError("hard links unavailable")):
      result = await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    self.assertEqual(result.status_code, 200, result.text)
    landed = self.controller.db.get_checkpoint(result.json()["tinker_path"]).version
    self.assertNotEqual(landed, old)
    self.assertEqual((self.store.objects / landed / name).read_bytes(), b"replacement")

  async def test_rejected_replacement_cannot_publish_old_bytes_with_the_new_files_size(self):
    upload = (await self.http.post("external_weights_upload_start", json={"base_model": "base"})).json()
    uid = upload["upload_id"]
    for name, url in upload["urls"].items():
      await self.http.put(url, content=name.encode())
    with patch.object(self.controller.db, "import_weights", side_effect=OSError("retry after immutable publication")):
      with self.assertRaises(OSError):
        await self.http.post("external_weights_upload_finish", json={"upload_id": uid})
    self.controller.db.sql("""CREATE TEMP TRIGGER reject_generation BEFORE UPDATE OF version ON transfers
                   WHEN NEW.version='' BEGIN SELECT RAISE(ABORT, 'generation rejected'); END""")
    with self.assertRaises(sqlite3.IntegrityError):
      await self.http.put(upload["urls"]["adapter_model.safetensors"], content=b"different bytes and size")
    self.controller.db.sql("DROP TRIGGER reject_generation")
    result = (await self.http.post("external_weights_upload_finish", json={"upload_id": uid})).json()
    checkpoint = self.controller.db.get_checkpoint(result["tinker_path"])
    folder = Path(self.store.local_folder(checkpoint.version)[0])
    self.assertEqual(checkpoint.size, sum((folder / name).stat().st_size for name in upload["urls"]))
    self.assertEqual((folder / "adapter_model.safetensors").read_bytes(), b"adapter_model.safetensors")

  async def test_upload_publish_retry_survives_cancellation_sweep_and_cache_eviction(self):
    upload = (
      await self.http.post("external_weights_upload_start", json={"base_model": "base", "lora_config": {"rank": 7}})
    ).json()
    uid = upload["upload_id"]
    finish = {"upload_id": uid}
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
    version = self.upload_row(uid).version
    self.assertEqual(set(self.controller.live_versions()), {version})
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
        reader.sweep(reader.versions() - set(self.controller.live_versions()), 0)
        second = asyncio.create_task(self.http.post("external_weights_upload_finish", json=finish))
      finally:
        proceed.set()
      result = (await second).json()
    self.assertEqual(result, (await self.http.post("external_weights_upload_finish", json=finish)).json())
    self.assertFalse(any((self.controller.db.drafts / uid).glob("*.safetensors")))
    self.assertEqual(self.controller.db.one("SELECT count(*) FROM checkpoints")[0], 1)
    checkpoint = self.controller.db.get_checkpoint(result["tinker_path"])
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
    peer = Controller(str(self.path / "tinyrl.db"))
    self.addAsyncCleanup(peer.aclose)
    self.assertTrue(peer.db.delete_checkpoint(result["tinker_path"]))
    reader.sweep(reader.versions() - set(peer.live_versions()), 0)
    self.assertEqual(set(self.controller.live_versions()), {version})
    data = await self.http.get(download, headers={"range": "bytes=0-3"})
    self.assertEqual((data.status_code, data.content), (206, b"adap"))
    self.assertEqual((await self.http.get(download.rsplit("/", 1)[0] + "/unknown")).status_code, 404)
    self.put_expiry(uid, 0)
    self.controller.db.expire_transfers(time.time())
    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app(peer, store=reader)), base_url="http://test/api/v1/"
    ) as other:
      resumed = await other.get(download, headers={"range": "bytes=4-7"})
      self.assertEqual((resumed.status_code, resumed.content), (206, b"ter_"))
      with patch("time.time", return_value=time.time() + 7200):
        self.assertEqual(set(peer.live_versions()), set())
        self.assertEqual((await other.get(download)).status_code, 404)
    self.assertEqual((await self.http.post("external_weights_upload_finish", json=finish)).status_code, 404)
