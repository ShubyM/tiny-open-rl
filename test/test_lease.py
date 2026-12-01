import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest

from test.helpers import ControllerTest, new_id, serve_control, tiny
from test.test_process import require_unix
from tinyrl.storage.store import Store
from tinyrl.types import Op, Reply, Run

LEASE_MS = 2000
LORA = {"rank": 4, "seed": 0, "lora_dropout": 0.0}


class TestLease(ControllerTest):
  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.runner, self.url = await serve_control(self.controller, host="127.0.0.1", port=0)
    self.tasks, self.processes = [], []
    self.folder = tempfile.TemporaryDirectory()
    self.addCleanup(self.folder.cleanup)
    self.store = Store(root=self.folder.name)

  async def asyncTearDown(self):
    for proc in self.processes:
      if proc.poll() is None:
        proc.send_signal(signal.SIGCONT)
        proc.terminate()
    for proc in self.processes:
      try:
        await asyncio.to_thread(proc.wait, 30)
      except subprocess.TimeoutExpired:
        proc.kill()
        await asyncio.to_thread(proc.wait)
    for task in self.tasks:
      task.cancel()
    await asyncio.gather(*self.tasks, return_exceptions=True)
    await self.runner.cleanup()
    await super().asyncTearDown()

  def daemon(self, name=None):
    env = {
      **os.environ,
      "CONTROL_URL": self.url,
      "LEASE_MS": str(LEASE_MS),
      "GPUS": "1",
      "GPU_MEMORY_MIB": "0",
      "TICK": "0.05",
      "CKPT": self.folder.name,
    }
    args = ["-m", "tinyrl.node"]
    if name is not None:
      args = ["-c", "import sys\nfrom tinyrl.node import main\nmain(sys.argv[1])", name]
    proc = subprocess.Popen([sys.executable, *args], env=env)
    self.processes.append(proc)
    return proc

  async def until(self, predicate, timeout=60):
    async def wait():
      while not await predicate():
        await asyncio.sleep(0.02)

    await asyncio.wait_for(wait(), timeout)

  async def call(self, run: str, op: Op, body: dict) -> Reply:
    request = self.controller.submit_command(run, op, json.dumps(body).encode())
    reply = await self.controller.wait_for_reply(request, 60)
    self.assertIsNotNone(reply)
    return reply

  async def test_a_paused_daemon_cannot_answer_after_another_node_takes_its_run(self):
    require_unix()
    base = f"{self.folder.name}/base"
    tiny().save_pretrained(base)
    run = new_id()
    self.controller.create_run(Run(run, base, 4, lora=LORA))
    first = self.daemon()
    self.start_maintenance()
    self.assertTrue((await self.call(run, Op.CREATE_MODEL, {"base_model": base, "rank": 4, "lora": LORA})).ok)
    old_owner = (self.controller.get_run(run))["owner"]
    proc_name = old_owner[0]
    [first_node] = self.controller.live_nodes()
    second = self.daemon()

    async def both_up():
      return len(self.controller.live_nodes()) == 2

    await self.until(both_up)
    await asyncio.sleep(1.5 * LEASE_MS / 1000)
    self.assertEqual((self.controller.get_run(run))["owner"], old_owner)

    async def reported():
      node = self.controller.node_status().get(first_node)
      return w.pid if node and (w := node.workers.get(proc_name)) else None

    await self.until(reported)
    model_pid = await reported()
    os.killpg(model_pid, signal.SIGSTOP)
    try:
      request = self.controller.submit_command(run, Op.OPTIM_STEP, b'{"adam_params":{}}')

      async def pending():
        return bool((self.controller.queued_and_in_flight(run))["in_flight"])

      await self.until(pending)
      first.send_signal(signal.SIGSTOP)
      os.killpg(model_pid, signal.SIGCONT)  # the child may run while its parent cannot publish a result
      self.controller.nodes[first_node].until = 0.0  # its heartbeat ran out
      expected = await self.controller.wait_for_reply(request, 30)
      self.assertFalse(expected.ok)
      self.assertIn("lost ownership", json.loads(expected.body)["error"])
      self.assertNotEqual((self.controller.get_run(run)).get("owner"), old_owner)
    finally:
      first.send_signal(signal.SIGCONT)
      with contextlib.suppress(ProcessLookupError):
        os.killpg(model_pid, signal.SIGCONT)

    async def first_reaped():
      node = self.controller.node_status().get(first_node)
      return node is not None and not node.workers

    await self.until(first_reaped)
    self.assertEqual(await self.controller.wait_for_reply(request, 0), expected)
    self.assertEqual((self.controller.queued_and_in_flight(run))["in_flight"], [])
    other = new_id()
    self.controller.create_run(Run(other, base, 4, lora=LORA))
    self.assertTrue((await self.call(other, Op.CREATE_MODEL, {"base_model": base, "rank": 4, "lora": LORA})).ok)
    self.assertIsNone(second.poll())

  async def test_named_daemon_cannot_reenter_after_replacement_but_can_recover_its_own_lease(self):
    from urllib.parse import urlsplit

    from tinyrl.control.controller import Controller

    require_unix()
    name = "physical-host/gpu:1"
    first = self.daemon(name)

    async def boot():
      row = self.controller.db.one("SELECT boot FROM live_nodes WHERE id=?", (name,))
      return row.boot if row else None

    await self.until(boot)
    original = await boot()
    first.send_signal(signal.SIGSTOP)
    second = self.daemon(name)

    async def replaced():
      return await boot() not in (original, None)

    await self.until(replaced)
    replacement = await boot()
    base = f"{self.folder.name}/base"
    tiny().save_pretrained(base)
    run = new_id()
    self.controller.create_run(Run(run, base, 4, lora=LORA))
    self.assertTrue((await self.call(run, Op.CREATE_MODEL, {"base_model": base, "rank": 4, "lora": LORA})).ok)
    owner = self.controller.get_run(run)["owner"]
    self.assertEqual(owner[2], replacement)
    await asyncio.sleep(LEASE_MS / 1000 + 0.1)
    first.send_signal(signal.SIGCONT)
    self.assertEqual(await asyncio.wait_for(asyncio.to_thread(first.wait), 10), 0)
    self.assertEqual(await boot(), replacement)
    self.assertEqual(self.controller.get_run(run)["owner"], owner)

    async def restart_gateway(outage=0):
      await self.runner.cleanup()
      await self.controller.aclose()
      await asyncio.sleep(outage)
      self.controller = Controller(self.db_path)
      self.runner, _ = await serve_control(self.controller, host="127.0.0.1", port=urlsplit(self.url).port)

    await restart_gateway()
    self.assertTrue((await self.call(run, Op.OPTIM_STEP, {"adam_params": {}})).ok)
    self.assertEqual(self.controller.get_run(run)["owner"], owner)
    await restart_gateway(outage=LEASE_MS / 1000 + 0.3)

    async def recovered():
      current = await boot()
      return current and current != replacement

    await self.until(recovered)
    self.assertEqual((await boot()).partition("/")[0], replacement)
    self.assertIsNone(second.poll())
    self.assertEqual(self.controller.record(run).status, "lost")
    another = new_id()
    self.controller.create_run(Run(another, base, 4, lora=LORA))
    self.assertTrue((await self.call(another, Op.CREATE_MODEL, {"base_model": base, "rank": 4, "lora": LORA})).ok)

  async def test_sigterm_detaches_runs_before_the_node_releases_ownership(self):
    require_unix()
    base = f"{self.folder.name}/base"
    tiny().save_pretrained(base)
    run = new_id()
    self.controller.create_run(Run(run, base, 4, lora=LORA))
    proc = self.daemon()
    self.start_maintenance()
    self.assertTrue((await self.call(run, Op.CREATE_MODEL, {"base_model": base, "rank": 4, "lora": LORA})).ok)
    proc.terminate()
    self.assertEqual(await asyncio.to_thread(proc.wait, 30), 0)
    info = self.controller.get_run(run)
    self.assertIsNone(info.get("owner"))
    version = info["snapshot"]
    tensors, meta = self.store.get(version)
    self.assertTrue(tensors)
    self.assertTrue(meta["optimizer"])
    self.assertIn(version.partition("@")[0], self.controller.live_versions())


if __name__ == "__main__":
  unittest.main()
