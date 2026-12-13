"""Inject failures on a disposable TinyRL deployment and write e2e.json.

With --cpu, restart the batch gateway and drain a worker pod in the CPU demo.
The default GKE suite also kills a trainer, taints a node, resets a VM and checks
process ownership. Run it only on dedicated test nodes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  import tinker

NS = os.getenv("NAMESPACE", "tinyrl")
MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B")
PROJECT, ZONE = os.getenv("PROJECT", ""), os.getenv("ZONE", "us-central1-a")


def kubectl(*args: str, check: bool = True) -> str:
  out = subprocess.run(["kubectl", "-n", NS, *args], capture_output=True, text=True)
  if check and out.returncode:
    raise RuntimeError(f"kubectl {' '.join(args)}: {out.stderr}")
  return out.stdout


def gateway_get(path: str, url=None) -> dict:
  with urllib.request.urlopen(f"{url or GATEWAY}{path}", timeout=10) as resp:
    return json.loads(resp.read())


@contextmanager
def port_forward(namespace, *, env=None):
  """Reconnect when the gateway pod changes and reap the final kubectl process on exit."""
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
  url = f"http://127.0.0.1:{port}"
  stop = threading.Event()
  args = ["kubectl", "-n", namespace, "port-forward", "--address=127.0.0.1", "svc/gateway", f"{port}:8000"]

  def loop():
    while not stop.is_set():
      with subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        while proc.poll() is None:
          if stop.wait(0.25):
            proc.terminate()
            return
      stop.wait(0.5)

  thread = threading.Thread(target=loop)
  thread.start()
  try:
    wait(f"gateway in {namespace}", lambda: gateway_get("/api/v1/healthz", url), 120)
    yield url
  finally:
    stop.set()
    thread.join()


def daemons() -> dict[str, str]:
  """Node daemon pod -> its node."""
  pods = json.loads(kubectl("get", "pods", "-l", "app=node-daemon", "-o", "json"))["items"]
  return {p["metadata"]["name"]: p["spec"].get("nodeName", "") for p in pods if p["status"].get("phase") == "Running"}


def placements() -> dict[str, str]:
  """Worker -> the node daemon pod the scheduler placed it on. A node daemon's id is its pod name and pid."""
  procs = gateway_get("/api/v1/scheduling").get("state", {}).get("procs", {})
  return {worker: p["node"].rsplit("-", 1)[0] for worker, p in procs.items() if p.get("node")}


def serving(worker: str) -> str | None:
  return placements().get(worker)


def live_workers() -> dict[tuple[str, str], dict]:
  """Physical (pod, worker) -> live state, including its owned supervisor PID. Placement may already name another node."""
  sched = gateway_get("/api/v1/scheduling")
  procs = sched.get("state", {}).get("procs", {})
  workers = {}
  for worker, placed in procs.items():
    if "pid" in placed and placed.get("node"):
      key = placed["node"].rsplit("-", 1)[0], worker
      assert key not in workers, f"two live node daemons report {key}"
      workers[key] = {"pid": placed["pid"], "kind": placed.get("spec", {})}
  return workers


def processes(pod: str) -> dict[int, tuple[int, int, str]]:
  ps = kubectl("exec", pod, "--", "ps", "-ww", "-eo", "pid=,ppid=,pgid=,args=")
  return {
    int(pid): (int(parent), int(group), args)
    for pid, parent, group, args in (s.split(None, 3) for s in ps.splitlines())
  }


def trainer_process(worker: str) -> tuple[str, int]:
  pod = serving(worker)
  state = live_workers()[(pod, worker)]
  pid = state["pid"]
  assert state["kind"]["role"] == "trainer" and isinstance(pid, int) and pid > 1, state
  args = processes(pod)[pid][2]
  assert "-m tinyrl.workers.process " in args and "-m tinyrl.workers.trainer " in args, args
  return pod, pid


def check_processes(placed: dict, workers: dict, procs: dict, owners: list[str]) -> None:
  assert set(workers) == {(pod, worker) for worker, pod in placed.items()}, (placed, workers)
  for pod, ps in procs.items():
    local = {worker: state for (at, worker), state in workers.items() if at == pod}
    missing = [worker for worker, s in local.items() if s["kind"]["role"] == "trainer" and s["pid"] is None]
    assert not missing, (pod, "trainers without a process", missing)
    expected = [s["pid"] for s in local.values() if s["pid"] is not None]
    supervisors = {pid for pid, (_, _, args) in ps.items() if "-m tinyrl.workers.process " in args}
    assert len(expected) == len(set(expected)) and set(expected) == supervisors, (pod, expected, supervisors)
    owned, groups = set(expected), {ps[pid][1] for pid in expected}
    while children := {pid for pid, (parent, _, _) in ps.items() if parent in owned} - owned:
      owned.update(children)
    # torchrun ranks may have separate process groups; restored vLLM copies have their own PID namespace.
    names = ("tinyrl.workers.trainer", "tinyrl.workers.snapshot", "vllm serve", "VLLM::")
    extra = {
      pid: args
      for pid, (_, group, args) in ps.items()
      if any(name in args for name in names) and pid not in owned and group not in groups
    }
    assert not extra, (pod, "unowned model processes", extra)
  assert not (missing_pods := {pod for pod, _ in workers} - procs.keys()), missing_pods
  assert not (leaked := set(owners) - placed.keys()), ("leases without a worker", leaked)


def wait(what: str, ok, timeout: float) -> None:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    try:
      if ok():
        return
    except OSError:
      pass
    time.sleep(1)
  raise TimeoutError(f"{what} not within {timeout:.0f} s")


class Run:
  def __init__(self, client: tinker.ServiceClient, ids: list[int]):
    from tinker import types

    self.client = client
    self.metadata = {"openrl.exclusive": "true"}
    self.tc = client.create_lora_training_client(
      MODEL, rank=8, seed=0, train_unembed=False, user_metadata=self.metadata
    ).result()
    self.datum = types.Datum(
      model_input=types.ModelInput.from_ints(ids[:-1]),
      loss_fn_inputs={"target_tokens": ids[1:], "weights": [1.0] * (len(ids) - 1)},
    )

  def loss(self):
    return self.tc.forward([self.datum], "cross_entropy").result().metrics["loss:sum"]

  def check_loss(self, expected):
    observed = self.loss()
    if not math.isclose(expected, observed, rel_tol=1e-3):
      raise AssertionError(f"forward loss changed from {expected} to {observed}")

  def save(self, name):
    return self.tc.save_state(name, ttl_seconds=3600).result().path, self.loss()

  def state(self):
    return gateway_get(f"/api/v1/runs/{self.tc.model_id}")

  @property
  def worker(self):
    return self.state().get("worker")

  def step(self) -> float:
    from tinker import types

    fb = self.tc.forward_backward([self.datum], "cross_entropy").result()
    self.tc.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    return fb.metrics["loss:sum"]

  def recover_lost(self, checkpoint):
    path, expected = checkpoint
    wait("the trainer to lose ownership", lambda: self.state()["status"] == "lost", 90)
    try:
      self.loss()
    except Exception as e:
      if "lost its unsaved steps" not in str(e):
        raise
    else:
      raise AssertionError("a lost trainer served an unsaved model")
    self.tc = self.client.create_training_client_from_state_with_optimizer(path, user_metadata=self.metadata).result()
    self.check_loss(expected)


def main(cpu: bool) -> None:
  import tinker

  if cpu:
    for resource in ("statefulset/gateway", "deployment/node-daemon"):
      image = kubectl("get", resource, "-o", "jsonpath={.spec.template.spec.containers[0].image}")
      if image != "tinyrl:cpu":
        raise RuntimeError(f"{resource} is not running the CPU demo")
    ids = list(range(1, 33))
  else:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok.encode("tinyrl keeps training when its pods and nodes go away.", add_special_tokens=False)
  if gateway_get("/api/v1/scheduling")["state"]["jobs"]:
    raise RuntimeError("fault injection requires an idle test gateway")
  with tinker.ServiceClient(api_key="tml-e2e", base_url=GATEWAY) as client:
    run_checks(client, ids, cpu)


def run_checks(client, ids, cpu):
  from tinker import types

  control, run = Run(client, ids), Run(client, ids)
  report, losses = [], {"control": [], "run": []}

  def check(name: str, fn) -> None:
    start = time.time()
    try:
      details, ok = fn(), True
    except Exception as e:
      details, ok = f"{type(e).__name__}: {e}", False
    report.append({"check": name, "pass": ok, "seconds": round(time.time() - start, 1), "details": details})
    print(f"{'PASS' if ok else 'FAIL'} {name} ({time.time() - start:.0f} s): {details}", flush=True)

  def both_step() -> tuple[float, float]:
    c, r = control.step(), run.step()
    losses["control"].append(c)
    losses["run"].append(r)
    return c, r

  for _ in range(2):
    both_step()
  sampler = run.tc.save_weights_and_get_sampling_client().result()
  sampled = sampler.sample(types.ModelInput.from_ints(ids[:8]), 1, types.SamplingParams(max_tokens=4, seed=7, stop=[]))
  print(f"warmup losses {losses}, sampled {[list(s.tokens) for s in sampled.result().sequences]}", flush=True)

  def trainer_killed():
    checkpoint = run.save("before-kill")
    pod, pid = trainer_process(run.worker)
    kubectl("exec", pod, "--", "kill", "-9", str(pid))
    run.recover_lost(checkpoint)
    assert trainer_process(run.worker) != (pod, pid)
    return "the lost trainer rejected a read and its checkpoint loaded on a new supervisor"

  def gateway_restarted():
    saved = [(r, r.save("before-restart"), r.state()["steps"]) for r in (control, run)]
    kubectl("scale", "statefulset/gateway", "--replicas=0")
    try:
      kubectl("wait", "--for=delete", "pod/gateway-0", "--timeout=120s")
      time.sleep(15)  # Longer than the default worker lease. In-memory trainer state expires.
    finally:
      kubectl("scale", "statefulset/gateway", "--replicas=1")
    wait("gateway", lambda: gateway_get("/api/v1/healthz"), 120)
    for r, checkpoint, steps in saved:
      assert r.state()["steps"] == steps, "SQLite step history changed"
      r.recover_lost(checkpoint)
    c, r = both_step()
    return f"SQLite preserved step history and both restored trainers stepped (losses {c:.3f}, {r:.3f})"

  def node_drained():
    expected = run.loss()
    pod = serving(run.worker)
    if cpu:
      kubectl("delete", "pod", pod, "--timeout=60s")
    else:
      node = daemons()[pod]
      kubectl("taint", "node", node, "tinyrl-e2e-drain=true:NoExecute")
    try:
      wait("the worker to save the run", lambda: run.state()["status"] == "saved", 90)
      run.check_loss(expected)
      c, r = both_step()
      assert serving(run.worker) not in (None, pod), "the run did not move"
      gap = abs(r - c) / c
      assert gap < 0.05, f"after the move the run's loss {r:.4f} is {gap:.1%} off the control's {c:.4f}"
      return f"moved to another pod, next loss {r:.4f} vs control {c:.4f} ({gap:.2%} apart)"
    finally:
      if not cpu:
        kubectl("taint", "node", node, "tinyrl-e2e-drain-", check=False)

  def node_died():
    if not PROJECT:
      raise RuntimeError("set PROJECT to your GCP project to run node_died")
    checkpoint = run.save("before-reset")
    pod = serving(run.worker)
    node = daemons()[pod]
    token = subprocess.run(
      ["gcloud", "auth", "application-default", "print-access-token"], capture_output=True, text=True
    )
    url = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances/{node}/reset"
    subprocess.run(
      ["curl", "-sSf", "-X", "POST", "-H", f"Authorization: Bearer {token.stdout.strip()}", url],
      check=True,
      capture_output=True,
    )
    run.recover_lost(checkpoint)
    run.step()
    assert serving(run.worker) not in (None, pod)
    return "a new trainer restored the checkpoint and took another step"

  def no_leaks():
    time.sleep(10)
    placed = placements()
    workers = live_workers()
    procs = {pod: processes(pod) for pod in daemons()}
    home = gateway_get("/api/v1/scheduling").get("state", {}).get("home", {})
    owners = list(home.values())
    check_processes(placed, workers, procs, owners)
    engines = sum(s["pid"] is not None for s in workers.values())
    return f"{len(placed)} workers, {engines} owned process groups, and no stray processes or leases"

  checks = [gateway_restarted, node_drained]
  if not cpu:
    checks = [trainer_killed, *checks, node_died, no_leaks]
  for fn in checks:
    check(fn.__name__, fn)

  passed = all(r["pass"] for r in report)
  Path("e2e.json").write_text(json.dumps({"report": report, "losses": losses}, indent=2) + "\n")
  if not passed:
    raise RuntimeError("one or more fault injection checks failed, see e2e.json")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cpu", action="store_true", help="Run only the two CPU demo checks")
  args = parser.parse_args()
  if args.cpu:
    NS, MODEL = "tinyrl-cpu-batch", "/app/cpu-model"
  with port_forward(NS) as GATEWAY:
    main(args.cpu)
