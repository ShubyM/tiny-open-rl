"""Build the CPU image, exercise the split pools in a disposable kind cluster and save the reports."""

import argparse
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path

from k8s.e2e import port_forward

ROOT = Path(__file__).resolve().parents[1]


def demo(tmp):
  cluster = f"tinyrl-demo-{secrets.token_hex(5)}"
  output = ROOT / "build" / "shared-pool" / cluster
  env = {**os.environ, "KUBECONFIG": str(tmp / "config"), "KIND_EXPERIMENTAL_PROVIDER": "docker"}

  def run(*args, cwd=ROOT, **options):
    return subprocess.run(args, cwd=cwd, env=env, check=True, **options)

  with ExitStack() as cleanup:
    # Use the fixed manifest tag only inside the disposable node.
    image = f"docker.io/library/tinyrl:{cluster}"
    run("docker", "build", "--target", "cpu", "--load", "-t", image, ".")
    cleanup.callback(run, "docker", "image", "rm", image)
    run("kind", "create", "cluster", "--name", cluster)
    cleanup.callback(run, "kind", "delete", "cluster", "--name", cluster)
    context = run("kubectl", "config", "current-context", capture_output=True, text=True).stdout.strip()
    if context != f"kind-{cluster}":
      raise RuntimeError(f"unexpected Kubernetes context {context!r}")
    run("kind", "load", "docker-image", image, "--name", cluster)
    node = run("kind", "get", "nodes", "--name", cluster, capture_output=True, text=True).stdout.strip()
    run("docker", "exec", node, "ctr", "-n", "k8s.io", "images", "tag", image, "docker.io/library/tinyrl:cpu")
    run("kubectl", "apply", "-k", "k8s/cpu")
    for pool in ("tinyrl-cpu-batch", "tinyrl-cpu-inference"):
      for resource in ("statefulset/gateway", "deployment/node-daemon"):
        run("kubectl", "-n", pool, "rollout", "status", resource, "--timeout=180s")

    output.mkdir(parents=True)
    print(f"Writing reports to {output}", flush=True)
    with (
      port_forward("tinyrl-cpu-batch", env=env) as batch,
      port_forward("tinyrl-cpu-inference", env=env) as inference,
      (output / "split.json").open("w") as report,
    ):
      run(
        sys.executable, "-m", "k8s.benchmark", "--model", "/app/cpu-model", "--split", batch, inference, stdout=report
      )
    run(sys.executable, ROOT / "k8s/e2e.py", "--cpu", cwd=output)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.parse_args()
  for tool in ("docker", "kind", "kubectl"):
    if not shutil.which(tool):
      parser.error(f"install {tool} to run the demo")
  if not find_spec("tinker") or not find_spec("aiohttp"):
    parser.error("install the client dependencies with pip install -e . tinker==0.43.0")
  with tempfile.TemporaryDirectory() as folder:
    demo(Path(folder))
