"""Render the deployments locally. These checks never connect to a cluster."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from k8s.demo import demo


class TestDemo(unittest.TestCase):
  def test_wrong_context_stops_before_apply_and_cleans_up_only_demo_resources(self):
    with tempfile.TemporaryDirectory() as folder, patch("k8s.demo.subprocess.run") as run:
      run.return_value.stdout = "another-cluster\n"
      with self.assertRaisesRegex(RuntimeError, "unexpected Kubernetes context"):
        demo(Path(folder))
      commands = [call.args[0] for call in run.call_args_list]
      create = next(cmd for cmd in commands if cmd[:3] == ("kind", "create", "cluster"))
      cluster = create[-1]
      self.assertTrue(cluster.startswith("tinyrl-demo-"))
      self.assertNotIn(("kubectl", "apply"), [cmd[:2] for cmd in commands])
      self.assertEqual(commands[-2], ("kind", "delete", "cluster", "--name", cluster))
      self.assertEqual(commands[-1], ("docker", "image", "rm", f"docker.io/library/tinyrl:{cluster}"))
      for call in run.call_args_list:
        self.assertEqual(call.kwargs["env"]["KUBECONFIG"], str(Path(folder) / "config"))


def render(layout):
  path = Path(__file__).resolve().parents[1] / "k8s" / layout
  docs = yaml.safe_load_all(subprocess.check_output(["kubectl", "kustomize", str(path)]))
  pools = {}
  for doc in docs:
    meta, kind = doc["metadata"], doc["kind"]
    namespace = meta["name"] if kind == "Namespace" else meta["namespace"]
    pool = pools.setdefault(namespace, {})
    if kind in pool:
      raise AssertionError(f"duplicate {kind} in {namespace}")
    pool[kind] = doc
  return pools


def pod(pool, kind):
  return pool[kind]["spec"]["template"]["spec"]


@unittest.skipUnless(shutil.which("kubectl"), "kubectl kustomize required")
class TestDeployment(unittest.TestCase):
  def test_default_keeps_one_daemon_per_gpu_node(self):
    pool = render("")["tinyrl"]
    self.assertEqual(pod(pool, "DaemonSet")["nodeSelector"], {"tinyrl-gpu": "true"})
    self.assertTrue(pool["ConfigMap"]["data"]["CKPT"])

  def test_split_routes_workers_to_their_own_gateway(self):
    for layout, prefix in [("split", "tinyrl"), ("cpu", "tinyrl-cpu")]:
      pools = render(layout)
      self.assertEqual(set(pools), {f"{prefix}-batch", f"{prefix}-inference"})
      for role, count in [("batch", 3), ("inference", 1)]:
        with self.subTest(layout=layout, role=role):
          pool = pools[f"{prefix}-{role}"]
          config = pool["ConfigMap"]
          data = config["data"]
          self.assertEqual(data.get("INFERENCE_ONLY", "0"), "1" if role == "inference" else "0")
          self.assertEqual(data["CONTROL_URL"], f"http://{pool['Service']['metadata']['name']}:8000")
          self.assertEqual(pool["StatefulSet"]["spec"]["replicas"], 1)
          self.assertEqual(pool["Deployment"]["spec"]["replicas"], count)
          for kind in ("StatefulSet", "Deployment"):
            container = pod(pool, kind)["containers"][0]
            self.assertEqual(container["envFrom"][0]["configMapRef"]["name"], config["metadata"]["name"])

  def test_gpu_workers_use_separate_checkpoint_prefixes_and_one_device_each(self):
    pools = render("split")
    roots = {pool["ConfigMap"]["data"]["CKPT"].rstrip("/") for pool in pools.values()}
    self.assertEqual(len(roots), 2)
    for pool in pools.values():
      worker = pod(pool, "Deployment")["containers"][0]
      self.assertEqual(worker["resources"]["limits"]["nvidia.com/gpu"], 1)
      self.assertFalse(worker.get("securityContext", {}).get("privileged"))

  def test_cpu_pods_share_only_their_namespace_checkpoint_volume(self):
    for pool in render("cpu").values():
      for kind in ("StatefulSet", "Deployment"):
        spec = pod(pool, kind)
        container = spec["containers"][0]
        self.assertEqual(container["image"], "tinyrl:cpu")
        self.assertNotIn("nodeSelector", spec)
        self.assertNotIn("nvidia.com/gpu", container.get("resources", {}).get("limits", {}))
        volumes = {v["name"]: v for v in spec["volumes"]}
        mounts = {m["mountPath"]: m["name"] for m in container["volumeMounts"]}
        checkpoint = volumes[mounts[pool["ConfigMap"]["data"]["CKPT"]]]
        self.assertEqual(
          checkpoint["persistentVolumeClaim"]["claimName"], pool["PersistentVolumeClaim"]["metadata"]["name"]
        )
