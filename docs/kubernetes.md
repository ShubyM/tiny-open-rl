# tinyrl on Kubernetes

## Deployment topology

One `gateway` StatefulSet pod hosts the Tinker HTTP API, the SQLite database (`TINYRL_DB=/data/tinyrl.db`), and the fleet controller at `POST /internal/take`. One `node-daemon` DaemonSet pod runs per GPU node (`tinyrl-gpu=true`), holding all GPUs on that node and managing isolated trainer and vLLM sampler subprocesses.

```mermaid
flowchart LR
  SDK["Tinker SDK"] --> GW["gateway (StatefulSet, 1 replica)"]
  GW <-->|"SQLite WAL"| DB[("PVC /data/tinyrl.db")]
  ND["node-daemon (DaemonSet, 1/GPU node)"] <-->|"POST /internal/take (msgpack)"| GW
  ND -->|"Unix IPC"| TR["trainer / torchrun ranks"]
  ND -->|"HTTP / UDS"| V["vLLM (optional CRIU snapshots)"]
  TR & V <-->|"safetensors + stability blobs"| ST[("Store: /dev/shm cache, peer HTTP, GCS/S3")]
```

| Manifest | Purpose |
|---|---|
| [k8s/base/namespace.yaml](../k8s/base/namespace.yaml) | Creates the pool's namespace |
| [k8s/base/gateway.yaml](../k8s/base/gateway.yaml) | Single-replica `StatefulSet` with a 10 GiB PVC for SQLite WAL + ClusterIP `Service` on `:8000` |
| [k8s/node-daemon.yaml](../k8s/node-daemon.yaml) | GPU `DaemonSet` with `shareProcessNamespace: true`, `/dev/shm` `emptyDir`, host SSD model cache, and `terminationGracePeriodSeconds: 25` |
| [k8s/kustomization.yaml](../k8s/kustomization.yaml) | Sets the checkpoint prefix and image. The [base](../k8s/base/kustomization.yaml) supplies the gateway URL and cache path. |

### Deploy

1. Build and push [Dockerfile](../Dockerfile) to your container registry (default stage `node` for GPU pods; optional `--target gateway` builds a slim CPU-only image for `gateway`).
2. Update `CKPT` and `images[0].newName` in [k8s/kustomization.yaml](../k8s/kustomization.yaml).
3. Label GPU nodes with `tinyrl-gpu=true` (and adjust `GPUS` / `nvidia.com/gpu` in [k8s/node-daemon.yaml](../k8s/node-daemon.yaml) to match your node GPU count).
4. Apply the deployment and check both rollouts.
   ```sh
   kubectl apply -k k8s/
   kubectl -n tinyrl rollout status statefulset/gateway
   kubectl -n tinyrl rollout status daemonset/node-daemon
   ```

## Reserve one GPU for inference

Use the [split deployment](../k8s/split/kustomization.yaml) for trusted teams when training interferes with interactive requests. Each pool has a gateway, a SQLite volume and its own workers. Clients choose an endpoint when they create a Tinker session.

| In-cluster URL | GPUs | Work |
|---|---:|---|
| `http://gateway.tinyrl-batch.svc:8000` | 3 | Training, evaluation and RL, including sampling from a trainer's checkpoints |
| `http://gateway.tinyrl-inference.svc:8000` | 1 | Interactive sampling. `INFERENCE_ONLY=1` rejects training requests with HTTP 403. |

The [worker Deployment](../k8s/split/pool/worker.yaml) requests one GPU per pod. Use single-GPU models and a device plugin that allocates whole GPUs. Workers can share a host. They start without privileged CRIU or a shared host cache. The reserved GPU stays with inference even when idle. Updating the one inference worker briefly interrupts service.

1. Set the image and two **disjoint** `CKPT` prefixes in [k8s/split/kustomization.yaml](../k8s/split/kustomization.yaml). Give each pool access to its own prefix. Each controller independently sweeps unreferenced checkpoints. Keep the prefixes separate from other deployments too.
2. Label nodes with four available GPUs in total using `tinyrl-pool=split`. Keep the original DaemonSet off these nodes. To change batch capacity, edit [the replica count](../k8s/split/batch/kustomization.yaml).
3. Check the target cluster, then deploy the complete overlay.

```sh
kubectl config current-context
kubectl apply -k k8s/split
for ns in tinyrl-batch tinyrl-inference; do
  kubectl -n "$ns" rollout status statefulset/gateway
  kubectl -n "$ns" rollout status deployment/node-daemon
done
```

Use `GET /api/v1/scheduling` on each gateway to check `nodes` and `inference_only`. The [workload benchmark](shared-pool.md#run-on-kubernetes) checks which gateway accounted for each job. Keep both services private. The reservation controls placement only. Clients supply their own account labels, and the API has no tenant authentication.

For example, a client running inside the cluster can use two sessions. The rollout sampler stays with its trainer on the batch gateway.

```python
import tinker

model = "Qwen/Qwen3-0.6B"
options = {"api_key": "tml-tinyrl", "user_metadata": {"openrl.account": "team-a"}}
with (
  tinker.ServiceClient(base_url="http://gateway.tinyrl-batch.svc:8000", **options) as batch,
  tinker.ServiceClient(base_url="http://gateway.tinyrl-inference.svc:8000", **options) as interactive,
):
  trainer = batch.create_lora_training_client(model, rank=8).result()
  rollout = trainer.save_weights_and_get_sampling_client().result()
  chat = interactive.create_sampling_client(base_model=model).result()
```

## Control plane & storage

Each node reports its GPU inventory, staged weights, completed calls and saved trainer revisions in one `/internal/take` request. The response acknowledges received results and grants work on specific GPU blocks. A node retries unacknowledged results on its next pull. A trainer moving between hosts resumes from the snapshot accepted for its last revision. [Controller](../tinyrl/control/controller.py)

External adapter uploads use a private `.tinyrl-uploads` directory beside `TINYRL_DB`. The gateway volume must have room for unfinished uploads. Clients can resume an unexpired upload after a gateway restart. [Upload routes](../tinyrl/api/resources.py)

Training weights, pending gradients and AdamW state live in immutable safetensors bundles. A node can read them from its local cache, a peer, or the configured bucket. Uploading the manifest last lets readers distinguish a complete bundle. [Checkpoint store](../tinyrl/storage/store.py)

With `TINYRL_SNAPSHOTS` configured, a compatible CRIU installation can restore an idle vLLM server and reload its model weights. The node falls back to a cold start when restore fails. [Sampler snapshots](../tinyrl/workers/snapshot.py)

Nodes stop their subprocesses on lease loss. On SIGTERM a node stops accepting grants, saves dirty runs within `DRAIN_S`, and flushes pending uploads. [Node daemon](../tinyrl/node.py)

## Failure behavior

| Failure | Behavior | Recovery |
|---|---|---|
| Trainer dies mid-step | The in-flight command fails and the controller marks the run `lost` | Restore the most recent saved checkpoint |
| Gateway restarts | SQLite retains trainer records and checkpoint metadata. Workers retry pending deliveries while their leases hold. Sampling sessions live in memory. | Recreate sampling sessions. If a worker lease expired, restore any `lost` trainers from checkpoints. |
| Worker drains on `SIGTERM` | The worker stops accepting grants, saves dirty runs and reports their revisions | A healthy worker can resume each acknowledged snapshot on the next request |
| Node dies suddenly | The lease expires after `LEASE_MS` (10 s by default). The controller fences the old worker and marks dirty trainers `lost`. | Samples retry on a healthy node. Restore lost trainers from checkpoints. |

Save before planned interruptions. A step count in SQLite does not guarantee that the corresponding model weights or optimizer state survived. With Tinker 0.43, restore on the same pool using the path returned by `save_state`.

```python
path = trainer.save_state("before-maintenance").result().path
# After the gateway and workers are available again
trainer = client.create_training_client_from_state_with_optimizer(path).result()
```

## Verification

Use the [shared workload benchmark](shared-pool.md) to compare throughput, latency and fairness on isolated test gateways.

- Run unit and integration tests with `python -m unittest discover -s test -t .`.
- Run mutation tests with `python -m test.mutation` and the chaos test with `SEED=3 CHAOS=1 python -m test.stress_fleet`.
- See [the TLA+ model](model/README.md) for formal checks.
- Run `python k8s/e2e.py --cpu` on the idle [CPU demo](shared-pool.md#try-the-split-on-kubernetes) to restart the batch gateway and drain a worker pod.

**Use dedicated test nodes for GKE fault injection.** Running `PROJECT=<gcp-project> ZONE=<gcp-zone> python k8s/e2e.py` kills a trainer, restarts the gateway, taints a node and resets a VM. The [suite](../k8s/e2e.py) checks checkpoint recovery, migration and worker cleanup. Allow three GPU slots for the two exclusive trainers and their sampler, with room to move a trainer when a node leaves.
