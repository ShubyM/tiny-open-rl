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
| [k8s/namespace.yaml](../k8s/namespace.yaml) | Creates the `tinyrl` namespace |
| [k8s/gateway.yaml](../k8s/gateway.yaml) | Single-replica `StatefulSet` with a 10 GiB PVC for SQLite WAL + ClusterIP `Service` on `:8000` |
| [k8s/node-daemon.yaml](../k8s/node-daemon.yaml) | GPU `DaemonSet` with `shareProcessNamespace: true`, `/dev/shm` `emptyDir`, host SSD model cache, and `terminationGracePeriodSeconds: 25` |
| [k8s/kustomization.yaml](../k8s/kustomization.yaml) | Sets `CONTROL_URL`, `CKPT`, `CKPT_CACHE`, and container image |

### Deploy

1. Build and push [Dockerfile](../Dockerfile) to your container registry (default stage `node` for GPU pods; optional `--target gateway` builds a slim CPU-only image for `gateway`).
2. Update `CKPT` and `images[0].newName` in [k8s/kustomization.yaml](../k8s/kustomization.yaml).
3. Label GPU nodes with `tinyrl-gpu=true` (and adjust `GPUS` / `nvidia.com/gpu` in [k8s/node-daemon.yaml](../k8s/node-daemon.yaml) to match your node GPU count).
4. Apply and verify:
   ```sh
   kubectl apply -k k8s/
   PROJECT=<gcp-project> ZONE=<gcp-zone> python k8s/e2e.py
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
| Trainer process dies mid-step | Node daemon reaps process group and reports the failed request; controller fails in-flight command and marks run `lost` | Client calls `load_state` from last checkpoint |
| Gateway restarts | PVC retains SQLite WAL; nodes report their current inventory and retry unacknowledged completions and saves | Continues seamlessly; unacknowledged trainer claims replay |
| Node drained (`SIGTERM` / taint) | Node sets `draining=True`; controller stops granting work. The node reports saved revisions on its next pull, stops workers, and flushes uploads | Runs resume transparently on healthy nodes from saved snapshots |
| Node dies suddenly | Lease expires after `LEASE_MS` (10 s); `boot_id` is fenced; samples fail over automatically, dirty trainers marked `lost` | Samplers retry automatically; trainers recover via `load_state` |

## Verification

- **Unit & integration tests:** `python -m unittest discover -s test -t .`
- **Mutation tests:** `python -m test.mutation`
- **Chaos stress test:** `SEED=3 CHAOS=1 python -m test.stress_fleet`
- **Formal TLA+ checks:** See [docs/model/README.md](model/README.md)
- **Live GKE fault-injection suite:** [k8s/e2e.py](../k8s/e2e.py) exercises `trainer_killed`, `gateway_restarted`, `node_drained`, `node_died`, and `no_leaks`
