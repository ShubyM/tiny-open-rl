# tiny-open-rl

The [Tinker](https://thinkingmachines.ai/tinker/) training API, built on SQLite, GPU node daemons, and PyTorch.

The unmodified Tinker SDK supports LoRA adapters and full fine-tunes.

```python
client = tinker.ServiceClient(base_url="http://localhost:8000", api_key="tml-tinyrl")
trainer = client.create_lora_training_client(base_model="Qwen/Qwen3-0.6B", rank=8).result()

for batch in data:
  trainer.forward_backward(batch, "importance_sampling")
  trainer.optim_step(types.AdamParams(learning_rate=4e-5))

sampler_path = trainer.save_weights_for_sampler("step-100").result().path
```

`base_model` can be a Hugging Face ID or any fsspec path (`gs://...`, `s3://...`, `/mnt/models/...`) containing `config.json` and `*.safetensors`. Pass `user_metadata={"openrl.fine_tuning_type": "full"}` for a full fine-tune or `{"openrl.exclusive": "true"}` for a dedicated worker.

## Quickstart

```sh
pip install -e ".[worker]"
tinyrl-gateway &  # Tinker API on port 8000
tinyrl-node       # runs assigned work on local GPUs
```

For a controller-only install, run `pip install -e .`. Run one gateway per SQLite file (`TINYRL_DB`). A second gateway using the same file fails at startup because only the first receives the nodes' heartbeats. On each Linux GPU machine, set `CONTROL_URL` to the gateway and `GPUS` to the local GPU count, then start one node daemon.

- Set `CKPT` to a shared bucket such as `gs://...` or `s3://...` for multi-node checkpoints. Local runs default to `/tmp/tinyrl/objects/<version>`. Install `.[gcs]` for GCS.
- For [Kubernetes](docs/kubernetes.md), build the [image](Dockerfile), set its registry and `CKPT` in [kustomization.yaml](k8s/kustomization.yaml), then run `kubectl apply -k k8s/` on a cluster with nodes labeled `tinyrl-gpu=true`.

To share a cluster, [reserve one GPU for inference](docs/kubernetes.md#reserve-one-gpu-for-inference) and let training, RL and evaluation share three. Run `python -m k8s.demo` to [try it on a temporary CPU cluster](docs/shared-pool.md#try-the-split-on-kubernetes). To compare all three layouts without Kubernetes, use [the local benchmark](docs/shared-pool.md#try-it-on-cpu).

## Follow a request

```mermaid
flowchart TD
  G["Gateway + controller"] <-->|SQL| D[("SQLite DB")]
  N["Node daemon"] <-->|"take (msgpack)"| G
  N -->|Unix IPC| T["Trainer ranks"]
  N -->|Engine calls| V["vLLM"]
  T & V <-->|Checkpoints| C[("Store")]
```

1. **Submit.** The [gateway](tinyrl/api/gateway.py) returns a request ID. [`Controller.submit_command`](tinyrl/control/controller.py) checks for retries and adds the command to the [queue](tinyrl/control/queue.py). Each trainer has a FIFO in SQLite. [Sampling sessions](tinyrl/control/samples.py) keep requests in memory, grouped by checkpoint version.
2. **Schedule.** A [node](tinyrl/node.py) calls `take` with its GPU inventory, results and saved revisions. The [scheduler](tinyrl/control/scheduler.py) plans across the fleet but claims work only for that node. [Fairness rules](tinyrl/control/fairness.py) divide a worker's GPU time among the accounts sharing its batch.
3. **Execute.** A [trainer](tinyrl/workers/trainer.py) runs [PyTorch](tinyrl/workers/model.py) and [losses](tinyrl/workers/losses.py). A [sampler](tinyrl/workers/sampler.py) loads staged weights into [vLLM](tinyrl/workers/vllm.py). Both read immutable checkpoints from the [store](tinyrl/storage/store.py).
4. **Acknowledge.** The node keeps results until `take` succeeds. The controller accepts a sample result only for the current worker, node, boot and attempt. A moving trainer keeps its weights until the controller acknowledges its exact saved revision.

The SDK receives HTTP 429 when the sampling queue is full and HTTP 410 when a reply has been evicted. Once a client finishes its session, late heartbeats and requests to create new trainers or samplers return HTTP 410. A new sampling session can appear in `/api/v1/scheduling` before its first worker. Idle sessions list compatible workers already in the fleet.

## Other entry points

| Area | Source |
|---|---|
| Protocol | [Domain and RPC types](tinyrl/types.py) · [Tinker codecs and stability data](tinyrl/wire.py) |
| Metadata | [Session and checkpoint routes](tinyrl/api/resources.py) · [Queries](tinyrl/control/queries.py) · [SQLite transactions](tinyrl/control/db.py) · [Schema version](tinyrl/control/upgrade.py) |
| GPU resources | [Size estimates](tinyrl/control/estimator.py) · [GPU time accounting](tinyrl/workers/accounting.py) |
| Processes | [Worker supervision and IPC](tinyrl/workers/process.py) · [CRIU snapshots](tinyrl/workers/snapshot.py) |
| Cache | [Base model fetching](tinyrl/storage/models.py) · [Atomic publication](tinyrl/helpers.py) |

The gateway upgrades PR #139's SQLite tables in place on first startup and preserves training commands, replies and checkpoint references. Drain and upgrade the gateway and daemons together when switching to the pull protocol.

## Configuration

| Area | Variables |
|---|---|
| **Core** | `TINYRL_DB` (`/tmp/tinyrl.db`), `CONTROL_URL` (`http://127.0.0.1:8000`), `PORT` (`8000`), `GPUS` (`1`), `GPU_MEMORY_MIB`, `DRAIN_S` (`20`), `LEASE_MS`, `TICK`, `TICK_MS`, `WAIT`, `REPLY_TTL`, `SESSION_TTL`, `SESSION_GRACE` |
| **Storage** | `CKPT` (`/tmp/tinyrl`), `CKPT_CACHE`, `CKPT_CACHE_BYTES`, `CKPT_TTL`, `STABILITY_TTL`, `STABILITY_BYTES`, `SHARD_BYTES`, `SWEEP_S`, `MODEL_CACHE`, `MODEL_MIRROR` |
| **Scheduling** | `QUANTUM_MS` (`2000`), `MAX_QUANTUM_MS` (`15000`), `SWITCH_BUDGET` (`0.1`), `CYCLE_GRACE_MS` (`100`), `REBALANCE_MS` (`20000`), `SAMPLE_QUEUE_BYTES`, `SAMPLE_REPLY_BYTES` |
| **Execution** | `TOKEN_BUDGET`, `CHUNK`, `GRAD_CKPT`, `ENGINE`, `VLLM_ARGS`, `STABILITY_TOPK`, `TINYRL_SNAPSHOTS`, `DEBUG=1` |

## Test

```sh
python -m unittest discover -s test -t .                            # isolated SQLite database per test
TINKER_PYTHON=$(which python) python -m unittest test.test_tinker  # end-to-end via examples/tinker_sdk.py
python -m test.mutation                                             # control-plane mutation tests
SEED=3 CHAOS=1 python -m test.stress_fleet                          # randomized chaos & fleet stress test
```
