# tiny-open-rl

The [Tinker](https://thinkingmachines.ai/tinker/) training API, built on SQLite, GPU node daemons, and PyTorch.

The unmodified Tinker SDK trains and samples through it for both LoRA adapters and full fine-tunes:

```python
client = tinker.ServiceClient(base_url="http://localhost:8000")
trainer = client.create_lora_training_client(base_model="Qwen/Qwen3-0.6B", rank=8)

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

Install `pip install -e .` on a controller-only machine. Run one gateway with its SQLite file at `TINYRL_DB` and one node daemon per Linux GPU machine. Worker processes use GNU coreutils `timeout` to reap their process groups. Set `CONTROL_URL` to the gateway and `GPUS` to the local GPU count.

- **Checkpoints:** Stored under `CKPT/objects/<version>` (default `/tmp/tinyrl`). Point `CKPT` at a bucket (`gs://...`, `s3://...`; `pip install .[gcs]` for GCS) to persist and share checkpoints across nodes.
- **Kubernetes:** Build [Dockerfile](Dockerfile), set `CKPT` in [k8s/kustomization.yaml](k8s/kustomization.yaml), and run `kubectl apply -k k8s/` on nodes labeled `tinyrl-gpu=true`. Verify cluster resilience with `python k8s/e2e.py`. See [docs/kubernetes.md](docs/kubernetes.md).

## Architecture

```mermaid
flowchart TD
  G["Gateway + controller"] <-->|SQL| D[("SQLite DB")]
  N["Node daemon"] <-->|"take (msgpack)"| G
  N -->|Unix IPC| T["Trainer ranks"]
  N -->|Engine calls| V["vLLM"]
  T & V <-->|Checkpoints| C[("Store")]
```

Each GPU node sends its physical inventory, completed calls and saved run revisions in one `take` request. The controller records the results and returns the next training command or sample batch with its worker and GPU block. Outstanding grants count toward the account’s GPU share. A node holds each result until it receives a successful response. When a training run moves, the source keeps its weights until the controller acknowledges the saved revision.

The gateway reads and extends PR #139’s SQLite tables in place on first startup. Training commands, replies and checkpoint references retain their original IDs and contents. Drain and upgrade the gateway and daemons together when switching to the pull protocol.

- **Training and sampling state.** SQLite owns the training FIFO, its current worker claim and the published result. Each sampling session owns its in-memory queue. Sampling returns HTTP 429 when the queue is full and HTTP 410 when a reply has been evicted. [Controller](tinyrl/control/controller.py) · [Command queue](tinyrl/control/queue.py)
- **Fleet scheduling.** On each pull the scheduler matches queued work to GPU blocks across the fleet, using measured GPU time to order accounts and runs. The requesting node receives its grants and any checkpoint or parking instructions. A trainer can publish its snapshot and change hosts when local capacity changes or its account has waited for service. The scheduling API lists a sampling session as soon as it is created. Its worker list stays empty until a compatible sampler is observed or receives a grant. Idle sessions list compatible workers already in the fleet. [Scheduler](tinyrl/control/scheduler.py)
- **Trainers, samplers, and storage.** Trainers run as isolated synchronous PyTorch/PEFT processes (FSDP via `torchrun` across multiple GPUs) with bf16 forward passes, fp32 master weights, and AdamW. They support `cispo`, `dro`, `gspo`, and `stable_reinforce`. Idle trainers can move their weights and gradients to host memory. Samplers drive isolated vLLM processes (with optional CRIU snapshots). [store.py](tinyrl/storage/store.py) handles immutable `safetensors` checkpoints across local cache, peer HTTP, and async bucket uploads. SQLite records top-k inputs from the accepted sample and pins them when a `stable_reinforce` command is queued.

## Code layout

`tinyrl/` is kept small (`python sz.py` counts token-bearing lines). A training request goes from the HTTP gateway to the controller, which queues the command for a node. The SQLite connection owns the session and checkpoint records. Listing and search read those same tables.

| File | Responsibility |
|---|---|
| [tinyrl/control/controller.py](tinyrl/control/controller.py) | Trainer and sampler request lifecycle, node leases, and fenced completions |
| [tinyrl/control/queries.py](tinyrl/control/queries.py) | SQL queries for listing training runs and searching sessions and checkpoints |
| [tinyrl/control/queue.py](tinyrl/control/queue.py) | Training and sampling queues, worker claims and reply lookup |
| [tinyrl/control/samples.py](tinyrl/control/samples.py) | Bounded sampling replies and per-client completion cursors |
| [tinyrl/control/db.py](tinyrl/control/db.py) | SQLite connection, transactions, session records and checkpoint metadata |
| [tinyrl/control/scheduler.py](tinyrl/control/scheduler.py) | Match run heads to physical GPUs and plan checkpoint staging and handoffs |
| [tinyrl/control/fairness.py](tinyrl/control/fairness.py) | Account service shares, run ordering, and admission to sampler slots |
| [tinyrl/workers/accounting.py](tinyrl/workers/accounting.py) | Monotonic GPU-time accounting across overlapping calls |
| [tinyrl/node.py](tinyrl/node.py) | Local worker reconciliation, GPU handoff, off-GPU staging, drain, and RPC client |
| [tinyrl/workers/process.py](tinyrl/workers/process.py) | Private Unix IPC and owned process-group supervision |
| [tinyrl/control/estimator.py](tinyrl/control/estimator.py) | Framework-free model memory and GPU-width estimation |
| [tinyrl/api/gateway.py](tinyrl/api/gateway.py) | Tinker HTTP routes, the `/internal/take` RPC, and `/metrics` |
| [tinyrl/api/resources.py](tinyrl/api/resources.py) | Session and checkpoint routes and expiring weight transfers |
| [tinyrl/wire.py](tinyrl/wire.py) | Tinker protobufs, numpy encoding, and stability packing |
| [tinyrl/types.py](tinyrl/types.py) | Domain types, node observations, and GPU grants |
| [tinyrl/workers/trainer.py](tinyrl/workers/trainer.py) | Synchronous trainer command loop and checkpoint metadata |
| [tinyrl/workers/model.py](tinyrl/workers/model.py) | PyTorch/PEFT training, RL losses, token batching, and host parking |
| [tinyrl/workers/sampler.py](tinyrl/workers/sampler.py) | Engine calls and encoding sample replies with optional top-k data |
| [tinyrl/workers/vllm.py](tinyrl/workers/vllm.py) | vLLM engine lifecycle, checkpoint loading, and sleep/wake |
| [tinyrl/workers/snapshot.py](tinyrl/workers/snapshot.py) | CRIU snapshots and restores for vLLM |
| [tinyrl/storage/store.py](tinyrl/storage/store.py) | Safetensors I/O, local cache, peer reads, and async uploads |
| [tinyrl/storage/models.py](tinyrl/storage/models.py) | Base-model fetching and local caching |
| [tinyrl/helpers.py](tinyrl/helpers.py) | NVTX ranges, environment settings, and atomic directory creation |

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
