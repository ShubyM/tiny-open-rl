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
pip install -e ".[worker]"      # or `pip install -e .` on a CPU-only gateway host
python -m tinyrl.api.gateway &  # Tinker HTTP API and controller (:8000) — or `tinyrl-gateway`
python -m tinyrl.node           # runs assigned tasks on local GPUs — or `tinyrl-node`
```

Run one `gateway` (persisting durable state in `TINYRL_DB`) and one `node` daemon per GPU machine (set `CONTROL_URL`, `GPUS`).

- **Checkpoints:** Stored under `CKPT/objects/<version>` (default `/tmp/tinyrl`). Point `CKPT` at a bucket (`gs://...`, `s3://...`; `pip install .[gcs]` for GCS) to persist and share checkpoints across nodes.
- **Kubernetes:** Build [Dockerfile](Dockerfile) (default GPU `node` stage; optional `--target gateway` for a slim CPU-only gateway image), set `CKPT` in [k8s/kustomization.yaml](k8s/kustomization.yaml), and run `kubectl apply -k k8s/` on nodes labeled `tinyrl-gpu=true`. Verify cluster resilience with `python k8s/e2e.py`. See [docs/kubernetes.md](docs/kubernetes.md).

## Architecture

```mermaid
flowchart TD
  G["Gateway + Controller (CPU)"] <-->|SQLite WAL| D[("Relational State")]
  N["Node daemon (GPU)"] <-->|"/internal/ws (msgpack)"| G
  N -->|Unix IPC| T["Trainer ranks"]
  N -->|Engine calls| V["vLLM"]
  T & V <-->|"Checkpoints + stability blobs"| C[("Store")]
```

Each GPU node holds one full-duplex msgpack WebSocket (`/internal/ws`) to the controller. Treating GPU VRAM across the fleet as a directly paged cache of training runs and sampler engines, nodes send full level-triggered `NodeSnapshot`s and receive `NodePlan`s containing desired `WorkerGoal`s (GPU block + `keep_runs`), `Grant` dispatches, `want_samples`, off-GPU staging/sweep directives, and `ack` keys. Nodes reconcile `park`, `resume`, `drop`, save-on-evict, and `stop` locally against `WorkerGoal`, buffering `Completion`, `SavedSnap`, and sequenced `Parked` reports in one outbox until their exact identities are acknowledged. A grant and completion use `attempt=None` for stateful training and an integer attempt for replayable sampling. Deploy gateway and node from the same revision when the internal protocol changes. Outstanding GPU grants reserve one quantum in EEVDF projected lag before the next grant is chosen. Placement and GPU selection share one per-pass worker record; absence from a desired goal expresses eviction or detachment, and the controller reconciles ownership once when applying those goals.

- **One run/request model, explicit persistence:** `RunState` and `RequestState` describe both training and sampling through [db.py](tinyrl/control/db.py). Training runs, commands, and replies use SQLite WAL (`SCHEMA_VERSION = 4`); sampling runs, byte-bounded queues, deduplication, and LRU replies stay in RAM in [samples.py](tinyrl/control/samples.py), alongside asynchronous completion cursors. `Controller.finish` shares completion accounting and validates both ownership and sampling attempts. Sampling retains `429` backpressure, `410` on evicted promises, submission-time version pinning, and failover. There is no RAM mirror of durable training state.
- **Replay-safe maintenance:** The node reserves a GPU block before awaiting resume, retains residency if physical cleanup fails, and waits for save/park acknowledgements before starting conflicting work. SQLite records consumed save reports so replay cannot overwrite newer state after a run returns to the same worker. Schema v4 adds this receipt table to v3 without rewriting existing runs or commands; receipts are removed when their boot is fenced.
- **Layered EEVDF fleet paging:** [policy.py](tinyrl/control/policy.py) holds pure waterfilling, EEVDF + projected lag, sample admission, and GPU/node math; [pager.py](tinyrl/control/pager.py) takes one pending-request view for both roles, keeps private per-worker `(node_id, wid)` quantum/grace timers (pruned each pass), and emits `WorkerGoal`s + staging while claiming ready work; and [controller.py](tinyrl/control/controller.py) coordinates the ledger, completion cursors, live `NodeConn`s, and the swappable `scheduler` over `sync(NodeSnapshot) -> NodePlan`.
- **Trainers, samplers, and store:** Trainers run as isolated synchronous PyTorch/PEFT processes (FSDP via `torchrun` across multiple GPUs) with bf16 forward, fp32 master weights + AdamW state, `cispo`/`dro`/`gspo`/`stable_reinforce` and FX custom losses ([losses.py](tinyrl/workers/losses.py)), and pinned host-memory parking. Samplers drive isolated vLLM processes (with optional CRIU snapshots). [store.py](tinyrl/storage/store.py) stores immutable `safetensors` checkpoints and `stable_reinforce` top-k blobs across local cache, peer HTTP, and async bucket uploads, with SQLite recording only byte-range metadata.

## Code layout

See [the runtime simplification notes](docs/simplification.md) for the first pass and [the shared-ledger follow-up](docs/shared-ledger.md) for the current design, measurements, and validation.

`tinyrl/` is organized into two independent runtime planes (CPU control/gateway vs. GPU node/workers) over a shared leaf/protocol layer—enforced as a strict acyclic DAG by [test/test_architecture.py](test/test_architecture.py) (`python sz.py` counts token-bearing lines). Start with [controller.py](tinyrl/control/controller.py), [pager.py](tinyrl/control/pager.py), and [policy.py](tinyrl/control/policy.py).

| Layer | File | Responsibility |
|---|---|---|
| **Core / Protocol** | [tinyrl/types.py](tinyrl/types.py) | Stdlib-only domain types, `Charge`, node protocol frames, and custom-loss validator |
| | [tinyrl/helpers.py](tinyrl/helpers.py) | Cached env var lookup (`getenv`), `atomic_dir`, and NVTX `span` |
| | [tinyrl/wire.py](tinyrl/wire.py) | Tinker protobufs (`tinyrl/proto/`), numpy encoding, and stability packing |
| **Storage** | [tinyrl/storage/store.py](tinyrl/storage/store.py) | Safetensors + blob I/O, local cache, peer reads, async uploads, and sweep |
| | [tinyrl/storage/models.py](tinyrl/storage/models.py) | Base-model fetching and local caching |
| **Control (CPU)** | [tinyrl/control/db.py](tinyrl/control/db.py) | Shared run/request access; durable SQLite training and catalog state, bounded RAM sampling state |
| | [tinyrl/control/samples.py](tinyrl/control/samples.py) | Sampling RAM collections, asynchronous completion cursors, and notification waiters |
| | [tinyrl/control/policy.py](tinyrl/control/policy.py) | Pure waterfilling, EEVDF + projected lag, sample admission, GPU block selection, and placement |
| | [tinyrl/control/pager.py](tinyrl/control/pager.py) | Desired placement, staging, projected-lag grants, one worker scheduling record, and private EEVDF timers |
| | [tinyrl/control/controller.py](tinyrl/control/controller.py) | Shared completion state machine, live `NodeConn`s, and level-triggered `sync()` |
| | [tinyrl/control/estimator.py](tinyrl/control/estimator.py) | Framework-free model memory and GPU-width estimation |
| **Gateway (CPU)** | [tinyrl/api/gateway.py](tinyrl/api/gateway.py) | Tinker HTTP routes, `/internal/ws` channel, streaming TTL-evicted external weights, and `/metrics` |
| **Node (GPU)** | [tinyrl/node.py](tinyrl/node.py) | Level-triggered `NodePlan` reconciler, unified grant executor, `/internal/ws` client, staging, sweep, and drain |
| | [tinyrl/workers/accounting.py](tinyrl/workers/accounting.py) | Monotonic GPU-time `Wave` accounting across overlapping calls |
| | [tinyrl/workers/process.py](tinyrl/workers/process.py) | Private Unix IPC and owned process-group supervision |
| | [tinyrl/workers/trainer.py](tinyrl/workers/trainer.py) | Synchronous trainer command loop, stability fetch, and checkpoint metadata |
| | [tinyrl/workers/losses.py](tinyrl/workers/losses.py) | Built-in RL losses and PyTorch FX custom-loss executor |
| | [tinyrl/workers/model.py](tinyrl/workers/model.py) | PyTorch/PEFT/FSDP2 training, token batching, chunked logprobs, and host parking |
| | [tinyrl/workers/sampler.py](tinyrl/workers/sampler.py) | Coalesced checkpoint loading, sample encoding, and Store-backed stability blobs |
| | [tinyrl/workers/vllm.py](tinyrl/workers/vllm.py) | vLLM engine lifecycle, checkpoint loading, and sleep/wake |
| | [tinyrl/workers/snapshot.py](tinyrl/workers/snapshot.py) | CRIU snapshots and restores for vLLM |

## Configuration

| Area | Variables |
|---|---|
| **Core** | `TINYRL_DB` (`/tmp/tinyrl.db`), `CONTROL_URL` (`http://127.0.0.1:8000`), `PORT` (`8000`), `WS_MAX_BYTES`, `DONE_FRAME_BYTES`, `GPUS` (`1`), `GPU_MEMORY_MIB`, `DRAIN_S` (`20`), `LEASE_MS`, `TICK`, `TICK_MS`, `WAIT`, `REPLY_TTL`, `SESSION_TTL`, `SESSION_GRACE` |
| **Storage** | `CKPT` (`/tmp/tinyrl`), `CKPT_CACHE`, `CKPT_CACHE_BYTES`, `CKPT_TTL`, `STABILITY_TTL`, `STABILITY_BYTES`, `SHARD_BYTES`, `SWEEP_S`, `MODEL_CACHE`, `MODEL_MIRROR` |
| **Scheduling** | `QUANTUM_MS` (`2000`), `MAX_QUANTUM_MS` (`15000`), `SWITCH_BUDGET` (`0.1`), `CYCLE_GRACE_MS` (`100`), `REBALANCE_MS` (`20000`), `SAMPLE_QUEUE_BYTES`, `SAMPLE_REPLY_BYTES` |
| **Execution** | `TOKEN_BUDGET`, `CHUNK`, `GRAD_CKPT`, `ENGINE`, `VLLM_ARGS`, `TINYRL_KV_BYTES`, `STABILITY_TOPK`, `TINYRL_SNAPSHOTS`, `DEBUG=1` |

## Test

```sh
python -m unittest discover -s test -t .                            # isolated SQLite Controller per test
TINKER_PYTHON=$(which python) python -m unittest test.test_tinker  # end-to-end via examples/tinker_sdk.py
python -m test.mutation                                             # control-plane mutation tests
SEED=3 CHAOS=1 python -m test.stress_fleet                          # randomized chaos & fleet stress test
```
