# Shared workload benchmark

How much sooner can a team finish the same queue when experiments share workers? Run from the repository root. The [driver](../k8s/benchmark.py) uses the Tinker SDK and prints a JSON report to stdout. It never provisions or resizes a cluster.

## Try it on CPU

```sh
pip install -e '.[worker]' 'tinker==0.43.0'
python -m k8s.benchmark > bursty.json
python -m k8s.benchmark --pause 0 > continuous.json
python -m k8s.benchmark --split > reserved-inference.json
```

Local mode creates temporary loopback gateways and one CPU process per slot. It trains a randomly initialized two-layer Llama, samples from its actual LoRA weights and checks restored losses. It uses the [inline trainer](../test/execution.py) and a [CPU sampler](../test/helpers.py) without CUDA or vLLM. Use these runs to test scheduling and correctness. They cannot establish GPU throughput or savings.

For a quick smoke test, run `python -m k8s.benchmark --users 4 --slots 1 --steps 1 --pause 0`. The top-level `speedup` field compares the shared pool with dedicated slots. A value of 2 means the shared pool finished the queue in half the time. Add `--split` with at least two slots to test a third layout and report `split_speedup` against the same baseline.

## Try the split on Kubernetes

The [CPU demo](../k8s/cpu/kustomization.yaml) runs two gateways and four worker pods on one Linux node. It uses the real node daemon, trainer subprocesses and SQLite volumes. A tiny seeded Llama replaces the downloaded model, and a CPU sampler replaces vLLM. Each pool shares a local checkpoint PVC across its pods.

With Docker running and `kind` and `kubectl` on your path, run from the repository root.

```sh
pip install -e . 'tinker==0.43.0'
python -m k8s.demo
```

The [demo](../k8s/demo.py) builds a CPU image with a unique tag and creates a temporary kind cluster with a separate kubeconfig. It runs the 20-account workload, restarts the batch gateway beyond the worker lease, restores both test trainers and drains one worker pod. It checks forward losses across both interruptions and removes the cluster and image tag. Each run prints a new directory under `build/shared-pool/` containing `split.json` and `e2e.json`.

To keep the pods running, use an existing disposable **single-node** cluster with a default storage class. Run `docker build --target cpu -t tinyrl:cpu .`, load that image into the node's container runtime and deploy with `kubectl apply -k k8s/cpu`. Forward the two `gateway` services in `tinyrl-cpu-batch` and `tinyrl-cpu-inference`, then use the split command below with `--model /app/cpu-model`. To repeat just the two recovery checks on the idle demo, run `python k8s/e2e.py --cpu`.

## Run on Kubernetes

Use dedicated test capacity with the same worker image, single-GPU model, hardware, cache conditions and storage in each layout. Each independent gateway needs **its own database and checkpoint prefix**. The controller's storage sweep knows only about its own checkpoints.

- **Shared** uses one gateway with four slots. All users submit immediately. The controller can reuse trainers and batch compatible samples.
- **Dedicated** uses four independent one-slot gateways. Each admits one experiment at a time from a common FIFO and keeps that slot through every pause. A trainer and sampler can alternate on the same slot. Setting `openrl.exclusive` on a trainer would prevent this handoff.
- **Split** reserves one slot for interactive inference. The other three serve training, evaluation and RL, including rollout generation. All clients submit immediately. Keeping RL sampling with its trainer lets both read the same checkpoints.

Point the driver at existing [TinyRL services](kubernetes.md) through port forwards or internal URLs. To reuse the same four GPUs, reconfigure the test deployment between commands. This example uses one four-slot gateway on port 18000, one slot each on ports 18001–18004, then the [split deployment](kubernetes.md#reserve-one-gpu-for-inference) on ports 18005 and 18006.

```sh
python -m k8s.benchmark --model Qwen/Qwen3-0.6B \
  --shared http://127.0.0.1:18000 > shared.json
python -m k8s.benchmark --model Qwen/Qwen3-0.6B \
  --dedicated http://127.0.0.1:18001 http://127.0.0.1:18002 \
              http://127.0.0.1:18003 http://127.0.0.1:18004 > dedicated.json
python -m k8s.benchmark --model Qwen/Qwen3-0.6B \
  --split http://127.0.0.1:18005 http://127.0.0.1:18006 > split.json
```

The driver allows 30 seconds for workers to register and requires idle gateways. Every account must appear in exactly one gateway's service records. In split mode it must appear on the expected side. Live mode submits real work. LoRA state checkpoints expire after one hour. Use `--slots` for a different pool size and `--price` for the cost of one GPU-hour in your own currency. Each client supplies its own `openrl.account` label, so this exercise assumes trusted users. It does not test tenant isolation.

## Read the result

The default queue has 20 accounts, five per workload, and four steps per account. LoRA clients train continuously and check a final restore into a new trainer. RL clients publish weights, sample eight tokens, wait one second for a synthetic reward and update the policy. Inference clients generate eight tokens per request. Evaluation clients score a fixed sequence. Both pause between requests.

- **Throughput** counts completed jobs per allocated slot-hour. Divide dedicated elapsed time by shared elapsed time for the speedup at equal capacity. Include every slot for the whole batch, even during idle periods. Infrastructure provisioning and post-session worker cleanup are outside the timer.
- **Latency** uses nearest-rank p95. Time to first training step starts at batch submission and includes admission, creation and the first optimizer update. Request latency times individual SDK operations, including model creation. It excludes waiting for a dedicated slot. The restore timer measures the create-from-checkpoint call with optimizer state. At the default size, first-step and restore p95 are the slowest observations among ten trainers and five restores, respectively.
- **Interactive inference** has two timers. `inference_first_p95_s` covers submission through first response, including admission. `inference_sample_p95_s` measures individual generation requests after admission, including the first generation. Both exclude RL rollouts.
- **Fairness** uses Jain's index on inverse completion times within each workload. A value near one means similar turnaround among peers. Per-account `service_ms` is the controller's time allocation, independent of the hardware utilization counters.

Repeat the layouts with the same `--seed`, `--users`, `--steps`, `--tokens` and `--pause`. Use several seeds to vary FIFO order and report the median of paired speedups. When running layouts together, consecutive seeds cycle through all possible orders. Try `--steps 32 --pause 0` to reduce the influence of model startup. A failed request, incomplete rollout or restore mismatch invalidates the trial.
