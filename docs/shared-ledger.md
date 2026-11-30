# Shared run and request state

This follow-up to PR #142 unifies training and sampling behavior while retaining
their different persistence requirements. Both use `RunState`, `RequestState`,
the same ledger API, `Controller.finish`, and one scheduler request snapshot.
Training remains durable in SQLite. Sampling remains in RAM.

## What was removed

- `TrainingRun`/`SampleEndpoint` and `TrainCmd`/`SampleItem` become two shared
  immutable state records: a slotted dataclass and a named tuple. A request's `attempt`
  is `None` for training and an integer for replayable sampling.
- Separate training and sampling completion algorithms become `Controller.finish`.
  Claim validation, counters, replies, fairness, and notifications share one
  path. Training mutations, snapshots, and deletion retain explicit rules.
- Submission, deduplication, inspection, cancellation, and run/account lookup
  use the common records. Sampling no longer carries a second fairness counter
  inside a separate endpoint object.
- The scheduler takes one pending/claimed request snapshot. It reuses that
  snapshot for staging, version eligibility, batching, and successful claims.
  `plan_node` needs no controller or database access. The trainer and sampler
  grant paths share their final residency, active-request, and pending updates.
- `SamplePool` holds RAM collections and completion cursors; its old separate
  run/request classes, planner queries, completion algorithm, and inspection
  layer are gone. `DB` owns the common access and storage operations.

The scheduler snapshot is disposable, not another authoritative queue. It
shallow-copies queue dictionaries and retains immutable request objects and
their existing ID keys. It does not copy request bodies. Claimed training heads
continue to block subsequent commands in the same run.

## Why sampling is not in SQLite

The first version of this PR attached an in-memory SQLite database and reused
the training tables for sampling. It reduced duplication but introduced a large
regression in the actual controller request path. The 4 KiB batched benchmark
fell from roughly 27,000 requests/s in #142 to roughly 2,700 in the initial SQL
draft. Bulk reads and fewer row conversions improved that draft, but did not
make its throughput competitive. Large schedule-on-submit queues also caused
existing cluster tests to exhaust their node leases.

That experiment has been removed. Sharing a state machine does not require
serializing ephemeral payloads through SQL. Sampling
keeps raw byte objects in memory, with the same queue/reply budgets, read-first
LRU eviction, deduplication, expiry, version pins, and retry attempts as #142.
The common lifecycle API needs neither an adapter hierarchy nor a second copy
of durable training state.

The request record uses a standard immutable named tuple for inexpensive claim
and retry updates. Each immutable `Run` reuses its derived worker specification;
replacement creates a fresh run and specification. This adds no queue cache or
mutable-state invalidation mechanism.

## Completion and failure ordering

`Controller.finish` first checks the exact owner and attempt, then prepares the
next immutable state with copied counters. Training completion commits its
request, reply, run, checkpoint, and billing changes in a SQLite transaction.
Sampling commits durable billing and stability provenance first, then removes
the RAM request and publishes the reply and counters. There is no `await`
between that commit and RAM publication. Fairness and waiter/cursor notifications
follow successful completion.

A failed durable write leaves sampling requests retryable and publishes no
result or notification. Replayed completions cannot bill twice. This preserves
#142's commit-then-RAM failure boundary: it does not promise rollback after an
arbitrary process failure during RAM publication. A controller restart loses
ephemeral sampling state, as before, while retaining durable training state.

The saved-report receipt protocol, worker ownership fencing, parking, CRIU,
training kernels, loss functions, and public Tinker request/response formats
are retained. The persistent schema is still v4 and its schema definition is
identical to #142. There is no new dependency or migration in this follow-up.

## Size and controller benchmarks

The unchanged `sz.py` counts production token-bearing lines. Tests, comments,
docstrings, and generated protobufs are excluded in every revision.

| Revision | Counted production lines |
| --- | ---: |
| PR #139 (`5d9637d`) | 6,190 |
| PR #142 (`04f5284`) | 5,998 |
| Current shared lifecycle | 5,934 |

This removes 64 lines from #142 and 256 lines (4.1%) from #139. The measurement
includes all production modules, not just the files made smaller.

Median controller requests per second:

| Workload | PR #142 | Initial SQL draft | Shared lifecycle with RAM | Change from #142 |
| --- | ---: | ---: | ---: | ---: |
| 4 KiB, batches of 256 | 24,292 | 2,733 | 24,973 | +2.8% |
| 4 KiB, schedule each submit | 2,879 | 338 | 3,095 | +7.5% |
| 4 KiB, 32 sampling endpoints | 21,865 | 2,216 | 22,507 | +2.9% |
| 256 KiB, batches of 64 | 6,268 | 810 | 5,868 | -6.4% |

Benchmark source: [test/bench_ledger.py](../test/bench_ledger.py).
Raw measurements and methodology: [ledger-benchmarks.json](ledger-benchmarks.json).
Each comparison uses three fresh-process runs on the same host. The #142 and
revised RAM runs alternate. Each request and reply has a distinct byte object;
reported workers remain present across waves, avoiding artificial worker loss.
The earlier SQL draft includes the missing idle-queue-count fix so it can run.

This measures submission, scheduler admission, completion/billing, reply reads,
and cursor acknowledgment. It does not measure HTTP/WebSocket transport, model
execution, GPU utilization, or training throughput. Small controller-only
differences should not be presented as production performance guarantees.

To reproduce, copy the same benchmark script into each checkout and run:

```sh
python -m test.bench_ledger --waves 80 --size 4096
python -m test.bench_ledger --waves 20 --size 4096 --batch 64 --schedule-each
python -m test.bench_ledger --waves 40 --size 4096 --endpoints 32
python -m test.bench_ledger --waves 40 --size 262144 --batch 64
```

## Validation

The existing full suite covers LoRA and full fine-tuning, gradients and optimizer
restoration, sharing/split/merge, wide workers, account fairness, gang
reservations, time slices, checkpoint transfer, stable/custom losses, sampling
options, replay, cancellation, and Tinker APIs. Four new shared-ledger tests cover
restart persistence, pinned retry/admission ordering, training FIFO blocking,
and failed completion followed by an exactly-once successful retry for both roles.

- Local full suite: 268 tests, 256 passed, 12 environment-dependent skips.
- All 10 targeted mutation checks detected their injected faults.
- Fleet chaos (`SEED=3 CHAOS=1 STEPS=8`): 193 successful calls, 11 expected failed
  calls, zero hung calls, with two injected crashes and one cancellation.
- Staging/version eligibility matched the preceding implementation in 20,000
  randomized cases. All 26 existing cluster/fleet scheduler tests passed with
  the RAM backend, including the scale-out cases that failed under SQL.
- Ruff lint/format and `git diff --check` passed. CI's production size limit is
  tightened from 6,000 to 5,950 lines.

The GitHub Actions result on the current PR head is the final integration gate;
it also runs the real Tinker SDK and native Unix-socket trainer processes.
This workspace cannot bind Unix sockets, has virtual process IDs, and has no
GPU. Local skips and CPU sampling fixtures do not establish CUDA, real vLLM,
distributed GPU, or CRIU parity.

## Limits of this reduction

This is a smaller shared lifecycle, not a demonstrated 4,500-line replacement.
The remaining worker states distinguish physical GPU ownership, active work,
maintenance, and unacknowledged reports. An attempted deletion of per-run save
retry deadlines failed an existing test: a failed save delayed a healthy sibling
run's save. That experiment was reverted. Those states should only be removed
when their behavior is preserved, rather than to meet a line-count target.
