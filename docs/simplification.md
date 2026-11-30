# Runtime simplification

This document records the completed PR #142 pass. The next pass is documented in
[Shared run and request state](shared-ledger.md), including its storage experiment,
throughput comparison, and updated validation.

This pass starts at PR #139 (`5d9637d`) and includes the earlier worker-intent and unified-grant changes. The goal is fewer independent representations of the same fact while retaining the Tinker API, training and sampling behavior, scheduling policy, and failure recovery.

## Measured size

The repository's unchanged `sz.py` counts token-bearing production lines, excluding comments, docstrings, blank lines, tests, and generated protobufs.

| Revision | Counted production lines |
| --- | ---: |
| PR #139, `5d9637d` | 6,190 |
| First simplification, `3e04ee4` | 6,114 |
| Unified grants, `420b11f` | 6,074 |
| Completed pass | 5,998 |

The cumulative reduction is **192 lines, or 3.1%**. This includes fixes for reproduced lifecycle races and support for the installed SDK's restore request shape. The tests grew to cover those behaviors. This is not evidence that a feature-complete implementation can be cut by a third.

## Where state belongs

| Owner | Authoritative facts |
| --- | --- |
| SQLite | Training runs, exact saved state, command claims, replies, checkpoints, account service, boot fences, and consumed save reports |
| `SamplePool` | Ephemeral sample endpoints, queues, attempts, pinned versions, bounded replies, deduplication, and completion cursors |
| Controller's node connections | Last physical reports, current desired goals, lease deadlines, and push delivery state |
| Per-pass scheduler data | Placement, actionable demand, GPU reservations, and projected fairness for the current scheduling decision |
| Node daemon | Actual worker processes, GPU occupancy, active tasks, and reports awaiting acknowledgement |

Desired placement and physical occupancy remain distinct. A worker disappearing from a goal does not mean its GPU is free or that its unsaved state is recoverable.

## Removed duplication

- Training and sampling dispatch use `Grant` and return `Completion`. `attempt=None` identifies a stateful training command; integer attempts identify replayable sampling. Their distinct cancellation and durability rules remain explicit.
- One active-task registry and one report outbox replace parallel node registries. One maintenance handler handles save, drop, park, and close; retry delay for staging lives in the staging task.
- Placement and GPU allocation use one scheduling worker record. Location is its dictionary key; width and exclusivity come from `WorkerSpec`. The old `Placed` record, fixed-worker map, ready-run map, and duplicated priority function are gone.
- Desired `WorkerGoal`s express retention, detachment, and eviction. `Controller.apply_goals` reconciles owners once, retaining owners for outstanding claims and unsaved loaded runs. The scheduler no longer issues separate imperative detach/evict operations.
- Durable run creation and whole-record updates use `DB.save_run`. Claim and snapshot transitions retain their narrow conditional SQL writes. Session decoding and checkpoint attribute updates share their respective domain paths.
- Ordinary, alternative-target, and stability-head logprobs share one chunked gather path. Dense and CSR prompt targets share one scoring loop. Shared loading no longer maintains a duplicate active-waiter counter.

The scheduler still commits claims while selecting grants. Each successful grant changes projected GPU service and the next fair choice. A separate pure planner would need a second claim/queue model and commit-rejection handling. The current boundary removes duplicate placement actions while keeping that feedback direct.

## Completion and maintenance ordering

1. A node reserves its target GPU block before awaiting resume. A failed or interrupted resume retains occupancy until cleanup succeeds. A failed close cannot advertise the GPU as free.
2. Training results remain in the outbox until acknowledged. Outstanding mutation results block saving or dropping the worker's state.
3. A save report identifies its exact immutable version. The node waits for that report's acknowledgement before mutating the same run again.
4. SQLite records a save receipt in the same transaction as the owner-checked snapshot commit. A duplicate report cannot overwrite newer state after the run returns to the same worker. The receipt also records rejected reports so a later ownership change cannot make them valid.
5. Park reports have monotonically increasing node-local sequences. The controller processes each sequence once, and the node waits for acknowledgement before resuming that worker. Equal park durations are not treated as equal events.
6. Sample completion validates owner and attempt, commits durable billing/stability effects, and then publishes the RAM reply. SQL failure leaves the claim and reply cursor available for retry.

Boot fencing, receipt cleanup, and final owner cleanup share a transaction. Sampling claims are reclaimed only after that durable cleanup succeeds. Receipt-only boots receive the existing restart grace period, so receipts survive controller restart and are eventually removed through normal fencing. Receipts remain stored for the lifetime of a live boot.

## Feature coverage

| Behavior retained | Main verification |
| --- | --- |
| LoRA and full fine-tuning, named Adam state, pending gradients, recovery after failed mutation | `test_trainer`, `test_timeslice`, `test_api` |
| LoRA sharing, scale-out, split/merge, migration between nodes, wide workers | `test_scheduler`, `test_wide_rebind` |
| Account GPU-time fairness, overlapping sampling, weighted demand, time slices and gang reservations | `test_accounting`, `test_scheduler`, mutation checks |
| Pinned sampling versions, attempt fencing, cancellation, reply budgets and cursor polling | `test_ledger`, `test_sampler`, `test_api` |
| Checkpoints, peer reads, bucket upload, overwrite/version pinning and external transfers | `test_store`, `test_node_daemon`, `test_api`, SDK integration |
| Custom losses, dense/CSR target logprobs, alternate prompt tokens, session/search/copy/trace APIs | `test_api`, `test_wire`, SDK integration |
| Lost acknowledgements, duplicate saves, same-worker reassignment, SQLite reopen and transaction rollback | `test_report_replay`, `test_node_daemon`, `test_ledger` |
| Process ownership, lease expiry, GPU parking and CRIU integration | Existing process/lease/GPU tests; environment-dependent validation remains necessary |

The SDK checks exposed pre-existing drift against installed Tinker 0.41.0. The example now uses public `ServiceClient` restore methods, upload tests handle `UploadURL.url` and headers, and `/load_weights` accepts both the previous `model_id` request and the SDK's `session_id`/`model_seq_id` request. New restores retain checkpoint rank and LoRA configuration, use destination scheduling metadata, and deduplicate before looking up a possibly expired checkpoint. Legacy FFT info responses are retained for compatibility.

## Compatibility and validation limits

The private node wire format changed. Gateway and node must run matching revisions. The public API keeps the previous restore request and adds the current SDK request shape.

Schema v4 adds `saved_reports` to v3 without rewriting runs or pending commands. Once upgraded, older code correctly rejects the newer schema; use a database backup if rolling back code. This change adds no new package dependency and retains SQLite as the durable control store.

CPU tests execute real tiny-model training and checkpoint restoration. The SDK validation here uses separate gateway, node, and SDK processes over real HTTP/WebSocket, with the existing inline CPU trainer fixture replacing only the environment-blocked Unix-socket transport. Sampling uses the existing fake engine. Those checks do not validate real CUDA execution, production trainer IPC, distributed GPU training, or CRIU restore. The TLA+ models describe selected abstract invariants, not a proof that every Python interleaving is correct.

## Completed checks

- Full suite: 264 tests run, 252 passed, 12 skipped. Eight skips require Unix sockets, one requires normal process IDs in `/proc`, one requires a GPU, and two opt-in SDK checks were run separately with the transport fixture described above.
- Both real SDK 0.41.0 checks passed with that fixture.
- All 10 targeted control-plane/accounting mutations were detected.
- Fleet chaos with `SEED=3 CHAOS=1 STEPS=8` passed, with zero hung calls; injected crashes and cancellation produced expected failures/abandonment.
- Ruff lint and formatting, `git diff --check`, and `MAX_LINE_COUNT=6000 python sz.py` passed.
- Weighted waterfill matched the previous implementation on 10,000 deterministic randomized inputs within `1e-8` while respecting demand and capacity bounds.

The new tests were also used against earlier implementations: they reproduced overlapping GPU resumes, false GPU release after failed close, maintenance restarting during cancellation, mutation before save acknowledgement, same-worker stale-save replay, and non-atomic fencing cleanup. These are behavioral regressions, not assertions of implementation structure.
