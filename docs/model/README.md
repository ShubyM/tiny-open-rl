# Paged Control-Plane Model (TLA+)

These specifications explore finite models of the `tinyrl` control-plane invariants under split-brain plans, process crashes, stale-fencing races, multi-GPU gangs, stateless sampler replicas, and concurrent service updates. They are abstractions, not a refinement proof of the Python implementation. Exact report acknowledgements, saved-report receipts, and acknowledgement barriers are exercised by the Python replay and node tests; the model does not encode their wire-level interleavings.

## Separation of Mechanism and Policy

| Module | Truth / Hint | Code mapping |
| --- | --- | --- |
| `PagedFleet.tla` | Ground truth: `on` (node GPU table), `run` (`owner`, `status`, `snap`), `nodes[node].until` + `fenced`. Pure hints: `procs`, `home`. | `db.py`, `samples.py`, `controller.py`, `node.py` |
| `ConvPaged.tla` | Finite termination rank proving deadlock-free convergence to any well-formed `(procs, home)` once crashes/plan edits stop. | `pager.py`, `NodeDaemon.serve_socket`, `WorkerHandle` |
| `Lag.tla` | EEVDF `lag` updated from monotone `service - seen` deltas (`gpu_ms`) with minimum-quantum switch amortization `c / eps`. | `policy.py` (`waterfill`, `update_lag`, `plan_gpus`, `rebalance_target`), `node.py` (`WorkerHandle.ensure_gpu`) |

## Verified Properties and Rule Necessity

Every safety and accounting rule has a boolean flag in the model; flipping any single flag to `FALSE` fails TLC on its target property:

| Flag | Rule | Property violated when `FALSE` |
| --- | --- | --- |
| `ClearAfterExit` | Release `node.on[life]` only after `park()` or child exit | `GpuExclusive` |
| `OwnerFencesWrite` | `finish_train` and `commit_snapshot` require exact `owner == (worker, node, boot_id)` | `MemoryMatchesPos` |
| `ExactSnapOnly` | `commit_snapshot` records `snapshot` iff clean snapshot saved; mutation clears superseded `snapshot` | `MemoryMatchesPos` |
| `ReapChecksLease` | `expire_node` clears `owner` only after lease expiry and records durable `fenced` boot IDs | `LiveOwnerKept` |
| `SerializeRunOps` | Ownership checks and state mutations run atomically in `Controller` inside one SQLite `IMMEDIATE` transaction | `MemoryMatchesPos` |
| `SampleSetNX` | Stateless sampler replicas complete and bill a sample once (`SamplePool.pending` checks `item.owner == owner` and `item.attempt == attempt` before durable billing and reply publication) | `SampleChargedOnce` |
| `UseDelta` | Planner advances `lag` from `service[a] - seen[a]` (never overwriting `service`) | `ExactAccounting` |
| `KeepNegLag` | Sleeping preserves negative debt (decaying only as active peers receive work) and zeros positive idle credit | `NoFlickerGain` |
| `AmortizeCost` | Preemption requires `ran >= holder.cost` and `lag[waiter] - lag[holder] >= switch_cost` | `GoodputBounded` |

## Running TLC

```bash
chmod +x docs/model/check.sh
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./docs/model/check.sh          # fast smoke + all 9 negative checks (~20s)
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./docs/model/check.sh --full   # all 7 exhaustive models (122.7M states) + 9 negative checks
```
