# Paged Control-Plane Model (TLA+)

These TLA+ specifications model process crashes, stale node reports, multi-GPU gangs, sampler replicas and concurrent service accounting. TLC checks the properties below for the finite configurations in this directory.

## Separation of Mechanism and Policy

| Module | Truth / Hint | Code mapping |
| --- | --- | --- |
| `PagedFleet.tla` | Ground truth: `on` (node GPU table), `run` (`owner`, `status`, `snap`), `nodes[node].until` + `fenced`. Pure hints: `procs`, `home`. | `control/db.py`, `control/controller.py`, `control/scheduler.py`, `node.py` |
| `ConvPaged.tla` | Finite termination rank proving deadlock-free convergence to any well-formed `(procs, home)` once crashes/plan edits stop. | `Allocator.plan`, `NodeDaemon.apply`, `Worker.place` |
| `Lag.tla` | The model tracks account credit from newly billed GPU milliseconds and amortizes the cost of switching workers. | `control/fairness.py` computes physical entitlements in `entitlements` and calculates credit after service with `Budget.after` and prices a turn with `Budget.owed`. In `control/scheduler.py`, `Allocator.turns` orders requests by credit and `Allocator.lease` protects an active GPU turn. |

## Verified Properties and Rule Necessity

Every safety and accounting rule has a boolean flag in the model; flipping any single flag to `FALSE` fails TLC on its target property:

| Flag | Rule | Property violated when `FALSE` |
| --- | --- | --- |
| `ClearAfterExit` | Release `node.on[life]` only after `park()` or child exit | `GpuExclusive` |
| `OwnerFencesWrite` | `finish_train` and `commit_snapshot` require exact `owner == (worker, node, boot_id)` | `MemoryMatchesPos` |
| `ExactSnapOnly` | `commit_snapshot` records `snapshot` iff clean snapshot saved; mutation clears superseded `snapshot` | `MemoryMatchesPos` |
| `ReapChecksLease` | `expire_node` clears `owner` only after lease expiry and records durable `fenced` boot IDs | `LiveOwnerKept` |
| `SerializeRunOps` | Ownership checks and state mutations run atomically in `Controller` inside one SQLite `IMMEDIATE` transaction | `MemoryMatchesPos` |
| `SampleSetNX` | Stateless sampler replicas complete and bill a sample once (`Controller.complete_command` checks the owner and delivery attempt) | `SampleChargedOnce` |
| `UseDelta` | Planner advances `lag` from `service[a] - seen[a]` (never overwriting `service`) | `ExactAccounting` |
| `KeepNegLag` | Sleeping preserves negative debt (decaying only as active peers receive work) and zeros positive idle credit | `NoFlickerGain` |
| `AmortizeCost` | Preemption requires `ran >= holder.cost` and `lag[waiter] - lag[holder] >= switch_cost` | `GoodputBounded` |

## Running TLC

```bash
chmod +x docs/model/check.sh
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./docs/model/check.sh          # fast smoke + all 9 negative checks (~20s)
TLA2TOOLS_JAR=/path/to/tla2tools.jar ./docs/model/check.sh --full   # all 7 exhaustive models (122.7M states) + 9 negative checks
```
