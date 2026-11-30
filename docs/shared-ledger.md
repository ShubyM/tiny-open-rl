# Shared request ledger experiment

The training and sampling paths now use one RunState and RequestState model.
The main SQLite WAL database keeps its v4 tables and data; an attached :memory:
database reuses the run, command, reply and deduplication tables, adding
sample-specific attempts, version pins, client IDs, admission order and LRU metadata.
SQL triggers maintain logical queued/reply payload byte totals. SamplePool is
only an asynchronous cursor notifier, not another owner of run/request state.

Sample completion performs billing, stability registration, queue removal, reply
insertion and run-counter update in a single SQLite transaction. The notifier
publishes only after commit. A controller process crash still loses the entire
ephemeral lane. This does not require multi-file crash atomicity: only main
survives a crash. Sampling-only writes are in memory, but the shared connection
may still acquire main-database locks. Real throughput and memory usage must be
compared, particularly for large logprob responses and deep queues.

The existing node wire format, worker runtime, and scheduling policies are
unchanged by design. This is a replacement of the request/run substrate, not
the complete 4,500-line rewrite. The saved-report receipts and planner/lifecycle
mechanics from #142 remain. Do not merge without the full existing tests, mutation
tests, SDK integrations, GPU verification and a workload-level benchmark.

Use `python -m test.bench_ledger --waves 40 --size 4096` on this branch and on
the #142 baseline (copy the benchmark script there). It exercises submission,
scheduler admission, node completion, accounting, reply reads, and cursor
retrieval without a model or network. Also benchmark representative larger
payloads. The primitive-only local SQLite check is not a substitute for this.
