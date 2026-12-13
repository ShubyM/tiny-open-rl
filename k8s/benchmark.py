"""Compare TinyRL sharing policies on CPU or live gateways. See docs/shared-pool.md."""

import argparse
import asyncio
import json
import math
import random
import sys
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import permutations
from time import monotonic

import aiohttp


@dataclass(frozen=True)
class Workload:
  model: str = "tiny"
  users: int = 20
  slots: int = 4
  steps: int = 4
  tokens: int = 8
  pause: float = 1.0
  seed: int = 0


@dataclass
class Result:
  account: str
  role: str
  admitted_s: float
  first_s: float = 0
  finished_s: float = 0
  generated_tokens: int = 0
  service_ms: float = 0
  requests_s: dict[str, list[float]] = field(default_factory=dict)

  async def call(self, method, *args, **kwargs):
    start = monotonic()
    # The SDK opens a session synchronously on first use. Let other clients submit in parallel.
    future = await asyncio.to_thread(method, *args, **kwargs)
    value = await future
    self.requests_s.setdefault(method.__name__, []).append(monotonic() - start)
    return value


async def generate(job, sampler, prompt, count, seed):
  from tinker import types

  params = types.SamplingParams(max_tokens=count, temperature=1.0, seed=seed, stop=[])
  response = await job.call(sampler.sample, types.ModelInput.from_ints(prompt), 1, params)
  [seq] = response.sequences
  if len(seq.tokens) != count or len(seq.logprobs) != count or not all(map(math.isfinite, seq.logprobs)):
    raise ValueError(f"expected {count} tokens with finite log probabilities")
  job.generated_tokens += count
  return seq


async def rollout(job, trainer, spec, seed):
  from tinker import types

  sampler = await job.call(trainer.save_weights_and_get_sampling_client)
  seq = await generate(job, sampler, [1], spec.tokens, seed)
  await asyncio.sleep(spec.pause)  # The environment scores the rollout off the worker.
  reward = 1.0 if seq.tokens[-1] % 2 else -1.0
  return types.Datum(
    model_input=types.ModelInput.from_ints([1, *seq.tokens[:-1]]),
    loss_fn_inputs={
      "target_tokens": list(seq.tokens),
      "logprobs": list(seq.logprobs),
      "advantages": [reward] * spec.tokens,
      "weights": [1.0] * spec.tokens,
    },
  )


def checked_loss(output):
  value = output.metrics["loss:sum"]
  if not math.isfinite(value):
    raise ValueError("non-finite loss")
  return value


async def check_restore(job, client, trainer, datum):
  before = checked_loss(await job.call(trainer.forward, [datum], "cross_entropy"))
  saved = await job.call(trainer.save_state, "benchmark", ttl_seconds=3600)
  restored = await job.call(client.create_training_client_from_state_with_optimizer, saved.path)
  after = checked_loss(await job.call(restored.forward, [datum], "cross_entropy"))
  if not math.isclose(before, after, rel_tol=1e-3):
    raise ValueError(f"checkpoint restore changed the forward loss from {before} to {after}")


async def experiment(client, job, spec, seed, start):
  from tinker import types

  call = job.call
  tokens = list(range(1, 33))
  datum = types.Datum(
    model_input=types.ModelInput.from_ints(tokens[:-1]),
    loss_fn_inputs={"target_tokens": tokens[1:], "weights": [1.0] * (len(tokens) - 1)},
  )
  if job.role == "inference":
    sampler = await call(client.create_sampling_client, base_model=spec.model)
  else:
    trainer = await call(client.create_lora_training_client, spec.model, rank=8, seed=seed, train_unembed=False)

  for step in range(spec.steps):
    if job.role == "inference":
      await generate(job, sampler, tokens, spec.tokens, seed + step)
    elif job.role == "eval":
      checked_loss(await call(trainer.forward, [datum], "cross_entropy"))
    else:
      if job.role == "rl":
        datum = await rollout(job, trainer, spec, seed + step)
      objective = "importance_sampling" if job.role == "rl" else "cross_entropy"
      checked_loss(await call(trainer.forward_backward, [datum], objective))
      await call(trainer.optim_step, types.AdamParams(learning_rate=1e-3))
    if step == 0:
      job.first_s = monotonic() - start
    if job.role in ("inference", "eval") and step + 1 < spec.steps:
      await asyncio.sleep(spec.pause)

  if job.role == "lora":
    await check_restore(job, client, trainer, datum)


async def run_jobs(mode, urls, spec):
  import tinker

  # Submit the entire queue at t=0. Dedicated users retain their slot through every pause.
  mix = ("lora", "rl", "inference", "eval")
  roles = [mix[i % len(mix)] for i in range(spec.users)]
  random.Random(spec.seed).shuffle(roles)
  pending = enumerate(roles)
  group = uuid.uuid4().hex[:10]
  results = []

  async def run(url):
    for index, role in pending:
      account = f"bench-{group}-{index}"
      job = Result(account, role, monotonic() - start)
      endpoint = urls[1] if mode == "split" and role == "inference" else url
      client = tinker.ServiceClient(base_url=endpoint, api_key="tml-bench", user_metadata={"openrl.account": account})
      try:
        await experiment(client, job, spec, spec.seed + index * spec.steps, start)
      except BaseException:
        await client.close("errored")
        raise
      await client.close("success")
      job.finished_s = monotonic() - start
      results.append(job)

  start = monotonic()
  clients = urls if mode == "dedicated" else [urls[0]] * spec.users
  async with asyncio.TaskGroup() as tasks:
    for url in clients:
      tasks.create_task(run(url))
  return results


def p95(values):
  ordered = sorted(values)
  return ordered[math.ceil(len(ordered) * 0.95) - 1] if ordered else None


def summarize(jobs, spec, price=None):
  if len(jobs) != spec.users:
    raise ValueError("incomplete workload")
  elapsed = max(j.finished_s for j in jobs)
  hours = elapsed * spec.slots / 3600
  inference = [j for j in jobs if j.role == "inference"]
  calls, roles = defaultdict(list), defaultdict(list)
  for job in jobs:
    roles[job.role].append(1 / job.finished_s)
    for name, timings in job.requests_s.items():
      calls[name].extend(timings)

  def fairness(rates):
    # Jain's index of completion rates, comparing equal work from a common submission time.
    return sum(rates) ** 2 / (len(rates) * sum(r * r for r in rates))

  return {
    "completed": len(jobs),
    "elapsed_s": elapsed,
    "jobs_per_slot_hour": len(jobs) / hours,
    "slot_hours_per_job": hours / len(jobs),
    "cost_per_job": None if price is None else price * hours / len(jobs),
    "generated_tokens": sum(j.generated_tokens for j in jobs),
    "first_step_p95_s": p95(j.first_s for j in jobs if j.role in ("rl", "lora")),
    "first_result_p95_s": p95(j.first_s for j in jobs),
    "inference_first_p95_s": p95(j.first_s for j in inference),
    "inference_sample_p95_s": p95(t for j in inference for t in j.requests_s["sample"]),
    "request_p95_s": p95(t for times in calls.values() for t in times),
    "restore_p95_s": p95(calls.get("create_training_client_from_state_with_optimizer", [])),
    "fairness_by_role": {name: fairness(rates) for name, rates in sorted(roles.items())},
    "requests": {name: {"count": len(times), "p95_s": p95(times)} for name, times in sorted(calls.items())},
  }


def layout(mode, slots):
  """Worker count behind each gateway, in command-line order."""
  if mode == "dedicated":
    return [1] * slots
  if mode == "split":
    return [slots - 1, 1]
  return [slots]


async def inventory(urls, mode, slots, *, before):
  service = []
  async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
    for url, expected in zip(urls, layout(mode, slots), strict=True):
      # Kubernetes can mark pods ready before they register. Session cleanup is asynchronous too.
      deadline = monotonic() + 30
      while True:
        async with client.get(url + "/api/v1/scheduling", raise_for_status=True) as response:
          info = await response.json()
        if info.get("inference_only") and (mode != "split" or url != urls[1]):
          raise ValueError("the inference-only gateway must be the second URL in --split")
        slots_online = sum(info["nodes"].values())
        if before and slots_online < expected and monotonic() < deadline:
          await asyncio.sleep(0.25)
          continue
        if slots_online != expected:
          raise ValueError(f"unexpected slot count for {mode} gateway, expected {expected}, got {slots_online}")
        state = info["state"]
        if not state["jobs"] and not state.get("procs"):
          service.append(state["service"])
          break
        if before:
          raise ValueError("benchmark needs an idle gateway without other sessions")
        if monotonic() >= deadline:
          raise TimeoutError("gateway did not release all jobs and workers after the benchmark")
        await asyncio.sleep(0.1)
  return service


async def benchmark(mode, urls, spec, price):
  await inventory(urls, mode, spec.slots, before=True)
  jobs = await run_jobs(mode, urls, spec)
  service = await inventory(urls, mode, spec.slots, before=False)
  for job in jobs:
    # Check the controllers' actual accounting, independently of the client's routing choice.
    billed = [i for i, accounts in enumerate(service) if job.account in accounts]
    expected = [1] if job.role == "inference" else [0]
    if len(billed) != 1 or (mode == "split" and billed != expected):
      raise ValueError(f"unexpected gateway accounting for {job.account} ({job.role}): {billed}")
    job.service_ms = service[billed[0]][job.account]
  summary = summarize(jobs, spec, price)
  print(f"{mode}: {len(jobs)} jobs in {summary['elapsed_s']:.2f}s", file=sys.stderr, flush=True)
  return {"summary": summary, "jobs": [asdict(j) for j in jobs]}


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("--shared", metavar="URL", help="One gateway serving the whole pool")
  parser.add_argument("--dedicated", metavar="URL", nargs="+", help="Independent single-slot gateways")
  parser.add_argument(
    "--split",
    metavar="URL",
    nargs="*",
    help="Reserve one inference slot. For live runs give batch and inference URLs in that order",
  )
  parser.add_argument("--model", help="Single-GPU base model for live gateways")
  parser.add_argument("--price", type=float, help="Cost per GPU-hour for a live run")
  parser.add_argument("--users", type=int, default=Workload.users, help="Accounts submitted together")
  parser.add_argument("--slots", type=int, default=Workload.slots, help="Total worker slots in each layout")
  parser.add_argument("--steps", type=int, default=Workload.steps, help="Steps per account")
  parser.add_argument("--tokens", type=int, default=Workload.tokens, help="Tokens per generation")
  parser.add_argument("--pause", type=float, default=Workload.pause, help="Seconds waiting on rewards or between reads")
  parser.add_argument("--seed", type=int, default=Workload.seed, help="Seed for queue order, adapters and generation")
  parser.add_argument("--timeout", type=float, default=900, help="Seconds allowed per mode")
  args = parser.parse_args()
  if min(args.slots, args.steps, args.tokens, args.users) < 1 or args.seed < 0:
    parser.error("slots, steps, tokens and users must be positive and seed nonnegative")
  if args.timeout <= 0 or any(not math.isfinite(x) or x < 0 for x in (args.pause, args.price or 0, args.timeout)):
    parser.error("provide finite, nonnegative timings and price, with a positive timeout")
  if args.split is not None and args.slots < 2:
    parser.error("--split needs at least two slots")

  targets = {"dedicated": args.dedicated, "shared": [args.shared] if args.shared else None, "split": args.split}
  live = any(targets.values())
  if live != bool(args.model) or (args.price is not None and not live):
    parser.error("live gateway URLs require --model and optionally accept --price")
  modes = []
  for mode, endpoints in targets.items():
    if endpoints is None and (live or mode == "split"):
      continue
    urls = [url.rstrip("/") for url in endpoints or []]
    count = len(layout(mode, args.slots))
    if live and (len(urls) != count or len(set(urls)) != count):
      parser.error(f"--{mode} requires {count} distinct gateway URLs")
    modes.append((mode, urls))
  # Rotate through both orders (all six with --split) to balance client startup effects.
  orders = list(permutations(modes))
  return args, orders[args.seed % len(orders)]


async def main():
  args, modes = parse_args()
  spec = Workload(args.model or Workload.model, args.users, args.slots, args.steps, args.tokens, args.pause, args.seed)
  report = {"backend": "live" if args.model else "cpu", "workload": asdict(spec), "price_per_gpu_hour": args.price}
  for mode, urls in modes:
    async with asyncio.timeout(args.timeout):
      if urls:
        report[mode] = await benchmark(mode, urls, spec, args.price)
      else:
        from test.benchmark_cpu import pool

        async with pool(layout(mode, spec.slots), split=mode == "split") as urls:
          report[mode] = await benchmark(mode, urls, spec, None)
  if "dedicated" in report:
    baseline = report["dedicated"]["summary"]["elapsed_s"]
    for mode, key in (("shared", "speedup"), ("split", "split_speedup")):
      if mode in report:
        report[key] = baseline / report[mode]["summary"]["elapsed_s"]
  print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  asyncio.run(main())
