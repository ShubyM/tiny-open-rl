"""Control plane: Controller (SQLite single source of truth), in-RAM SamplePool, and model GPU estimator."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import itertools
import json
import os
import re
import time
import uuid
import weakref
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field, replace

import msgspec

from tinyrl import pager, policy
from tinyrl import types as T
from tinyrl.db import DB
from tinyrl.types import Checkpoint, Cmd, Ev, NodePlan, Op, Reply, Role, Run, RunStatus, TrainingRun, getenv

GC_S, LIVE_SECONDS, READ_REPLY_TTL = 10, 30, 60
LEASE_MS, SWEEP_S = T.LEASE_MS, T.SWEEP_S
SESSION_GRACE, TICK_MS = getenv("SESSION_GRACE", 60), getenv("TICK_MS", 100)
REPLY_TTL, SESSION_TTL = getenv("REPLY_TTL", 3600), getenv("SESSION_TTL", 7 * 24 * 3600)
STABILITY_TTL, STABILITY_BYTES = getenv("STABILITY_TTL", 24 * 3600), getenv("STABILITY_BYTES", 512 * 2**20)
SAMPLE_QUEUE_BYTES = getenv("SAMPLE_QUEUE_BYTES", 256 * 2**20)
SAMPLE_REPLY_BYTES = getenv("SAMPLE_REPLY_BYTES", 256 * 2**20)
OVERHEAD = int(0.75 * 1024**3)


def _fly_status(items, now: float) -> dict:
  fly = []
  for rid, ow, since in items:
    if ow:
      fly.append({"request_id": rid, "trainer": ow[0], "deliveries": 1, "seconds": max(0.0, now - (since or now))})
  return {"live": True, "queued": len(items) - len(fly), "in_flight": fly}


def estimate(repo: str, mode: str, budget: int = 80 * 1024**3, revision: str = "main", max_model_len: int = 4096):
  from huggingface_hub import get_safetensors_metadata, hf_hub_download

  meta = get_safetensors_metadata(repo, revision=revision).parameter_count
  if mode == "full":
    tot = sum(meta.values()) * 16 + OVERHEAD
  elif mode == "vllm":
    base = sum(c * (1 if k == "BOOL" else int(re.search(r"\d+", k).group()) // 8) for k, c in meta.items())
    with open(hf_hub_download(repo, "config.json", revision=revision)) as f:
      raw = json.load(f)
    cfg = raw.get("text_config") or raw
    dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    heads = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    tot = base + cfg["num_hidden_layers"] * 2 * max_model_len * heads * dim * 2 + OVERHEAD
  else:
    raise ValueError(f"unknown mode {mode}")
  return tot, next((n for n in (1, 2, 4, 8) if (tot - OVERHEAD) / n + OVERHEAD <= budget), None)


@functools.lru_cache
def estimate_gpus(repo: str, mode: str) -> int:
  with contextlib.suppress(Exception):
    if "/" in repo and "://" not in repo and not os.path.exists(repo):
      return estimate(repo, mode)[1] or 1
  return 1


@dataclass
class SampleItem:
  cmd: Cmd
  version: str | None = None
  owner: T.Owner | None = None
  gpus: tuple[int, ...] = ()
  since: float = 0.0
  attempt: int = 0
  cloned_sampler_id: int = 0
  claim_seq: int = 0


@dataclass
class SampleEndpoint:
  run: Run
  created: float
  clients: int = 0
  fair_ms: float | None = None
  deleted_at: float = 0.0
  counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(T.COUNTERS, 0))
  queue: dict[str, SampleItem] = field(default_factory=dict)
  live = property(lambda s: s.deleted_at == 0.0)


class SamplePool:
  def __init__(self) -> None:
    self.endpoints: dict[str, SampleEndpoint] = {}
    self.replies: OrderedDict[str, tuple[Reply, float, bool]] = OrderedDict()
    self.seen, self.completions, self.completion_events = {}, {}, {}
    self.q_bytes = self.r_bytes = self.seq = self.claim_seq = self.cursor = 0

  def seen_request(self, run_id: str, seq_id: int, now: float) -> str | None:
    hit = self.seen.get((run_id, seq_id))
    return hit[0] if hit and hit[1] > now else None

  def submit(self, run_id, body, *, seq_id, cost, version, account_of, now, session_ttl) -> str | None:
    if seq_id is not None and (existing := self.seen_request(run_id, seq_id, now)):
      return existing
    if (ep := self.endpoints.get(run_id)) is None or not ep.live:
      return None
    if self.q_bytes + len(body) > SAMPLE_QUEUE_BYTES:
      raise T.QueueFullError("sampling queue memory limit reached")
    if not ep.queue and ep.fair_ms is None:
      acct, sp = account_of(run_id), ep.run.spec
      eps = self.endpoints.items()
      ep.fair_ms = min(
        (o.fair_ms for k, o in eps if o.live and o.fair_ms is not None and o.run.spec == sp and account_of(k) == acct),
        default=0.0,
      )
    self.seq += 1
    cmd = Cmd(run_id, f"{time.time_ns() // 1_000_000}-{self.seq}", Op.SAMPLE, body, cost)
    self.q_bytes += len(body)
    clone = (seq_id // 1_000_000_000) if (seq_id is not None and seq_id >= 0) else 0
    ep.queue[cmd.request_id] = SampleItem(cmd, version=version, cloned_sampler_id=clone)
    if seq_id is not None:
      self.seen[run_id, seq_id] = (cmd.request_id, now + session_ttl)
    return cmd.request_id

  def heads(self, spec: T.WorkerSpec, staged: set[str], allow_base: bool = True) -> dict[str, SampleItem]:
    out = {}

    def ok(it):
      return it.owner is None and ((allow_base and it.version is None) or it.version in staged)

    for rid, ep in self.endpoints.items():
      if ep.live and ep.run.spec == spec and (hit := next(filter(ok, ep.queue.values()), None)) is not None:
        out[rid] = hit
    return out

  def claim(self, cmd: Cmd, owner, gpus: tuple[int, ...], now: float) -> None:
    self.claim_seq += 1
    it = self.endpoints[cmd.run].queue[cmd.request_id]
    it.owner, it.gpus, it.since, it.claim_seq = owner, gpus, now, self.claim_seq

  def active_for_node(self, node_id: str, boot_id: str):
    key = (node_id, boot_id)
    eps = [ep for ep in self.endpoints.values() if ep.live]
    items = [(ep, it) for ep in eps for it in ep.queue.values() if it.owner and it.owner[1:] == key]
    return sorted(items, key=lambda pair: pair[1].claim_seq)

  def calls_for_node(self, node_id: str, boot_id: str, active_ids: set[str]):
    active = self.active_for_node(node_id, boot_id)

    def mk(ep, it):
      return T.SampleCall(it.cmd.request_id, it.owner[0], ep.run.spec, it.gpus, it.cmd, it.version, it.attempt)

    calls = tuple(mk(ep, it) for ep, it in active if it.cmd.request_id not in active_ids)
    return calls, tuple(it.cmd.request_id for _, it in active)

  def worker_items(self, owner):
    eps = [ep for ep in self.endpoints.values() if ep.live]
    return [(ep, it) for ep in eps for it in ep.queue.values() if it.owner == owner]

  def complete(self, req_id: str, owner, reply: Reply, attempt: int, expires: float):
    ep = self.endpoints.get(req_id.partition("/")[0])
    item = ep.queue.get(req_id) if ep else None
    if ep is None or item is None or item.owner != owner or item.attempt != attempt:
      return None
    ep.queue.pop(req_id)
    self.q_bytes -= len(item.cmd.body)
    clean = replace(reply, stability=None)
    self.replies[req_id] = (clean, expires, False)
    self.r_bytes += len(clean.body)
    while self.r_bytes > SAMPLE_REPLY_BYTES and len(self.replies) > 1:
      read_v = next((k for k, (r, _, rd) in self.replies.items() if rd and r.body), None)
      victim = read_v or next((k for k, (r, _, _) in self.replies.items() if k != req_id and r.body), None)
      if victim is None:
        break
      self.r_bytes -= len(self.replies.pop(victim)[0].body)
    if not ep.queue:
      ep.fair_ms = None
    self.cursor += 1
    ckey = (ep.run.id, item.cloned_sampler_id)
    rec = (self.cursor, req_id, clean.ok, len(clean.body) if clean.ok else None)
    self.completions.setdefault(ckey, []).append(rec)
    if ev := self.completion_events.get(ckey):
      ev.set()
    return ep, item, clean

  def read_reply(self, req_id: str, now: float, read_ttl: float) -> Reply | None:
    if (hit := self.replies.get(req_id)) and hit[1] > now:
      self.replies.move_to_end(req_id)
      self.replies[req_id] = (hit[0], min(hit[1], now + read_ttl), True)
      return hit[0]
    ep = self.endpoints.get(req_id.partition("/")[0])
    if ep is None or req_id not in ep.queue:
      raise T.RequestGoneError(f"sampling request gone: {req_id}")
    return None

  def reclaim(self, pred) -> None:
    for ep in self.endpoints.values():
      for it in ep.queue.values():
        if it.owner and pred(it):
          it.attempt, it.owner, it.gpus, it.since = it.attempt + 1, None, (), 0.0

  def _prune_completions(self, keep) -> None:
    for k in [k for k in self.completions if not keep(k[0])]:
      self.completions.pop(k, None)
    for k in [k for k in self.completion_events if not keep(k[0])]:
      self.completion_events.pop(k).set()

  def delete(self, run_id: str, now: float) -> list[str]:
    if (ep := self.endpoints.get(run_id)) is None:
      return []
    dropped = list(ep.queue)
    self.q_bytes -= sum(len(it.cmd.body) for it in ep.queue.values())
    ep.queue.clear()
    ep.deleted_at = now
    self.seen = {k: v for k, v in self.seen.items() if k[0] != run_id}
    self._prune_completions(lambda r: r != run_id)
    return dropped

  async def retrieve_futures(self, sid, clone_id=0, prev_cursor=0, timeout=30.0, retrieved=()):
    key = (sid, clone_id)
    for rid in retrieved:
      if popped := self.replies.pop(rid, None):
        self.r_bytes -= len(popped[0].body)
    if key in self.completions:
      if kept := [c for c in self.completions[key] if c[0] > prev_cursor]:
        self.completions[key] = kept
      else:
        del self.completions[key]
    deadline = time.monotonic() + max(0.0, timeout)
    while not (ready := [c for c in self.completions.get(key, ()) if c[0] > prev_cursor]):
      if (rem := deadline - time.monotonic()) <= 0:
        break
      ev = self.completion_events.setdefault(key, asyncio.Event())
      ev.clear()
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(ev.wait(), rem)

    def fmt(_, r, ok, sz):
      return (
        {"state": "finished", "request_id": r, "response_payload_uncompressed_size": sz}
        if ok
        else {"state": "failed", "request_id": r}
      )

    return [fmt(*c) for c in ready], (ready[-1][0] if ready else prev_cursor)

  def gc(self, now: float, session_ttl: float, live_sessions: set[str]) -> None:
    for req_id, (_, exp, _) in list(self.replies.items()):
      if exp <= now:
        self.r_bytes -= len(self.replies.pop(req_id)[0].body)
    self.seen = {k: v for k, v in self.seen.items() if v[1] > now}
    cut = now - session_ttl

    def alive(e):
      return e.live or e.deleted_at > cut or e.queue or e.run.session in live_sessions

    self.endpoints = {r: e for r, e in self.endpoints.items() if alive(e)}
    self._prune_completions({r for r, e in self.endpoints.items() if e.live}.__contains__)


@dataclass
class NodeConn:
  id: str
  boot_id: str
  gpus: int
  gpu_mib: int = 0
  draining: bool = False
  until: float = 0.0
  lag: float = 0.0
  workers: dict[str, T.WorkerView] = field(default_factory=dict)
  staged: set[str] = field(default_factory=set)
  active: set[str] = field(default_factory=set)
  evicting: set[str] = field(default_factory=set)
  detaching: set[tuple[str, str]] = field(default_factory=set)
  plan: NodePlan = field(default_factory=NodePlan)
  last_pushed: bytes = b""
  push_ev: asyncio.Event = field(default_factory=asyncio.Event)


class Controller:
  """Thin coordinator: durable truth in `db`, ephemeral sampling in `samples`, live links in `nodes`."""

  def __init__(self, path: str | None = None, *, scheduler=None):
    self.db = DB(getenv("TINYRL_DB", "/tmp/tinyrl.db") if path is None else path)
    self.samples, self.nodes, self.fair_ms = SamplePool(), {}, {}
    self.made = self.event_seq = 0
    self.scheduler = pager.schedule if scheduler is None else scheduler
    self.events: deque[T.Event] = deque(maxlen=100_000)
    self.waiters: weakref.WeakValueDictionary[str, asyncio.Event] = weakref.WeakValueDictionary()
    self.gc_due = self.sweep_due = self.lag_due = 0.0
    self.next_wake, self.tick_s = None, TICK_MS / 1000
    grace = time.monotonic() + LEASE_MS / 1000
    for _, nid, bid in self.db.live_owners() | {tc.owner for tc in self.db.claimed_commands() if tc.owner}:
      self.nodes.setdefault(nid, NodeConn(nid, bid, gpus=0, until=grace))

  def _tx(self, fn, *a, **kw):
    with self.db:
      return fn(*a, **kw)

  async def aclose(self) -> None:
    if self.db is not None:
      self.db.close()
      self.db = None

  def notify(self, req_id: str) -> None:
    if waiter := self.waiters.pop(req_id, None):
      waiter.set()

  def record_event(self, kind: Ev, body: dict) -> T.Event:
    self.event_seq += 1
    now = time.time()
    ev = T.Event(f"{int(now * 1000)}-{self.event_seq}", now, str(Ev(kind)), body)
    self.events.append(ev)
    return ev

  def read_events(self, after: str = "0-0", count: int = 10_000) -> list[T.Event]:
    cur = T.entry_sort_key(after)
    return [ev for ev in self.events if T.entry_sort_key(ev.id) > cur][:count]

  def healthy_nodes(self) -> dict[str, NodeConn]:
    return {nid: n for nid, n in sorted(self.nodes.items()) if n.gpus and not n.draining}

  def account(self, run_id: str, tr_map=None) -> str:
    if (ep := self.samples.endpoints.get(run_id)) is not None and ep.live:
      if ep.run.account:
        return ep.run.account
      pid = ep.run.train_run
      p = (tr_map.get(pid) if tr_map is not None else self.db.get_run(pid)) if pid else None
      return self.account(pid, tr_map) if (p and p.live) else (ep.run.session or run_id)
    tr = tr_map.get(run_id) if tr_map is not None else self.db.get_run(run_id)
    return (tr.run.account or tr.run.session or run_id) if (tr and tr.live) else run_id

  def demand_runs(self, tr_map=None, q_counts=None):
    tr_map = {tr.run.id: tr for tr in self.db.list_runs(live_only=True)} if tr_map is None else tr_map
    q_counts = self.db.queue_counts() if q_counts is None else q_counts
    out = [(self.account(r, tr_map), tr.run.spec, q_counts.get(r, 0)) for r, tr in tr_map.items()]
    for r, ep in self.samples.endpoints.items():
      if ep.live and (not ep.run.spec.train_run or ep.run.spec.train_run in tr_map):
        out.append((self.account(r, tr_map), ep.run.spec, len(ep.queue)))
    return out

  def advance_lag(self, capacity=None) -> None:
    cap = {nid: n.gpus for nid, n in self.nodes.items() if n.gpus and not n.draining} if capacity is None else capacity
    service, lag, seen, weights = self.db.load_accounts()
    demand = policy.account_demand(self.demand_runs(), cap)
    lg, sn = policy.update_lag(lag, seen, service, float(sum(cap.values())), demand, weights)
    if lg != lag or sn != seen:
      self._tx(self.db.save_accounts, service, lg, sn, weights)

  def heartbeat_session(self, sid: str, metadata=None, *, finish: bool = False, **kw) -> None:
    self._tx(self.db.save_session, sid, time.time(), metadata, finish=finish, **kw)

  def get_session(self, sid: str) -> dict | None:
    if (sess := self.db.load_session(sid)) is None:
      return None
    tr_ids = [tr.run.id for tr in self.db.list_runs(session_id=sid)]
    samp_ids = sorted(r for r, ep in self.samples.endpoints.items() if ep.run.session == sid)
    extra = {"live": time.time() - sess["seen"] < LIVE_SECONDS, "runs": sorted([*tr_ids, *samp_ids])}
    return sess | extra | {"training_run_ids": tr_ids, "sampler_ids": samp_ids}

  def search_sessions(self, **kw):
    return self.db.search_sessions(time.time(), **kw)

  def create_custom_loss(self, session_id: str, seq_id: int, spec: dict) -> tuple[str, str]:
    T.validate_custom_loss(spec)
    loss_id, req_id = f"{session_id}-loss-{seq_id}", f"{session_id}-loss-{seq_id}/0-0"
    reply = Reply(True, "application/json", json.dumps({"type": "create_custom_loss", "loss_id": loss_id}).encode())
    with self.db:
      self.db.save_custom_loss(loss_id, session_id, {**spec, "session_id": session_id, "loss_id": loss_id})
      self.db.save_reply(req_id, reply, time.time() + REPLY_TTL)
    return req_id, loss_id

  def end_session(self, sid: str) -> None:
    runs = self.db.list_runs(live_only=True, session_id=sid)
    queued = [bool(self.submit_command(tr.run.id, Op.DELETE_MODEL, b"{}")) for tr in runs]
    for r in sorted(r for r, ep in self.samples.endpoints.items() if ep.live and ep.run.session == sid):
      self.delete_run(r)
    self._tx(self.db.close_or_touch_session, sid, time.time() if any(queued) else None)

  def create_run(self, run: Run) -> None:
    now = time.time()
    if run.role == Role.SAMPLER:
      self.samples.endpoints[run.id] = SampleEndpoint(run, now)
    else:
      self._tx(self.db.insert_run, TrainingRun(run, now))
    info = {k: getattr(run, k) for k in ("role", "base", "rank", "exclusive", "train_run", "gpus")}
    self.record_event(Ev.RUN_CREATED, {"run": run.id, **info})
    self.schedule()

  def get_run(self, run_id: str) -> dict | None:
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      st = str(RunStatus.FRESH if ep.live else RunStatus.DELETED)
      return {**asdict(ep.run), "created": ep.created, "status": st, **ep.counters}
    if (tr := self.db.get_run(run_id)) is None:
      return None
    extra = ({"owner": list(tr.owner)} if tr.owner else {}) | ({"snapshot": tr.snapshot} if tr.snapshot else {})
    return {**asdict(tr.run), "created": tr.created, "status": str(tr.status), **tr.counters, **extra}

  def list_training_runs(self) -> list[TrainingRun]:
    return sorted(self.db.list_runs(), key=lambda tr: (-tr.created, tr.run.id))

  def delete_run(self, run_id: str) -> None:
    now, wake = time.time(), []
    if run_id in self.samples.endpoints:
      wake = self.samples.delete(run_id, now)
    elif (tr := self.db.get_run(run_id)) is not None:
      cmds, err = self.db.run_commands(run_id), Reply.error(RuntimeError(f"run {run_id} was deleted"))
      with self.db:
        for tc in cmds:
          self.db.save_reply(tc.cmd.request_id, err, now + REPLY_TTL)
        st = dict(status=RunStatus.DELETED, owner=None, snapshot=None, deleted_at=now, counters=tr.counters)
        self.db.update_run_state(run_id, **st)
        self.db.remove_command(None, run_id, deleting=True)
      self.fair_ms.pop(run_id, None)
      wake = [tc.cmd.request_id for tc in cmds]
    for cid in wake:
      self.notify(cid)
    self.record_event(Ev.RUN_DELETED, {"run": run_id})
    self.schedule()

  def put_checkpoint(self, ckpt: Checkpoint) -> None:
    self._tx(self.db.save_checkpoint, ckpt)

  def list_checkpoints(self, run: str | None = None) -> list[Checkpoint]:
    return self.db.list_checkpoints(time.time(), run)

  def search_checkpoints(self, **kw):
    return self.db.search_checkpoints(time.time(), **kw)

  def get_checkpoint(self, uri: str) -> Checkpoint | None:
    return self.db.get_checkpoint(uri, time.time())

  def checkpoint_version(self, uri: str) -> str:
    if ckpt := self.get_checkpoint(uri):
      return ckpt.version
    raise ValueError(f"no checkpoint at {uri}")

  def set_checkpoint_ttl(self, uri: str, ttl: int | None) -> bool:
    now = time.time()
    return self._tx(self.db.update_checkpoint, uri, "expires_at", now + ttl if ttl else None, now)

  def delete_checkpoint(self, uri: str) -> bool:
    return self._tx(self.db.delete_checkpoint, uri, time.time())

  def copy_weights(
    self, source_path, *, session_id=None, model_seq_id=None, destination_project_id=None, ttl_seconds=None
  ) -> str:
    if (src := self.get_checkpoint(source_path)) is None:
      raise LookupError(f"no checkpoint at {source_path}")
    src_run_id, src_cid = T.parse_uri(source_path)
    dest = f"{session_id}-{model_seq_id}" if session_id and model_seq_id is not None else str(uuid.uuid4())
    src_tr = self.db.get_run(src_run_id)
    base = src.meta.get("base") or (src_tr.run.base if src_tr else "")
    rank = int(src.meta.get("rank") or (src_tr.run.rank if src_tr else 0))
    dest_uri, now = f"tinker://{dest}/{src_cid.split('/', 1)[0]}/copy-{uuid.uuid4().hex[:8]}", time.time()
    meta = src.meta | ({"project_id": destination_project_id} if destination_project_id else {})
    exp = now + ttl_seconds if ttl_seconds else None
    with self.db:
      if self.db.get_run(dest) is None:
        self.db.insert_run(TrainingRun(Run(dest, base, rank, session_id or ""), now, status=RunStatus.SAVED))
      self.db.save_checkpoint(Checkpoint(dest_uri, src.version, src.size, now, exp, False, meta))
    return dest_uri

  def live_versions(self) -> list[str]:
    now = time.time()
    vers = {c.version for c in self.db.list_checkpoints(now) if c.version}
    vers |= self.db.active_stability_refs(now) | self.db.live_command_versions()
    vers |= {it.version for ep in self.samples.endpoints.values() for it in ep.queue.values() if it.version}
    return sorted({v.partition("@")[0] for v in vers})

  def seen_request(self, run_id: str, seq_id: int | None) -> str | None:
    if seq_id is None:
      return None
    fn = self.samples.seen_request if run_id in self.samples.endpoints else self.db.seen_request
    return fn(run_id, seq_id, time.time())

  def submit_command(self, run_id, op, body, seq_id=None, cost=1, uri=None, stability_refs=None, *, schedule=True):
    now = time.time()
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      ckpt = self.get_checkpoint(ep.run.model_path) if ep.run.model_path else None
      missing = f"no checkpoint at {ep.run.model_path}" if (ep.run.model_path and ckpt is None) else None
      kw = dict(seq_id=seq_id, cost=cost, version=ckpt.version if ckpt else None, account_of=self.account)
      req_id = self.samples.submit(run_id, body, now=now, session_ttl=SESSION_TTL, **kw)
      if req_id and missing:
        self.finish_sample(req_id, None, Reply.error(ValueError(missing)), None, 0)
      if req_id and schedule:
        self.schedule()
      return req_id
    if existing := self.seen_request(run_id, seq_id):
      return existing
    if (tr := self.db.get_run(run_id)) is None or not tr.live:
      return None
    if run_id not in self.fair_ms:
      acct, sp = self.account(run_id), tr.run.spec
      peers = [
        v
        for k, v in self.fair_ms.items()
        if (o := self.db.get_run(k)) and o.live and o.run.spec == sp and self.account(k) == acct
      ]
      self.fair_ms[run_id] = min(peers, default=0.0)
    args = (run_id, Op(op), body, cost, uri, seq_id, now + SESSION_TTL, stability_refs, now)
    req_id = self._tx(self.db.insert_command, *args)
    if schedule:
      self.schedule()
    return req_id

  def read_reply(self, req_id: str) -> Reply | None:
    now, read_ttl, rid = time.time(), min(REPLY_TTL, READ_REPLY_TTL), req_id.partition("/")[0]
    if rid in self.samples.endpoints or (self.db.get_run(rid) is None and req_id.startswith("samp-")):
      return self.samples.read_reply(req_id, now, read_ttl)
    return self._tx(self.db.read_reply, req_id, now, read_ttl)

  async def wait_for_reply(self, req_id: str, timeout: float) -> Reply | None:
    deadline = time.monotonic() + max(0.0, timeout)
    while (reply := self.read_reply(req_id)) is None:
      if (rem := deadline - time.monotonic()) <= 0:
        return None
      with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(self.waiters.setdefault(req_id, asyncio.Event()).wait(), rem)
    return reply

  def queued_and_in_flight(self, run_id: str) -> dict:
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      return (
        _fly_status([(k, it.owner, it.since) for k, it in ep.queue.items()], time.monotonic())
        if ep.live
        else {"live": False}
      )
    if (tr := self.db.get_run(run_id)) is None or not tr.live:
      return {"live": False}
    rows = [(tc.cmd.request_id, tc.owner, tc.claimed_at) for tc in self.db.run_commands(run_id)]
    return _fly_status(rows, time.time())

  def queue_state(self, req_id: str) -> str:
    rid = req_id.partition("/")[0]
    if (ep := self.samples.endpoints.get(rid)) is not None:
      need = ep.run.spec.gpus if (ep.live and req_id in ep.queue) else 0
    else:
      tr = self.db.get_run(rid)
      need = tr.run.spec.gpus if (tr and tr.live and self.db.get_command(req_id) is not None) else 0
    ok = not need or any(n.gpus >= need for n in self.healthy_nodes().values())
    return "active" if ok else "paused_capacity"

  def cancel_request(self, req_id: str) -> bool:
    rid, err = req_id.partition("/")[0], Reply.error(RuntimeError(f"request {req_id} was cancelled"))
    if (ep := self.samples.endpoints.get(rid)) is not None:
      if (it := ep.queue.get(req_id)) is None:
        return False
      self.finish_sample(req_id, it.owner, err, None, it.attempt)
    elif (tc := self.db.get_command(req_id)) is not None:
      self.finish_train(req_id, tc.owner, err)
    else:
      return False
    self.schedule()
    return True

  def apply_charge(self, cmd: Cmd, reply: Reply, charge: T.Charge | None, counters: dict) -> float:
    counters["failed"] += int(not reply.ok)
    counters["steps"] += int(reply.ok and cmd.op == Op.OPTIM_STEP)
    if charge is not None:
      counters["cmds"] += 1
      counters["busy_ms"] += charge.busy_ms
      counters["wait_ms"] += max(0, charge.started_ms - T.entry_sort_key(cmd.entry_id)[0])
      if reply.ok:
        counters["tokens"] += cmd.cost
      if charge.gpu_ms:
        if acct := self.account(cmd.run):
          self.db.add_service(acct, charge.gpu_ms)
        return charge.gpu_ms
    return 0.0

  def finish_train(self, req_id, owner, reply, charge=None, *, mutated=False, checkpoint=None, dead=False, loaded=True):
    rid = req_id.partition("/")[0]
    tr, tc = self.db.get_run(rid), self.db.get_command(req_id)
    if tr is None or tc is None or tc.owner != owner:
      return False
    now, deleting = time.time(), tc.cmd.op == Op.DELETE_MODEL and reply.ok
    all_cmds, counters = (self.db.run_commands(rid) if deleting else [tc]), dict(tr.counters)
    status, next_owner, snapshot, del_at = tr.status, tr.owner, tr.snapshot, tr.deleted_at
    if deleting:
      status, next_owner, snapshot, del_at = RunStatus.DELETED, None, None, now
    else:
      if mutated:
        snapshot, status = None, RunStatus.LIVE
      if dead and owner:
        next_owner, status = None, RunStatus.LOST if status == RunStatus.LIVE else status
      elif dead or status in (RunStatus.FRESH, RunStatus.LOST) or (not loaded and status == RunStatus.SAVED):
        next_owner = None
    with self.db:
      gpu_ms = self.apply_charge(tc.cmd, reply, charge, counters)
      self.db.remove_command(req_id, rid, deleting=deleting)
      self.db.save_reply(req_id, reply, now + REPLY_TTL)
      if deleting:
        err = Reply.error(RuntimeError(f"run {rid} was deleted"))
        for other in all_cmds:
          if other.cmd.request_id != req_id:
            self.db.save_reply(other.cmd.request_id, err, now + REPLY_TTL)
      if checkpoint and reply.ok:
        self.db.save_checkpoint(checkpoint)
      st = dict(status=status, owner=next_owner, snapshot=snapshot, deleted_at=del_at, counters=counters)
      self.db.update_run_state(rid, **st)
      if dead and owner and not deleting:
        self.db.clear_owners(node_id=owner[1], boot_id=owner[2], wid=owner[0], lose=True)
    if deleting or self.db.head_command(rid) is None:
      self.fair_ms.pop(rid, None)
    elif rid in self.fair_ms:
      self.fair_ms[rid] += gpu_ms
    for item in all_cmds:
      self.notify(item.cmd.request_id)
    if deleting:
      self.record_event(Ev.RUN_DELETED, {"run": rid})
    return True

  def finish_sample(self, req_id, owner, reply, charge, attempt: int) -> bool:
    now = time.time()
    if (hit := self.samples.complete(req_id, owner, reply, attempt, now + REPLY_TTL)) is None:
      return False
    ep, item, clean = hit
    if (reply.ok and reply.stability) or (charge and charge.gpu_ms):
      with self.db:
        gpu_ms = self.apply_charge(item.cmd, clean, charge, ep.counters)
        if reply.ok and reply.stability:
          self.db.record_stability(reply.stability, now + STABILITY_TTL, STABILITY_BYTES)
    else:
      gpu_ms = self.apply_charge(item.cmd, clean, charge, ep.counters)
    if gpu_ms and ep.fair_ms is not None:
      ep.fair_ms += gpu_ms
    self.notify(req_id)
    return True

  def alloc_worker_id(self, node_id: str) -> str:
    used = {wid for n in self.nodes.values() for wid in (n.workers.keys() | n.plan.workers.keys())}
    self.made = next(i for i in itertools.count(self.made + 1) if f"w{i}" not in used)
    self.record_event(Ev.PLACED, {"proc": (wid := f"w{self.made}"), "node": node_id})
    return wid

  def claim_train(self, node: NodeConn, wid: str, block: tuple[int, ...], tr: TrainingRun, tc: T.TrainCmd) -> bool:
    op, w = tc.cmd.op, node.workers.get(wid)
    save_ops = (Op.SAVE_WEIGHTS, Op.SAVE_WEIGHTS_FOR_SAMPLER, Op.SAVE_WEIGHTS_EXTERNAL)
    ver = (
      self.checkpoint_version(tc.uri or "") if op == Op.LOAD_WEIGHTS else (uuid.uuid4().hex if op in save_ops else None)
    )
    need_snap = tr.status == RunStatus.SAVED and not (w and tr.run.id in w.loaded) and op != Op.LOAD_WEIGHTS
    args = (
      tc.cmd.request_id,
      tr.run.id,
      (wid, node.id, node.boot_id),
      time.time(),
      block,
      tr.snapshot if need_snap else None,
      ver,
    )
    return self._tx(self.db.claim_command, *args)

  def claim_samples(self, node: NodeConn, wid: str, block: tuple[int, ...], batch: list[Cmd], now: float) -> None:
    for cmd in batch:
      self.samples.claim(cmd, (wid, node.id, node.boot_id), block, now)

  def detach_run(self, node: NodeConn, wid: str, run_id: str, tr: TrainingRun) -> None:
    if tr.status == RunStatus.LIVE and (w := node.workers.get(wid)) is not None and run_id in w.loaded:
      node.detaching.add((wid, run_id))
    else:
      self._tx(self.db.clear_owners, run_id=run_id, lose=False)

  def evict_worker(self, node: NodeConn, wid: str) -> None:
    loaded = set(w.loaded) if (w := node.workers.get(wid)) else set()
    with self.db:
      for tr in self.db.list_runs(node_id=node.id, boot_id=node.boot_id, wid=wid):
        if tr.status != RunStatus.LIVE or tr.run.id not in loaded:
          self.db.clear_owners(run_id=tr.run.id, lose=tr.status == RunStatus.LIVE)
    if w is not None:
      node.evicting.add(wid)

  def _train_calls(self, node: NodeConn) -> tuple[T.TrainCall, ...]:
    calls = []
    for tc in self.db.claimed_commands(node.id, node.boot_id):
      rid = tc.cmd.request_id
      if rid in node.active or (full := self.db.hydrate_command(rid)) is None:
        continue
      if (tr := self.db.get_run(tc.cmd.run)) is None:
        continue
      custom = self.db.get_custom_loss(full.uri) if (full.cmd.op == Op.FORWARD_BACKWARD and full.uri) else None
      cmd = replace(full.cmd, custom_loss=custom) if custom is not None else full.cmd
      calls.append(T.TrainCall(rid, tc.owner[0], tr.run.spec, tc.gpus, cmd, tr.run, tc.snapshot, tc.version))
    return tuple(calls)

  def _build_plan(self, node: NodeConn, *, ack: tuple[str, ...] = (), sweep: tuple[str, ...] | None = None) -> NodePlan:
    s_calls, want_s = self.samples.calls_for_node(node.id, node.boot_id, node.active)
    return NodePlan(node.plan.workers, self._train_calls(node), s_calls, want_s, node.plan.stage, sweep, ack)

  def poll_push(self, node_id: str, boot_id: str) -> bytes | None:
    node = self.nodes.get(node_id)
    if node is None or node.boot_id != boot_id or not node.gpus:
      return None
    node.push_ev.clear()
    if (encoded := msgspec.msgpack.encode(self._build_plan(node))) == node.last_pushed:
      return None
    node.last_pushed = encoded
    return encoded

  def schedule(self) -> float | None:
    now, deadlines = time.monotonic(), []
    for tr in self.db.list_runs(live_only=True):
      rid = tr.run.id
      while (head := self.db.head_command(rid)) is not None and head.owner is None:
        op, req_id = head.cmd.op, head.cmd.request_id
        if op == Op.LOAD_WEIGHTS and self.get_checkpoint(head.uri or "") is None:
          self.finish_train(req_id, None, Reply.error(ValueError(f"no checkpoint at {head.uri}")))
        elif tr.owner is None and tr.status == RunStatus.LOST and op not in (Op.CREATE_MODEL, Op.LOAD_WEIGHTS):
          ok_del = Reply(True, "application/json", json.dumps({"type": "delete_model", "model_id": rid}).encode())
          err = Reply.error(KeyError(f"model {rid} lost its unsaved steps when its trainer stopped; call load_state"))
          self.finish_train(req_id, None, ok_del if op == Op.DELETE_MODEL else err)
        else:
          break
        if (tr := self.db.get_run(rid)) is None or not tr.live:
          break
    for node in self.nodes.values():
      if node.draining:
        for wid in list(node.workers):
          if not (
            self.db.claimed_commands(node.id, node.boot_id, wid)
            or self.samples.worker_items((wid, node.id, node.boot_id))
          ):
            self.evict_worker(node, wid)
        node.plan = NodePlan()
    if up := self.healthy_nodes():
      goals, stage_map, sched_dl = self.scheduler(self, now)
      deadlines.extend(sched_dl)
      for nid, node in up.items():
        node.plan = NodePlan(workers=goals.get(nid, {}), stage=stage_map.get(nid, ()))
    for node in self.nodes.values():
      if node.gpus and msgspec.msgpack.encode(self._build_plan(node)) != node.last_pushed:
        node.push_ev.set()
    self.next_wake = min((d for d in deadlines if d > now), default=None)
    return self.next_wake

  def live_nodes(self) -> dict[str, int]:
    self.expire_nodes()
    return {nid: n.gpus for nid, n in self.nodes.items() if n.gpus}

  def _fail_claims(self, nid: str, bid: str, wid: str | None = None) -> None:
    for tc in self.db.claimed_commands(nid, bid, wid):
      err = Reply.error(RuntimeError(f"its trainer died, or lost ownership, during {tc.cmd.op}"))
      self.finish_train(tc.cmd.request_id, tc.owner, err, dead=True)

  def expire_node(self, nid: str, bid: str) -> None:
    if (n := self.nodes.get(nid)) is not None and n.boot_id == bid:
      del self.nodes[nid]
    self.record_event(Ev.NODE_LOST, {"node": nid})
    self._fail_claims(nid, bid)
    with self.db:
      self.db.add_fenced(bid)
      self.db.clear_owners(node_id=nid, boot_id=bid, lose=True)
    self.samples.reclaim(lambda it: it.owner[1:] == (nid, bid))

  def expire_nodes(self) -> bool:
    now = time.monotonic()
    stale = [(nid, n.boot_id) for nid, n in list(self.nodes.items()) if n.until <= now]
    for nid, bid in stale:
      self.expire_node(nid, bid)
    return bool(stale)

  def _drop_worker(self, node: NodeConn, wid: str, *, emit_event: bool = True) -> None:
    node.workers.pop(wid, None)
    node.evicting.discard(wid)
    node.detaching = {k for k in node.detaching if k[0] != wid}
    self._fail_claims(node.id, node.boot_id, wid)
    self.samples.reclaim(lambda it: it.owner == (wid, node.id, node.boot_id))
    self._tx(self.db.clear_owners, node_id=node.id, boot_id=node.boot_id, wid=wid, lose=True)
    if emit_event:
      self.record_event(Ev.UNPLACED, {"proc": wid, "node": node.id})

  def sync(self, snap: T.NodeSnapshot) -> NodePlan:
    self.expire_nodes()
    now = time.monotonic()
    if self.db.is_fenced(snap.boot_id):
      return NodePlan(reset=True)
    node = self.nodes.get(snap.node)
    if node is not None and node.boot_id != snap.boot_id:
      self.expire_node(node.id, node.boot_id)
      node = None
    was_up = bool(node and node.gpus)
    if node is None:
      node = self.nodes[snap.node] = NodeConn(snap.node, snap.boot_id, snap.gpus, snap.gpu_mib)
    if not was_up and snap.gpus:
      self.record_event(Ev.NODE_UP, {"node": snap.node, "gpus": snap.gpus, "memory": snap.gpu_mib * 2**20})

    prev_w, rep_w, rep_staged = set(node.workers), {w.id: w for w in snap.workers}, set(snap.staged)
    lost_stage = bool(node.staged - rep_staged)
    node.gpus, node.gpu_mib, node.until = snap.gpus or node.gpus, snap.gpu_mib or node.gpu_mib, now + LEASE_MS / 1000
    node.lag, node.draining, node.workers = snap.lag, snap.draining, rep_w
    node.staged, node.active = rep_staged, set(snap.active)

    ack = [f"save:{s.worker}:{s.run_id}" for s in snap.saved]
    if snap.saved:
      with self.db:
        for s in snap.saved:
          self.db.commit_snapshot(s.run_id, (s.worker, node.id, node.boot_id), s.version)
          node.detaching.discard((s.worker, s.run_id))

    on_done_cb, on_park_cb = getattr(self.scheduler, "on_done", None), getattr(self.scheduler, "on_park", None)

    def after_done(d, is_train: bool, drop: bool) -> None:
      if drop:
        self._drop_worker(node, d.worker, emit_event=(d.worker in prev_w or d.pid is not None))
        prev_w.discard(d.worker)
      elif on_done_cb:
        gms = d.charge.gpu_ms if d.charge else 0.0
        on_done_cb(node.id, d.worker, is_train=is_train, gpu_ms=gms, duration_s=d.duration_s, now=now)
      ack.append(d.req_id)

    for d in snap.train_done:
      eff, failed = d.effect or T.Effect(), d.dead or not d.ok
      rep, ow = d.reply or Reply.error(RuntimeError("train failed")), (d.worker, node.id, node.boot_id)
      kw = dict(mutated=eff.mutated, checkpoint=eff.checkpoint, dead=failed, loaded=eff.loaded)
      self.finish_train(d.req_id, ow, rep, d.charge, **kw)
      after_done(d, True, failed)

    for d in snap.sample_done:
      ow = (d.worker, node.id, node.boot_id)
      if (d.dead or not d.ok) and d.reply is None:
        self.samples.reclaim(lambda it, rid=d.req_id, o=ow: it.cmd.request_id == rid and it.owner == o)
      else:
        rep = d.reply or Reply.error(RuntimeError("sample failed"))
        self.finish_sample(d.req_id, ow, rep, d.charge, d.attempt)
      after_done(d, False, d.dead)

    for wid, dur in snap.parked:
      if on_park_cb:
        on_park_cb(node.id, wid, dur)
      ack.append(f"park:{wid}")
    for wid in sorted(prev_w - rep_w.keys()):
      self._drop_worker(node, wid, emit_event=True)
    node.detaching = {(w, r) for w, r in node.detaching if w in rep_w and r in rep_w[w].loaded}
    node.evicting &= rep_w.keys()
    if not was_up or snap.draining or lost_stage:

      def stale_s(it):
        on_node = it.owner[1:] == (node.id, node.boot_id) and it.cmd.request_id not in node.active
        return on_node and (node.draining or (it.version is not None and it.version not in node.staged))

      self.samples.reclaim(stale_s)

    self.schedule()
    sweep = None
    if snap.want_sweep and not node.draining and now >= self.sweep_due:
      self.sweep_due, sweep = now + SWEEP_S, tuple(self.live_versions())
    plan = self._build_plan(node, ack=tuple(ack), sweep=sweep)
    node.last_pushed = msgspec.msgpack.encode(replace(plan, ack=(), sweep=None))
    node.push_ev.clear()
    return plan

  def maintain(self) -> None:
    changed, now, mono = self.expire_nodes(), time.time(), time.monotonic()
    for sid in self.db.expired_active_sessions(now - SESSION_GRACE):
      self.end_session(sid)
    self.advance_lag()
    if mono >= self.gc_due:
      self._tx(self.db.gc, now, SESSION_TTL)
      self.samples.gc(now, SESSION_TTL, self.db.session_ids())
      self.db.vacuum(256)
      self.gc_due = mono + GC_S
    if changed or (self.next_wake is not None and mono >= self.next_wake):
      self.schedule()

  def workers_of(self, run_id: str) -> list[str]:
    if (ep := self.samples.endpoints.get(run_id)) is not None:
      if not ep.live:
        return []
      return sorted(
        w for n in self.nodes.values() if n.gpus for w, g in n.plan.workers.items() if g.spec == ep.run.spec
      )
    tr = self.db.get_run(run_id)
    return [tr.owner[0]] if (tr and tr.live and tr.owner) else []

  def snapshot_scheduling(self) -> dict:
    self.expire_nodes()
    up = {nid: n for nid, n in sorted(self.nodes.items()) if n.gpus}
    procs = {}
    for nid, n in up.items():
      for wid, g in sorted(n.plan.workers.items()):
        w = n.workers.get(wid)
        extra = ({"pid": w.pid} if w and w.pid else {}) | ({"gpus": list(w.gpus)} if w and w.gpus else {})
        procs[wid] = {"spec": asdict(g.spec), "node": nid} | extra
    tr_list, q_counts = self.db.list_runs(live_only=True), self.db.queue_counts()
    home = {tr.run.id: tr.owner[0] for tr in tr_list if tr.owner and tr.owner[0] in procs}
    jobs = {tr.run.id: {"spec": asdict(tr.run.spec), "backlog": q_counts.get(tr.run.id, 0)} for tr in tr_list}
    for r, ep in sorted(self.samples.endpoints.items()):
      if ep.live:
        jobs[r] = {"spec": asdict(ep.run.spec), "backlog": len(ep.queue)}
    svc, lag, seen, wt = self.db.load_accounts()
    state = {"procs": procs, "home": home, "jobs": jobs, "lag": lag, "seen": seen, "service": svc, "weights": wt}
    return {"nodes": {nid: n.gpus for nid, n in up.items()}, "state": state}
