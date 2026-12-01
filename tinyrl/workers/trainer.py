"""A synchronous model process. The node sends commands and publishes the returned replies and checkpoint metadata.

Model tensors, optimizer state and checkpoint I/O stay here. Only request bytes, reply bytes and checkpoint references cross the local socket.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from tinyrl import wire
from tinyrl.helpers import span
from tinyrl.storage.store import Store
from tinyrl.types import Checkpoint, Cmd, Completion, Op, Reply, Run
from tinyrl.workers.model import CheckpointWriteError, GradientRecoveryError, Model

RECOVERABLE_ERRORS = (ValueError, KeyError, GradientRecoveryError, CheckpointWriteError)


def ok(body: dict) -> Reply:
  return Reply(True, wire.JSON, json.dumps(body).encode())


def serve_follower(model: Model) -> None:
  while True:
    dist.broadcast_object_list(msg := [None], src=0)
    with contextlib.suppress(*RECOVERABLE_ERRORS):  # rejected the same way on every rank, before any collective
      getattr(model, msg[0][0])(*msg[0][1])


class Trainer:
  def __init__(self, model: Model | None = None, store: Store | None = None):
    self.model = model if model is not None else Model()
    self.store = store if store is not None else Store()
    self.world_size = int(os.environ.get("WORLD_SIZE", 1))

  def call_model(self, method: str, *args):
    try:
      if self.world_size > 1:
        dist.broadcast_object_list([(method, args)], src=0)
      with span(f"model.{method}"):
        return getattr(self.model, method)(*args)
    except Exception as e:
      # The other ranks may be waiting in a collective this rank left; torchrun must restart them all.
      if self.world_size > 1 and not isinstance(e, RECOVERABLE_ERRORS):
        os._exit(1)
      raise

  def checkpoint(self, run, version, sampler=False):
    with self.store.writing(version) as (folder, ref):
      size, meta = self.call_model("write_checkpoint", run, folder, sampler)
    return ref, size, meta

  def save(self, run: str, uri: str, sampler: bool = False, ttl_seconds=None, owned=False, version=None) -> Checkpoint:
    ver, size, meta = self.checkpoint(run, version, sampler)
    now = time.time()
    info = {key: meta[key] for key in ("base", "rank", "lora", "flags") if key in meta}
    return Checkpoint(uri, ver, size, now, now + ttl_seconds if ttl_seconds else None, bool(owned), info)

  def load_run(self, run: Run | str, version: str | None, optimizer: bool, gradients: bool) -> None:
    self.call_model("restore_checkpoint", run, self.store.weight_files(version), optimizer, gradients)

  def read_stability(self, slices: dict | None) -> dict[str, bytes] | None:
    if not slices:
      return None
    refs = {v[0] for v in slices.values() if not isinstance(v, bytes)}
    blobs = {ref: self.store.get_blob(ref) for ref in refs}
    return {sid: v if isinstance(v, bytes) else blobs[v[0]][v[1] : v[1] + v[2]] for sid, v in slices.items()}

  @span("trainer.execute")
  def execute(self, cmd: Cmd) -> Completion:
    run, snapshot = cmd.model, cmd.snapshot
    reply, checkpoint = None, None
    try:
      if run and run.id != cmd.run:
        raise ValueError(f"run {run.id} does not match command for {cmd.run}")
      # Holding only the receipt releases a stale run's tensors before its replacement allocates weights.
      receipt = getattr(self.model.runs.get(cmd.run), "receipt", None)
      if snapshot and (receipt is None or receipt.snapshot != snapshot):
        self.drop_run(cmd.run)
      if cmd.op == Op.DELETE_MODEL and cmd.run not in self.model.runs:
        return Completion(ok({"type": cmd.op, "model_id": cmd.run}))
      if cmd.run not in self.model.runs and cmd.op not in (Op.CREATE_MODEL, Op.LOAD_WEIGHTS):
        if not snapshot:
          raise KeyError(f"model {cmd.run} lost its unsaved steps when its trainer stopped; call load_state")
        self.load_run(run or cmd.run, snapshot, optimizer=True, gradients=True)
        self.model.runs[cmd.run].observe(snapshot=snapshot)

      if cmd.op == Op.FORWARD_BACKWARD:
        logprobs, metrics = self.call_model("forward_request", cmd, self.read_stability(cmd.stability))
        reply = Reply(True, wire.PROTO, wire.output(logprobs, metrics))
      else:
        args = json.loads(cmd.body)
        match cmd.op:
          case Op.CREATE_MODEL:
            if run is None:  # Direct callers using the original command payload.
              run = Run(cmd.run, args["base_model"], args["rank"], lora=args["lora"])
            self.call_model("create_run", cmd.run, run.base, run.rank, run.lora)
          case Op.OPTIM_STEP:
            reply = ok({"type": cmd.op, "metrics": self.call_model("optim_step", cmd.run, args["adam_params"])})
          case Op.SAVE_WEIGHTS | Op.SAVE_WEIGHTS_FOR_SAMPLER | Op.SAVE_WEIGHTS_EXTERNAL:
            sampler = cmd.op != Op.SAVE_WEIGHTS
            checkpoint = self.save(
              cmd.run, args["uri"], sampler, args.get("ttl_seconds"), args.get("owned", False), cmd.version
            )
          case Op.LOAD_WEIGHTS:
            self.load_run(run or cmd.run, cmd.version, optimizer=args["optimizer"], gradients=False)
          case Op.DELETE_MODEL:
            self.drop_run(cmd.run)
          case _:
            raise ValueError(f"unknown op {cmd.op}")
        if reply is None:
          body = {"type": cmd.op, "model_id": cmd.run} | ({"path": args["uri"]} if "uri" in args else {})
          if "sampling_session_id" in args:
            body["sampling_session_id"] = args["sampling_session_id"]
          reply = ok(body)
    except Exception as e:
      reply = Reply.error(e)
    state = self.model.runs.get(cmd.run)
    receipt = (state.receipt or state.observe(revision=cmd.request_id)) if state else None
    return Completion(reply, residency=receipt, checkpoint=checkpoint)

  def save_run(self, run: str, version: str) -> str | None:
    if state := self.model.runs.get(run):
      ref, _, _ = self.checkpoint(run, version)
      state.observe(revision=state.receipt.revision if state.receipt else None, snapshot=ref)
      return ref
    return None

  def drop_run(self, run: str) -> None:
    if run in self.model.runs:
      self.call_model("delete_run", run)

  def park(self) -> None:
    self.call_model("place", "cpu")

  def resume(self, gpu: int | None = None) -> None:
    if gpu is not None and torch.cuda.is_available():
      torch.cuda.set_device(gpu)
    self.call_model("place", "cuda")


def main(descriptor: str) -> None:
  from tinyrl.workers.process import die_with_parent, serve

  die_with_parent()  # also for torchrun ranks, whose sessions are outside their launcher's process group
  if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
  if int(os.environ.get("WORLD_SIZE", 1)) > 1:
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    dist.init_process_group("cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo", device_id=dev)
  try:
    if dist.is_initialized() and dist.get_rank() > 0:
      serve_follower(Model())
    else:
      trainer = Trainer()
      serve(descriptor, lambda method, *args: getattr(trainer, method)(*args))
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  main(sys.argv[1])
