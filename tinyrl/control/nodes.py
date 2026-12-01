"""Live physical inventory and durable boot identities, independent of GPU work."""

from __future__ import annotations

import time
from dataclasses import dataclass

from tinyrl.helpers import LEASE_MS
from tinyrl.types import FencedError, NodeStatus

MAX_EXPIRED_BOOTS = 1024


@dataclass
class Node:
  boot_id: str
  until: float
  status: NodeStatus


class NodeTable(dict[str, Node]):
  def __init__(self, meta, owners):
    self.meta = meta
    restored = {owner[1]: owner[2] for owner in owners if owner} | meta.get("live_boots", {})
    grace = time.monotonic() + LEASE_MS / 1000
    super().__init__((nid, Node(boot, grace, NodeStatus(0))) for nid, boot in restored.items())

  def expired(self):
    now = time.monotonic()
    return [(nid, n.boot_id) for nid, n in self.items() if n.until <= now]

  def check_fence(self, node_id, boot_id):
    denied = self.meta.get("expired_boots", ())
    if boot_id in denied or [node_id, boot_id] in denied:  # legacy fences contained only the boot
      raise FencedError(f"fenced boot {node_id}/{boot_id}")

  def mark_fenced(self, node_id, boot_id):
    live = self.meta.get("live_boots", {})
    if live.get(node_id) == boot_id:
      self.meta["live_boots"] = {n: b for n, b in live.items() if n != node_id}
    denied, pair = self.meta.get("expired_boots", []), [node_id, boot_id]
    if pair not in denied and boot_id not in denied:
      self.meta["expired_boots"] = [*denied[-(MAX_EXPIRED_BOOTS - 1) :], pair]

  def fence(self, node_id, boot_id) -> Node | None:
    self.check_fence(node_id, boot_id)
    cur = self.get(node_id)
    if (cur and cur.boot_id != boot_id) or self.meta.get("live_boots", {}).get(node_id, boot_id) != boot_id:
      raise FencedError(f"superseded boot {node_id}/{boot_id}")
    if cur:
      cur.until = time.monotonic() + LEASE_MS / 1000
    return cur

  def record(self, node_id, boot_id, status, now):
    cur = self.get(node_id)
    new = cur is None or not cur.status.gpus or cur.boot_id != boot_id
    changed = new or (cur.status.gpus, cur.status.draining) != (status.gpus, status.draining)
    self[node_id] = Node(boot_id, now + LEASE_MS / 1000, status)
    return new, changed

  def active_gpus(self) -> dict[str, int]:
    return {nid: n.status.gpus for nid, n in self.items() if n.status.gpus and not n.status.draining}
