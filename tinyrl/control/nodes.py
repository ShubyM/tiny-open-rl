"""Live physical inventory and durable boot identities, independent of GPU work."""

from __future__ import annotations

import time
from dataclasses import dataclass

import msgspec

from tinyrl.helpers import LEASE_MS
from tinyrl.types import FencedError, NodeStatus

MAX_EXPIRED_BOOTS = 1024


@dataclass
class Node:
  boot_id: str
  until: float
  status: NodeStatus


class NodeTable(dict[str, Node]):
  def __init__(self, db):
    self.db = db
    grace = time.monotonic() + LEASE_MS / 1000
    super().__init__((n, Node(boot, grace, NodeStatus(0))) for n, boot in db.sql("SELECT id,boot FROM live_nodes"))

  def boot(self, n):
    return row[0] if (row := self.db.one("SELECT boot FROM live_nodes WHERE id=?", (n,))) else None

  def expired(self):
    now = time.monotonic()
    return [(nid, n.boot_id) for nid, n in self.items() if n.until <= now]

  def check_fence(self, node_id, boot_id):
    if self.db.one(
      "SELECT 1 FROM fenced WHERE boot_id IN (?,?)", (boot_id, msgspec.msgpack.encode((node_id, boot_id)))
    ):
      raise FencedError(f"fenced boot {node_id}/{boot_id}")

  def mark_fenced(self, node, boot):
    self.db.sql("DELETE FROM live_nodes WHERE id=? AND boot=?", (node, boot))
    self.db.sql("INSERT OR IGNORE INTO fenced(boot_id) VALUES(?)", (msgspec.msgpack.encode((node, boot)),))
    self.db.sql("DELETE FROM fenced WHERE seq<=(SELECT max(seq)-? FROM fenced)", (MAX_EXPIRED_BOOTS,))

  def fence(self, node_id, boot_id) -> Node | None:
    self.check_fence(node_id, boot_id)
    cur = self.get(node_id)
    if (cur and cur.boot_id != boot_id) or self.boot(node_id) not in (None, boot_id):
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
