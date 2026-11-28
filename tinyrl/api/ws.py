"""Full-duplex `/internal/ws` msgpack channel between GPU node daemons and `Controller`."""

from __future__ import annotations

import asyncio
import contextlib

import msgspec
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from tinyrl.control.controller import Controller
from tinyrl.types import NodeMsg


def router(ctrl: Controller) -> APIRouter:
  r = APIRouter()
  live_ws: dict[str, tuple[WebSocket, asyncio.Task | None]] = {}
  closing: set[asyncio.Task] = set()

  def close_later(old: WebSocket) -> None:
    async def _close() -> None:
      with contextlib.suppress(BaseException):
        await old.close()

    t = asyncio.create_task(_close())
    closing.add(t)
    t.add_done_callback(closing.discard)

  @r.websocket("/internal/ws")
  async def node_ws(ws: WebSocket) -> None:
    await ws.accept()
    bound_node: tuple[str, str] | None = None
    pusher: asyncio.Task | None = None
    send_lock = asyncio.Lock()

    async def push_loop(node_id: str, boot_id: str) -> None:
      while (node := ctrl.nodes.get(node_id)) is not None and node.boot_id == boot_id:
        await node.push_ev.wait()
        async with send_lock:
          node = ctrl.nodes.get(node_id)
          if live_ws.get(node_id, (None, None))[0] is not ws or node is None or node.boot_id != boot_id:
            return
          out = node.drain_push()
          if out.tasks or out.cancel or out.stage or out.sweep is not None or out.ack:
            await ws.send_bytes(msgspec.msgpack.encode(out))

    try:
      while True:
        msg = msgspec.msgpack.decode(await ws.receive_bytes(), type=NodeMsg)
        async with send_lock:
          if bound_node is not None and live_ws.get(bound_node[0], (None, None))[0] is not ws:
            await ws.close()
            return
          reply = ctrl.handle(msg)
          if not reply.reset:
            old_ws, old_pusher = live_ws.get(msg.node, (None, None))
            if old_ws is not None and old_ws is not ws:
              if old_pusher is not None:
                old_pusher.cancel()
              close_later(old_ws)
            live_ws[msg.node] = (ws, pusher if bound_node == (msg.node, msg.boot_id) else None)
          await ws.send_bytes(msgspec.msgpack.encode(reply))
          if reply.reset or live_ws.get(msg.node, (None, None))[0] is not ws:
            await ws.close()
            return
          if bound_node != (msg.node, msg.boot_id):
            if pusher is not None:
              pusher.cancel()
            bound_node = (msg.node, msg.boot_id)
            pusher = asyncio.create_task(push_loop(*bound_node))
            live_ws[msg.node] = (ws, pusher)
    except (WebSocketDisconnect, RuntimeError):
      pass
    finally:
      if pusher is not None:
        pusher.cancel()
        with contextlib.suppress(BaseException):
          await pusher
      if bound_node is not None and live_ws.get(bound_node[0], (None, None))[0] is ws:
        live_ws.pop(bound_node[0], None)

  return r
