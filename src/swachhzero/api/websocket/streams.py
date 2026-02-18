"""WebSocket streaming for real-time environmental data.

Provides connection management and streaming for live sensor data,
prediction updates, and alert notifications via WebSocket channels.

Classes
-------
* :class:`WebSocketManager` — manages active connections and broadcasting
* ``router`` — FastAPI router with ``/ws/{channel}`` endpoint

Channels
--------
* ``sensor_updates`` — real-time sensor data feed
* ``predictions`` — live prediction result stream
* ``alerts`` — environmental and system alert notifications
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = ["WebSocketManager", "router", "ws_manager"]

logger = get_logger(__name__)
router = APIRouter()

# Allowed channels
CHANNELS = {"sensor_updates", "predictions", "alerts"}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class WSMessage(BaseModel):
    """WebSocket message envelope."""

    channel: str
    event: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    message_id: str = Field(default_factory=lambda: uuid4().hex[:12])


class ConnectionInfo(BaseModel):
    """Metadata about an active WebSocket connection."""

    client_id: str
    channel: str
    connected_at: str
    remote_addr: str = "unknown"
    messages_sent: int = 0


# ---------------------------------------------------------------------------
# WebSocket manager
# ---------------------------------------------------------------------------

class WebSocketManager:
    """Manages active WebSocket connections and message broadcasting.

    Handles client registration per channel, disconnection cleanup,
    broadcasting to all clients on a channel, and individual messaging.

    Usage::

        manager = WebSocketManager()
        await manager.connect(websocket, "sensor_updates")
        await manager.broadcast("sensor_updates", {"pm25": 35.2})
    """

    def __init__(self) -> None:
        # channel → {client_id: (websocket, metadata)}
        self._connections: dict[str, dict[str, tuple[WebSocket, ConnectionInfo]]] = {
            ch: {} for ch in CHANNELS
        }
        self._lock = asyncio.Lock()
        self._total_messages_sent = 0
        logger.info("websocket_manager_initialized", channels=sorted(CHANNELS))

    # -- Connection lifecycle -----------------------------------------------

    async def connect(
        self,
        websocket: WebSocket,
        channel: str,
        client_id: str | None = None,
    ) -> str:
        """Register a new WebSocket connection on a channel.

        Args:
            websocket: WebSocket connection instance.
            channel: Channel to subscribe to.
            client_id: Optional client identifier (auto-generated if omitted).

        Returns:
            Assigned client ID.

        Raises:
            ValueError: If the channel is not recognized.
        """
        if channel not in CHANNELS:
            await websocket.close(code=4000, reason=f"Unknown channel: {channel}")
            raise ValueError(f"Unknown channel: {channel}")

        await websocket.accept()

        cid = client_id or uuid4().hex[:10]
        remote = "unknown"
        if websocket.client:
            remote = f"{websocket.client.host}:{websocket.client.port}"

        info = ConnectionInfo(
            client_id=cid,
            channel=channel,
            connected_at=datetime.now(timezone.utc).isoformat(),
            remote_addr=remote,
        )

        async with self._lock:
            self._connections[channel][cid] = (websocket, info)

        # Update metrics
        collector = get_metrics_collector()
        collector.active_connections.inc(channel=channel)

        logger.info(
            "ws_client_connected",
            client_id=cid,
            channel=channel,
            remote=remote,
            total_on_channel=len(self._connections[channel]),
        )

        # Send welcome message
        welcome = WSMessage(
            channel=channel,
            event="connected",
            data={"client_id": cid, "channel": channel},
        )
        await self._send(websocket, welcome)

        return cid

    async def disconnect(self, websocket: WebSocket) -> None:
        """Remove a WebSocket connection from all channels.

        Args:
            websocket: WebSocket to disconnect.
        """
        collector = get_metrics_collector()

        async with self._lock:
            for channel, clients in self._connections.items():
                to_remove: list[str] = []
                for cid, (ws, info) in clients.items():
                    if ws is websocket:
                        to_remove.append(cid)
                for cid in to_remove:
                    del clients[cid]
                    collector.active_connections.dec(channel=channel)
                    logger.info(
                        "ws_client_disconnected",
                        client_id=cid,
                        channel=channel,
                    )

    async def disconnect_client(self, client_id: str) -> bool:
        """Disconnect a specific client by ID.

        Returns ``True`` if the client was found and disconnected.
        """
        collector = get_metrics_collector()
        found = False

        async with self._lock:
            for channel, clients in self._connections.items():
                if client_id in clients:
                    ws, info = clients.pop(client_id)
                    collector.active_connections.dec(channel=channel)
                    try:
                        await ws.close(code=1000, reason="Disconnected by server")
                    except Exception:
                        pass
                    found = True
                    logger.info("ws_client_force_disconnected", client_id=client_id)
                    break

        return found

    # -- Broadcasting -------------------------------------------------------

    async def broadcast(self, channel: str, data: dict[str, Any], event: str = "update") -> int:
        """Send a message to all clients subscribed to a channel.

        Args:
            channel: Target channel.
            data: Message payload.
            event: Event type name.

        Returns:
            Number of clients that received the message.
        """
        if channel not in self._connections:
            return 0

        message = WSMessage(channel=channel, event=event, data=data)
        sent = 0
        disconnected: list[str] = []

        async with self._lock:
            clients = dict(self._connections[channel])

        for cid, (ws, info) in clients.items():
            try:
                await self._send(ws, message)
                info.messages_sent += 1
                sent += 1
            except Exception:
                disconnected.append(cid)

        # Cleanup disconnected clients
        if disconnected:
            async with self._lock:
                collector = get_metrics_collector()
                for cid in disconnected:
                    if cid in self._connections[channel]:
                        del self._connections[channel][cid]
                        collector.active_connections.dec(channel=channel)
                        logger.debug("ws_stale_client_removed", client_id=cid, channel=channel)

        self._total_messages_sent += sent
        return sent

    async def send_to_client(
        self,
        client_id: str,
        data: dict[str, Any],
        event: str = "message",
    ) -> bool:
        """Send a message to a specific client.

        Args:
            client_id: Target client identifier.
            data: Message payload.
            event: Event type.

        Returns:
            ``True`` if message was sent successfully.
        """
        for channel, clients in self._connections.items():
            if client_id in clients:
                ws, info = clients[client_id]
                message = WSMessage(channel=channel, event=event, data=data)
                try:
                    await self._send(ws, message)
                    info.messages_sent += 1
                    return True
                except Exception:
                    return False
        return False

    # -- Info ---------------------------------------------------------------

    def get_connection_count(self, channel: str | None = None) -> int:
        """Return the number of active connections, optionally per channel."""
        if channel:
            return len(self._connections.get(channel, {}))
        return sum(len(clients) for clients in self._connections.values())

    def get_active_connections(self) -> dict[str, list[ConnectionInfo]]:
        """Return all active connection info grouped by channel."""
        result: dict[str, list[ConnectionInfo]] = {}
        for channel, clients in self._connections.items():
            infos = [info for _, info in clients.values()]
            if infos:
                result[channel] = infos
        return result

    @property
    def total_messages_sent(self) -> int:
        """Total messages sent across all channels."""
        return self._total_messages_sent

    # -- Internal -----------------------------------------------------------

    @staticmethod
    async def _send(ws: WebSocket, message: WSMessage) -> None:
        """Send a serialized message over a WebSocket."""
        await ws.send_text(message.model_dump_json())


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

ws_manager = WebSocketManager()


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@router.websocket("/ws/{channel}")
async def websocket_endpoint(websocket: WebSocket, channel: str) -> None:
    """WebSocket endpoint for real-time streaming.

    Clients connect to ``/ws/{channel}`` where channel is one of:
    ``sensor_updates``, ``predictions``, ``alerts``.

    The server sends push messages on the channel. Clients can also
    send JSON messages which are logged and optionally re-broadcast.
    """
    if channel not in CHANNELS:
        await websocket.close(code=4000, reason=f"Unknown channel: {channel}")
        return

    try:
        client_id = await ws_manager.connect(websocket, channel)
    except ValueError:
        return

    try:
        while True:
            # Receive messages from client (keep-alive / commands)
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                event_type = data.get("event", "client_message")

                if event_type == "ping":
                    pong = WSMessage(
                        channel=channel,
                        event="pong",
                        data={"client_id": client_id},
                    )
                    await ws_manager._send(websocket, pong)
                elif event_type == "subscribe":
                    # Client wants additional info — acknowledged
                    logger.debug("ws_client_subscribe", client_id=client_id, data=data)
                else:
                    logger.debug(
                        "ws_client_message",
                        client_id=client_id,
                        channel=channel,
                        event=event_type,
                    )
            except json.JSONDecodeError:
                logger.debug("ws_invalid_json", client_id=client_id)

    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        logger.exception("ws_connection_error", client_id=client_id, channel=channel)
        await ws_manager.disconnect(websocket)
