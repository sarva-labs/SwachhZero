"""REST and GraphQL API services.

Provides FastAPI-based REST endpoints, GraphQL schema,
WebSocket streaming, and API middleware for the SwachhZero platform.
"""

from __future__ import annotations

__all__ = [
    "create_app",
    "routes",
    "graphql",
    "websocket",
]
