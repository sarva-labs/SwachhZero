"""Neo4j graph database interface for knowledge-graph operations.

Provides an async client for creating nodes and relationships,
traversing neighbourhoods, finding shortest paths, extracting
sub-graphs, and executing raw Cypher queries.  Designed for
ecosystem / biodiversity knowledge graphs in SwachhZero.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.config import DatabaseSettings, get_settings
from swachhzero.core.exceptions import DataNotFoundError, DataStorageError
from swachhzero.core.logging import get_logger

__all__ = [
    "GraphDBClient",
    "GraphNode",
    "GraphRelationship",
    "SubGraph",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class GraphNode(BaseModel):
    """A node in the knowledge graph.

    Attributes:
        id: Unique node identifier.
        labels: Neo4j labels (e.g. ``["Species", "Endangered"]``).
        properties: Key-value properties stored on the node.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    labels: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphRelationship(BaseModel):
    """An edge in the knowledge graph.

    Attributes:
        id: Unique relationship identifier.
        from_id: Source node ID.
        to_id: Target node ID.
        rel_type: Relationship type (e.g. ``"DEPENDS_ON"``).
        properties: Key-value properties stored on the edge.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    from_id: str
    to_id: str
    rel_type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class SubGraph(BaseModel):
    """A sub-graph extracted from the knowledge graph.

    Attributes:
        nodes: Nodes in the sub-graph.
        relationships: Edges in the sub-graph.
    """

    nodes: list[GraphNode] = Field(default_factory=list)
    relationships: list[GraphRelationship] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class GraphDBClient:
    """Async interface for Neo4j knowledge-graph operations.

    Uses the official ``neo4j`` async driver under the hood.

    Args:
        uri: Neo4j Bolt URI (e.g. ``bolt://localhost:7687``).
        auth: ``(user, password)`` tuple.  If *None*, loaded from
            :class:`DatabaseSettings`.
    """

    def __init__(
        self,
        uri: str | None = None,
        auth: tuple[str, str] | None = None,
    ) -> None:
        settings = get_settings().database
        self._uri = uri or settings.neo4j_uri
        self._auth = auth or (settings.neo4j_user, settings.neo4j_password)
        self._driver: Any = None  # neo4j.AsyncDriver once connected
        logger.info("graphdb_client_init", uri=self._uri)

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Open the Neo4j async driver.

        Raises:
            DataStorageError: On connection failure.
        """
        try:
            from neo4j import AsyncGraphDatabase  # type: ignore[import-untyped]

            self._driver = AsyncGraphDatabase.driver(
                self._uri,
                auth=self._auth,
            )
            # Verify connectivity
            await self._driver.verify_connectivity()
            logger.info("graphdb_connected", uri=self._uri)
        except Exception as exc:
            raise DataStorageError(
                "Failed to connect to Neo4j",
                details={"uri": self._uri, "error": str(exc)},
            ) from exc

    async def disconnect(self) -> None:
        """Close the driver and release all connections."""
        if self._driver is not None:
            await self._driver.close()
            self._driver = None
            logger.info("graphdb_disconnected")

    async def __aenter__(self) -> GraphDBClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()

    def _ensure_driver(self) -> Any:
        if self._driver is None:
            raise DataStorageError(
                "GraphDBClient is not connected; call connect() first"
            )
        return self._driver

    # -- node operations -----------------------------------------------------

    async def create_node(
        self,
        label: str,
        properties: dict[str, Any] | None = None,
    ) -> GraphNode:
        """Create a node with a single label and properties.

        Args:
            label: Node label.
            properties: Key-value properties.

        Returns:
            The created :class:`GraphNode`.
        """
        driver = self._ensure_driver()
        props = properties or {}
        node_id = str(uuid4())
        props["_id"] = node_id

        cypher = f"CREATE (n:{_safe_label(label)} $props) RETURN n"

        try:
            async with driver.session() as session:
                result = await session.run(cypher, props=props)
                record = await result.single()
        except Exception as exc:
            raise DataStorageError(
                f"Failed to create node with label '{label}'",
                details={"error": str(exc)},
            ) from exc

        logger.info("node_created", label=label, id=node_id)
        return GraphNode(id=node_id, labels=[label], properties=props)

    # -- relationship operations ---------------------------------------------

    async def create_relationship(
        self,
        from_id: str,
        to_id: str,
        rel_type: str,
        properties: dict[str, Any] | None = None,
    ) -> GraphRelationship:
        """Create a directed relationship between two nodes.

        Nodes are matched by their ``_id`` property.

        Args:
            from_id: Source node ``_id``.
            to_id: Target node ``_id``.
            rel_type: Relationship type.
            properties: Edge properties.

        Returns:
            The created :class:`GraphRelationship`.
        """
        driver = self._ensure_driver()
        props = properties or {}
        rel_id = str(uuid4())
        props["_id"] = rel_id

        cypher = (
            "MATCH (a {_id: $from_id}), (b {_id: $to_id}) "
            f"CREATE (a)-[r:{_safe_label(rel_type)} $props]->(b) "
            "RETURN r"
        )

        try:
            async with driver.session() as session:
                result = await session.run(
                    cypher,
                    from_id=from_id,
                    to_id=to_id,
                    props=props,
                )
                record = await result.single()
                if record is None:
                    raise DataNotFoundError(
                        "One or both nodes not found",
                        details={"from_id": from_id, "to_id": to_id},
                    )
        except DataNotFoundError:
            raise
        except Exception as exc:
            raise DataStorageError(
                f"Failed to create relationship {rel_type}",
                details={"error": str(exc)},
            ) from exc

        logger.info(
            "relationship_created",
            rel_type=rel_type,
            from_id=from_id,
            to_id=to_id,
        )
        return GraphRelationship(
            id=rel_id,
            from_id=from_id,
            to_id=to_id,
            rel_type=rel_type,
            properties=props,
        )

    # -- traversal queries ---------------------------------------------------

    async def query_neighbors(
        self,
        node_id: str,
        *,
        rel_type: str | None = None,
        depth: int = 1,
    ) -> list[GraphNode]:
        """Retrieve neighbours of a node up to *depth* hops.

        Args:
            node_id: Starting node ``_id``.
            rel_type: Optional relationship type filter.
            depth: Maximum traversal depth.

        Returns:
            List of neighbouring :class:`GraphNode` instances.
        """
        driver = self._ensure_driver()
        rel_pattern = f":{_safe_label(rel_type)}" if rel_type else ""
        cypher = (
            f"MATCH (start {{_id: $node_id}})-[{rel_pattern}*1..{depth}]-(neighbor) "
            "RETURN DISTINCT neighbor"
        )

        try:
            async with driver.session() as session:
                result = await session.run(cypher, node_id=node_id)
                records = await result.data()
        except Exception as exc:
            raise DataStorageError(
                f"Neighbor query failed for node {node_id}",
                details={"error": str(exc)},
            ) from exc

        nodes: list[GraphNode] = []
        for rec in records:
            n = rec.get("neighbor", {})
            nodes.append(
                GraphNode(
                    id=n.get("_id", ""),
                    labels=list(getattr(n, "labels", [])),
                    properties=dict(n) if isinstance(n, dict) else {},
                )
            )
        return nodes

    async def query_path(
        self,
        from_id: str,
        to_id: str,
    ) -> list[GraphNode]:
        """Find the shortest path between two nodes.

        Args:
            from_id: Start node ``_id``.
            to_id: End node ``_id``.

        Returns:
            Ordered list of :class:`GraphNode` along the shortest path.

        Raises:
            DataNotFoundError: If no path exists.
        """
        driver = self._ensure_driver()
        cypher = (
            "MATCH p = shortestPath("
            "(a {_id: $from_id})-[*]-(b {_id: $to_id})"
            ") RETURN nodes(p) AS nodes"
        )

        try:
            async with driver.session() as session:
                result = await session.run(cypher, from_id=from_id, to_id=to_id)
                record = await result.single()
        except Exception as exc:
            raise DataStorageError(
                "Shortest path query failed",
                details={"error": str(exc)},
            ) from exc

        if record is None:
            raise DataNotFoundError(
                f"No path found from {from_id} to {to_id}",
                details={"from_id": from_id, "to_id": to_id},
            )

        path_nodes: list[GraphNode] = []
        for n in record["nodes"]:
            path_nodes.append(
                GraphNode(
                    id=n.get("_id", ""),
                    labels=list(getattr(n, "labels", [])),
                    properties=dict(n) if isinstance(n, dict) else {},
                )
            )
        return path_nodes

    async def query_subgraph(
        self,
        center_id: str,
        radius: int = 2,
    ) -> SubGraph:
        """Extract a sub-graph around a centre node.

        Args:
            center_id: Centre node ``_id``.
            radius: Maximum hop distance.

        Returns:
            A :class:`SubGraph` containing nodes and relationships.
        """
        driver = self._ensure_driver()
        cypher = (
            f"MATCH path = (center {{_id: $center_id}})-[*0..{radius}]-(n) "
            "UNWIND relationships(path) AS rel "
            "WITH collect(DISTINCT n) + [center] AS all_nodes, "
            "     collect(DISTINCT rel) AS all_rels, center "
            "RETURN all_nodes, all_rels"
        )

        try:
            async with driver.session() as session:
                result = await session.run(cypher, center_id=center_id)
                record = await result.single()
        except Exception as exc:
            raise DataStorageError(
                f"Sub-graph query failed for {center_id}",
                details={"error": str(exc)},
            ) from exc

        if record is None:
            return SubGraph()

        nodes: list[GraphNode] = []
        for n in record.get("all_nodes", []):
            nodes.append(
                GraphNode(
                    id=n.get("_id", ""),
                    labels=list(getattr(n, "labels", [])),
                    properties=dict(n) if isinstance(n, dict) else {},
                )
            )

        rels: list[GraphRelationship] = []
        for r in record.get("all_rels", []):
            rels.append(
                GraphRelationship(
                    id=r.get("_id", str(uuid4())),
                    from_id=str(getattr(r, "start_node", {}).get("_id", "")),
                    to_id=str(getattr(r, "end_node", {}).get("_id", "")),
                    rel_type=getattr(r, "type", "UNKNOWN"),
                    properties=dict(r) if isinstance(r, dict) else {},
                )
            )

        return SubGraph(nodes=nodes, relationships=rels)

    # -- raw Cypher ----------------------------------------------------------

    async def run_cypher(
        self,
        query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a raw Cypher query and return all result records.

        Args:
            query: Cypher query string.
            params: Positional/named parameters.

        Returns:
            List of result-record dicts.
        """
        driver = self._ensure_driver()
        try:
            async with driver.session() as session:
                result = await session.run(query, **(params or {}))
                records = await result.data()
            logger.debug("cypher_executed", query=query[:80])
            return records
        except Exception as exc:
            raise DataStorageError(
                "Cypher query execution failed",
                details={"query": query[:200], "error": str(exc)},
            ) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_label(name: str) -> str:
    """Sanitize a label / relationship type for safe Cypher embedding.

    Only alphanumerics and underscores are allowed.
    """
    import re

    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned:
        raise DataStorageError(f"Invalid label/type: {name!r}")
    return cleaned
