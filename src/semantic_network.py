"""
Labelled Knowledge Graph / Semantic Network Engine (KRR-A02).

Represents hospital entities as typed nodes and relationships as labelled,
weighted directed edges. Implements core graph traversal algorithms:
- Breadth-First Search (BFS) shortest hop path
- Dijkstra weighted shortest route (for hospital wayfinding distance/time)
- Depth-First Search (DFS) bounded path enumeration
- Multi-hop relational pattern traversal (e.g., Service -> PERFORMED_BY ->
  Specialist -> HAS_APPOINTMENT_SLOT -> Slot)
- k-hop neighborhood extraction for visualization and explanation.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class EntityNode:
    """A node in the Hospital Semantic Network."""

    node_id: str
    label: str
    entity_type: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    wikidata_qid: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "entity_type": self.entity_type,
            "wikidata_qid": self.wikidata_qid,
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True)
class SemanticEdge:
    """A labelled, directed, weighted relationship between two entities."""

    source: str
    relation: str
    target: str
    weight: float = 1.0
    metadata: Tuple[Tuple[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
            "weight": self.weight,
            "metadata": dict(self.metadata),
        }


@dataclass
class TraversalPath:
    """Represents a resolved path across one or more labelled hops."""

    nodes: List[str]
    edges: List[SemanticEdge]
    total_weight: float = 0.0

    @property
    def hops(self) -> int:
        return len(self.edges)

    def format_readable(self, network: "SemanticNetwork") -> str:
        if not self.nodes:
            return "(empty path)"
        parts = [f"{network.node_label(self.nodes[0])} [{self.nodes[0]}]"]
        for edge in self.edges:
            parts.append(
                f" --({edge.relation})--> {network.node_label(edge.target)} [{edge.target}]"
            )
        return "".join(parts)

    def to_dict(self, network: "SemanticNetwork") -> Dict[str, Any]:
        return {
            "hops": self.hops,
            "total_weight": round(self.total_weight, 2),
            "nodes": [
                {
                    "id": nid,
                    "label": network.node_label(nid),
                    "type": network.get_node(nid).entity_type
                    if network.get_node(nid)
                    else "UNKNOWN",
                }
                for nid in self.nodes
            ],
            "edges": [e.to_dict() for e in self.edges],
            "readable": self.format_readable(network),
        }


class SemanticNetwork:
    """
    Directed labelled multigraph powering semantic traversal, wayfinding,
    and multi-hop query answering over the Hospital Service Knowledge Base.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, EntityNode] = {}
        self._outgoing: Dict[str, List[SemanticEdge]] = {}
        self._incoming: Dict[str, List[SemanticEdge]] = {}
        self._edge_set: Set[Tuple[str, str, str]] = set()

    def add_node(self, node: EntityNode) -> EntityNode:
        self._nodes[node.node_id] = node
        self._outgoing.setdefault(node.node_id, [])
        self._incoming.setdefault(node.node_id, [])
        return node

    def get_node(self, node_id: str) -> Optional[EntityNode]:
        return self._nodes.get(node_id)

    def node_label(self, node_id: str) -> str:
        node = self._nodes.get(node_id)
        return node.label if node else node_id

    def add_edge(
        self,
        source: str,
        relation: str,
        target: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        key = (source, relation, target)
        if key in self._edge_set:
            return False
        self._edge_set.add(key)
        meta_tuple = tuple(sorted((metadata or {}).items()))
        edge = SemanticEdge(
            source=source,
            relation=relation,
            target=target,
            weight=weight,
            metadata=meta_tuple,
        )
        self._outgoing.setdefault(source, []).append(edge)
        self._incoming.setdefault(target, []).append(edge)
        return True

    def outgoing(
        self, node_id: str, relation: Optional[str] = None
    ) -> List[SemanticEdge]:
        edges = self._outgoing.get(node_id, [])
        if relation is None:
            return list(edges)
        return [e for e in edges if e.relation == relation]

    def incoming(
        self, node_id: str, relation: Optional[str] = None
    ) -> List[SemanticEdge]:
        edges = self._incoming.get(node_id, [])
        if relation is None:
            return list(edges)
        return [e for e in edges if e.relation == relation]

    def all_nodes(self, entity_type: Optional[str] = None) -> List[EntityNode]:
        if entity_type is None:
            return list(self._nodes.values())
        return [n for n in self._nodes.values() if n.entity_type == entity_type]

    def all_edges(self, relation: Optional[str] = None) -> List[SemanticEdge]:
        edges: List[SemanticEdge] = []
        for elist in self._outgoing.values():
            for e in elist:
                if relation is None or e.relation == relation:
                    edges.append(e)
        return edges

    # ------------------------------------------------------------------
    # Graph Traversal Algorithms
    # ------------------------------------------------------------------

    def bfs_shortest_path(
        self,
        start_id: str,
        goal_id: str,
        allowed_relations: Optional[Set[str]] = None,
        undirected: bool = False,
        max_depth: int = 8,
    ) -> Optional[TraversalPath]:
        """Breadth-First Search for minimum-hop path between start_id and goal_id."""
        if start_id not in self._nodes or goal_id not in self._nodes:
            return None
        if start_id == goal_id:
            return TraversalPath(nodes=[start_id], edges=[], total_weight=0.0)

        queue: deque[Tuple[str, List[str], List[SemanticEdge], float]] = deque(
            [(start_id, [start_id], [], 0.0)]
        )
        visited: Set[str] = {start_id}

        while queue:
            curr, path_nodes, path_edges, weight_sum = queue.popleft()
            if len(path_edges) >= max_depth:
                continue

            candidates: List[Tuple[str, SemanticEdge]] = []
            for e in self._outgoing.get(curr, []):
                if allowed_relations is None or e.relation in allowed_relations:
                    candidates.append((e.target, e))
            if undirected:
                for e in self._incoming.get(curr, []):
                    if allowed_relations is None or e.relation in allowed_relations:
                        rev_edge = SemanticEdge(
                            source=curr,
                            relation=f"INV_{e.relation}",
                            target=e.source,
                            weight=e.weight,
                            metadata=e.metadata,
                        )
                        candidates.append((e.source, rev_edge))

            for nxt, edge in candidates:
                if nxt == goal_id:
                    return TraversalPath(
                        nodes=path_nodes + [nxt],
                        edges=path_edges + [edge],
                        total_weight=weight_sum + edge.weight,
                    )
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(
                        (
                            nxt,
                            path_nodes + [nxt],
                            path_edges + [edge],
                            weight_sum + edge.weight,
                        )
                    )
        return None

    def shortest_weighted_path(
        self,
        start_id: str,
        goal_id: str,
        allowed_relations: Optional[Set[str]] = None,
        undirected: bool = True,
    ) -> Optional[TraversalPath]:
        """Dijkstra's algorithm for shortest walking/routing distance."""
        if start_id not in self._nodes or goal_id not in self._nodes:
            return None
        pq: List[Tuple[float, str, List[str], List[SemanticEdge]]] = [
            (0.0, start_id, [start_id], [])
        ]
        best_cost: Dict[str, float] = {start_id: 0.0}

        while pq:
            cost, curr, nodes, edges = heapq.heappop(pq)
            if curr == goal_id:
                return TraversalPath(nodes=nodes, edges=edges, total_weight=cost)
            if cost > best_cost.get(curr, float("inf")):
                continue

            neighbors: List[Tuple[str, SemanticEdge]] = []
            for e in self._outgoing.get(curr, []):
                if allowed_relations is None or e.relation in allowed_relations:
                    neighbors.append((e.target, e))
            if undirected:
                for e in self._incoming.get(curr, []):
                    if allowed_relations is None or e.relation in allowed_relations:
                        rev = SemanticEdge(
                            source=curr,
                            relation=f"INV_{e.relation}",
                            target=e.source,
                            weight=e.weight,
                            metadata=e.metadata,
                        )
                        neighbors.append((e.source, rev))

            for nxt, edge in neighbors:
                new_cost = cost + edge.weight
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    heapq.heappush(pq, (new_cost, nxt, nodes + [nxt], edges + [edge]))
        return None

    def dfs_all_paths(
        self,
        start_id: str,
        goal_id: str,
        max_depth: int = 4,
        allowed_relations: Optional[Set[str]] = None,
    ) -> List[TraversalPath]:
        """Depth-First Search returning all simple directed paths up to max_depth."""
        results: List[TraversalPath] = []
        if start_id not in self._nodes or goal_id not in self._nodes:
            return results

        def _dfs(
            curr: str,
            nodes: List[str],
            edges: List[SemanticEdge],
            weight_sum: float,
            visited: Set[str],
        ) -> None:
            if curr == goal_id:
                results.append(
                    TraversalPath(
                        nodes=list(nodes), edges=list(edges), total_weight=weight_sum
                    )
                )
                return
            if len(edges) >= max_depth:
                return
            for e in self._outgoing.get(curr, []):
                if allowed_relations is not None and e.relation not in allowed_relations:
                    continue
                if e.target not in visited:
                    visited.add(e.target)
                    nodes.append(e.target)
                    edges.append(e)
                    _dfs(e.target, nodes, edges, weight_sum + e.weight, visited)
                    edges.pop()
                    nodes.pop()
                    visited.remove(e.target)

        _dfs(start_id, [start_id], [], 0.0, {start_id})
        return results

    def multi_hop_traverse(
        self,
        start_id: str,
        relation_chain: List[str],
    ) -> List[TraversalPath]:
        """
        Follow an ordered sequence of labelled relations from start_id.
        Supports inverse traversal using the prefix 'INV_<RELATION>'.
        Example:
            ['OFFERS_SERVICE', 'PERFORMED_BY', 'HAS_APPOINTMENT_SLOT']
        """
        if start_id not in self._nodes:
            return []

        frontier: List[Tuple[str, List[str], List[SemanticEdge], float]] = [
            (start_id, [start_id], [], 0.0)
        ]

        for rel in relation_chain:
            next_frontier: List[Tuple[str, List[str], List[SemanticEdge], float]] = []
            is_inv = rel.startswith("INV_")
            raw_rel = rel[4:] if is_inv else rel

            for curr, nodes, edges, wsum in frontier:
                if is_inv:
                    matched_edges = [
                        SemanticEdge(
                            source=curr,
                            relation=rel,
                            target=e.source,
                            weight=e.weight,
                            metadata=e.metadata,
                        )
                        for e in self._incoming.get(curr, [])
                        if e.relation == raw_rel
                    ]
                else:
                    matched_edges = [
                        e
                        for e in self._outgoing.get(curr, [])
                        if e.relation == raw_rel
                    ]

                for edge in matched_edges:
                    if edge.target in nodes:
                        continue  # prevent cycles
                    next_frontier.append(
                        (
                            edge.target,
                            nodes + [edge.target],
                            edges + [edge],
                            wsum + edge.weight,
                        )
                    )
            frontier = next_frontier
            if not frontier:
                break

        return [
            TraversalPath(nodes=n, edges=e, total_weight=w)
            for _, n, e, w in frontier
        ]

    def get_k_hop_neighborhood(
        self, center_id: str, k: int = 2
    ) -> Tuple[Set[str], List[SemanticEdge]]:
        """Extract all nodes and edges within k hops (undirected) of center_id."""
        if center_id not in self._nodes:
            return set(), []
        visited: Set[str] = {center_id}
        queue: deque[Tuple[str, int]] = deque([(center_id, 0)])
        while queue:
            curr, depth = queue.popleft()
            if depth >= k:
                continue
            for e in self._outgoing.get(curr, []):
                if e.target not in visited:
                    visited.add(e.target)
                    queue.append((e.target, depth + 1))
            for e in self._incoming.get(curr, []):
                if e.source not in visited:
                    visited.add(e.source)
                    queue.append((e.source, depth + 1))

        sub_edges = [
            e
            for e in self.all_edges()
            if e.source in visited and e.target in visited
        ]
        return visited, sub_edges

    def stats(self) -> Dict[str, Any]:
        node_types: Dict[str, int] = {}
        for n in self._nodes.values():
            node_types[n.entity_type] = node_types.get(n.entity_type, 0) + 1
        rel_types: Dict[str, int] = {}
        total_edges = 0
        for e in self.all_edges():
            rel_types[e.relation] = rel_types.get(e.relation, 0) + 1
            total_edges += 1
        return {
            "total_nodes": len(self._nodes),
            "total_edges": total_edges,
            "node_types": node_types,
            "relation_types": rel_types,
        }
