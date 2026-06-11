"""Logical model graph: nodes, edges, shape propagation and (de)serialization.

This module is pure Python (no Qt, no torch) so it can be unit-tested headlessly
and reused by the code generator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import registry
from .registry import Shape, ShapeError, fmt_shape


@dataclass
class Node:
    id: int
    key: str                                  # registry key
    params: Dict[str, Any] = field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0
    name: str = ""                            # optional user label
    # computed:
    in_shapes: List[Optional[Shape]] = field(default_factory=list)
    out_shape: Optional[Shape] = None
    error: Optional[str] = None
    param_count: int = 0
    order: int = -1                           # topological order index (-1 = not placed)

    @property
    def ldef(self) -> registry.LayerDef:
        return registry.get(self.key)

    def input_count(self) -> int:
        return self.ldef.input_count(self.params)

    def display_name(self) -> str:
        return self.name or self.ldef.title


@dataclass(frozen=True)
class Edge:
    src: int          # source node id (output socket 0)
    dst: int          # destination node id
    dst_socket: int   # input socket index on destination


class Graph:
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        self.edges: List[Edge] = []
        self._next_id = 1

    # ----------------------------------------------------------------- edits
    def add_node(self, key: str, x: float = 0, y: float = 0,
                 params: Optional[Dict[str, Any]] = None,
                 node_id: Optional[int] = None) -> Node:
        ldef = registry.get(key)
        nid = node_id if node_id is not None else self._next_id
        self._next_id = max(self._next_id, nid + 1)
        p = ldef.defaults()
        if params:
            p.update(params)
        node = Node(id=nid, key=key, params=p, x=x, y=y)
        self.nodes[nid] = node
        return node

    def remove_node(self, node_id: int):
        self.nodes.pop(node_id, None)
        self.edges = [e for e in self.edges if e.src != node_id and e.dst != node_id]

    def edge_into(self, node_id: int, socket: int) -> Optional[Edge]:
        for e in self.edges:
            if e.dst == node_id and e.dst_socket == socket:
                return e
        return None

    def can_connect(self, src: int, dst: int, dst_socket: int) -> Tuple[bool, str]:
        if src not in self.nodes or dst not in self.nodes:
            return False, "node missing"
        if src == dst:
            return False, "cannot connect a node to itself"
        if self.nodes[src].ldef.n_outputs == 0:
            return False, "source has no output"
        if dst_socket >= self.nodes[dst].input_count():
            return False, "no such input socket"
        if self._creates_cycle(src, dst):
            return False, "connection would create a cycle"
        return True, ""

    def connect(self, src: int, dst: int, dst_socket: int) -> Tuple[bool, str]:
        ok, why = self.can_connect(src, dst, dst_socket)
        if not ok:
            return False, why
        existing = self.edge_into(dst, dst_socket)
        if existing:
            self.edges.remove(existing)
        self.edges.append(Edge(src, dst, dst_socket))
        return True, ""

    def disconnect(self, edge: Edge):
        if edge in self.edges:
            self.edges.remove(edge)

    def set_param(self, node_id: int, name: str, value: Any):
        node = self.nodes[node_id]
        node.params[name] = value
        # variable-input nodes: drop edges into sockets that no longer exist
        n_in = node.input_count()
        self.edges = [e for e in self.edges
                      if not (e.dst == node_id and e.dst_socket >= n_in)]

    def _creates_cycle(self, src: int, dst: int) -> bool:
        """True if adding dst <- src creates a cycle (i.e. src is reachable from dst)."""
        stack, seen = [dst], set()
        succ: Dict[int, List[int]] = {}
        for e in self.edges:
            succ.setdefault(e.src, []).append(e.dst)
        while stack:
            n = stack.pop()
            if n == src:
                return True
            if n in seen:
                continue
            seen.add(n)
            stack.extend(succ.get(n, []))
        return False

    # ----------------------------------------------------------- propagation
    def topo_order(self) -> List[int]:
        indeg = {nid: 0 for nid in self.nodes}
        succ: Dict[int, List[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            indeg[e.dst] += 1
            succ[e.src].append(e.dst)
        ready = sorted([n for n, d in indeg.items() if d == 0])
        order: List[int] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for m in succ[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
            ready.sort()
        return order  # nodes in cycles (shouldn't exist) are simply omitted

    def recompute(self) -> List[str]:
        """Propagate shapes through the DAG. Returns a list of human-readable issues."""
        issues: List[str] = []
        order = self.topo_order()
        for i, nid in enumerate(order):
            self.nodes[nid].order = i
        for nid, node in self.nodes.items():
            node.in_shapes = [None] * node.input_count()
            node.out_shape = None
            node.error = None
            node.param_count = 0
            if nid not in order:
                node.error = "part of a cycle"
        for nid in order:
            node = self.nodes[nid]
            ldef = node.ldef
            n_in = node.input_count()
            for s in range(n_in):
                e = self.edge_into(nid, s)
                if e is None:
                    node.error = f"input {s + 1} not connected"
                    continue
                src = self.nodes[e.src]
                if src.error:
                    node.error = f"input {s + 1} comes from a failing node"
                elif src.out_shape is None:
                    node.error = f"input {s + 1} has no shape"
                else:
                    node.in_shapes[s] = src.out_shape
            if node.error:
                issues.append(f"{node.display_name()} (#{nid}): {node.error}")
                continue
            try:
                node.out_shape = ldef.shape_fn(node.in_shapes, node.params)
                if ldef.count_fn:
                    node.param_count = int(ldef.count_fn(node.in_shapes, node.params))
            except ShapeError as ex:
                node.error = str(ex)
                issues.append(f"{node.display_name()} (#{nid}): {ex}")
            except Exception as ex:  # defensive: bad param values etc.
                node.error = f"{type(ex).__name__}: {ex}"
                issues.append(f"{node.display_name()} (#{nid}): {node.error}")
        return issues

    # ------------------------------------------------------------- analysis
    def inputs(self) -> List[Node]:
        return [n for n in self.nodes.values() if n.key == "Input"]

    def outputs(self) -> List[Node]:
        return [n for n in self.nodes.values() if n.key == "Output"]

    def ancestors_of(self, node_ids: List[int]) -> List[int]:
        pred: Dict[int, List[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            pred[e.dst].append(e.src)
        seen = set()
        stack = list(node_ids)
        while stack:
            n = stack.pop()
            if n in seen or n not in self.nodes:
                continue
            seen.add(n)
            stack.extend(pred[n])
        return [nid for nid in self.topo_order() if nid in seen]

    def total_params(self) -> int:
        return sum(n.param_count for n in self.nodes.values())

    def execution_rows(self) -> List[Node]:
        """Nodes in topological order, for the tensor-flow table."""
        return [self.nodes[nid] for nid in self.topo_order()]

    # -------------------------------------------------------------- (de)ser
    def to_dict(self) -> dict:
        return {
            "format": "mms-graph",
            "version": 1,
            "nodes": [{"id": n.id, "key": n.key, "params": n.params,
                       "x": n.x, "y": n.y, "name": n.name}
                      for n in self.nodes.values()],
            "edges": [{"src": e.src, "dst": e.dst, "dst_socket": e.dst_socket}
                      for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        g = cls()
        for nd in data.get("nodes", []):
            node = g.add_node(nd["key"], nd.get("x", 0), nd.get("y", 0),
                              params=nd.get("params", {}), node_id=int(nd["id"]))
            node.name = nd.get("name", "")
        for ed in data.get("edges", []):
            g.edges.append(Edge(int(ed["src"]), int(ed["dst"]),
                                int(ed.get("dst_socket", 0))))
        g.recompute()
        return g

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Graph":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def shape_str(node: Node) -> str:
    if node.error:
        return "⚠ " + node.error
    return fmt_shape(node.out_shape)
