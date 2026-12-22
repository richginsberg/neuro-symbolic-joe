"""Chunked, versioned graph store with a delta log.

The graph is a NetworkX MultiDiGraph keyed by edge type. Three things happen on each edit:
  * the ops apply atomically (any validation error restores the graph);
  * the *fact keys* that changed are collected, for the impact engine to look up;
  * before/after snapshots of only the touched elements are recorded, for rollback.

Fact keys:  ("f", node, field)  ("o", src, etype)  ("i", dst, etype)  ("t", type)  ("m", name)
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from . import expr
from .ontology import (EDGE_TYPES, ID_PREFIX, NODE_TYPES, OntologyError, schema, validate_edge,
                       validate_node)

CORE, CROSS = "shared:core", "shared:cross"
EdgeKey = tuple[str, str, str]  # (source, edge type, target)
OP_KINDS = ("add_node", "set", "retire", "add_edge", "set_edge", "remove_edge", "set_meta")


class StoreError(ValueError):
    pass


@dataclass
class Op:
    """One primitive typed graph edit: the instruction set of the target machine."""
    op: str
    id: str = ""            # node id, or source id for edges, or key for set_meta
    type: str = ""          # node type, or edge type
    dst: str = ""
    values: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        vals = ", ".join(f"{k}={v}" for k, v in self.values.items())
        if "edge" in self.op:
            return f"{self.op} {self.id} -{self.type}-> {self.dst}" + (f" ({vals})" if vals else "")
        return " ".join(x for x in (self.op, self.type, self.id, f"({vals})" if vals else "") if x)


@dataclass
class Change:
    """A compiled edit: what the front-end emits and the HPU executes."""
    summary: str
    ops: list[Op]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _edge_str(key: EdgeKey) -> str:
    return "|".join(key)


class Store:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.meta: dict[str, Any] = {}
        self.derived: dict[str, list[dict]] = {}      # node id -> findings; owned by the engine
        self.members: dict[str, set[str]] = {}        # chunk -> node ids
        self.versions: dict[str, int] = {}
        self.hashes: dict[str, str] = {}
        self.log: list[dict[str, Any]] = []
        self.quarantine: list[dict[str, Any]] = []
        self.unsaved: set[str] = set()                # chunks not yet flushed to SQLite
        self.last_rewritten: list[str] = []
        self._touched: dict[str, Any] | None = None
        self._saved_head = 0

    # ---- reads -----------------------------------------------------------------------
    def __contains__(self, node_id: str) -> bool:
        return node_id in self.g

    def node(self, node_id: str) -> dict[str, Any]:
        if node_id not in self.g:
            raise StoreError(f"unknown element {node_id!r}")
        return self.g.nodes[node_id]

    def ids(self, node_type: str | None = None, retired: bool = False) -> list[str]:
        return sorted((n for n, d in self.g.nodes(data=True)
                       if (node_type is None or d["type"] == node_type)
                       and (retired or not d["retired"])), key=natural)

    def edge(self, src: str, etype: str, dst: str) -> dict[str, Any] | None:
        return self.g.get_edge_data(src, dst, etype)

    def out(self, src: str, etype: str) -> list[tuple[str, dict]]:
        if src not in self.g:
            return []
        return sorted(((v, d) for _, v, k, d in self.g.out_edges(src, keys=True, data=True)
                       if k == etype), key=lambda e: natural(e[0]))

    def inn(self, dst: str, etype: str) -> list[tuple[str, dict]]:
        if dst not in self.g:
            return []
        return sorted(((u, d) for u, _, k, d in self.g.in_edges(dst, keys=True, data=True)
                       if k == etype), key=lambda e: natural(e[0]))

    def next_id(self, node_type: str, taken: Iterable[str] = ()) -> str:
        """Next free id, e.g. O8. Skips ids used in the log so history stays unambiguous."""
        prefix = ID_PREFIX[node_type]
        used = set(self.g.nodes) | set(taken)
        for entry in self.log:
            used |= set(entry["after"]["nodes"])
        nums = [int(i[len(prefix):]) for i in used
                if i.startswith(prefix) and i[len(prefix):].isdigit()]
        return f"{prefix}{max(nums, default=0) + 1}"

    # ---- raw writes (record touched elements and changed fact keys) ---------------------
    def _touch_node(self, node_id: str) -> None:
        t = self._touched
        if t is not None and node_id not in t["nodes"]:
            t["nodes"][node_id] = (copy.deepcopy(dict(self.g.nodes[node_id]))
                                   if node_id in self.g else None)

    def _put_node(self, node_id: str, data: dict[str, Any] | None) -> None:
        """Create, replace or (data=None) delete a node."""
        self._touch_node(node_id)
        old = dict(self.g.nodes[node_id]) if node_id in self.g else None
        keys, chunks = self._touched["keys"], self._touched["chunks"]
        for d in (old, data):
            if d:
                chunks.add(d["chunk"])
        if old is None or data is None:
            keys.add(("t", (old or data)["type"]))
            keys.update(("f", node_id, f) for f in [*(old or data)["fields"], "retired"])
        else:
            keys.update(("f", node_id, f) for f in data["fields"]
                        if data["fields"][f] != old["fields"].get(f))
            if old["retired"] != data["retired"]:
                keys |= {("f", node_id, "retired"), ("t", data["type"])}
        if old:
            self.members[old["chunk"]].discard(node_id)
        if data is None:
            self.g.remove_node(node_id)
        else:
            self.g.add_node(node_id, **copy.deepcopy(data))
            self.members.setdefault(data["chunk"], set()).add(node_id)

    def _put_edge(self, key: EdgeKey, attrs: dict[str, Any] | None) -> None:
        src, etype, dst = key
        old = self.edge(src, etype, dst)
        edges = self._touched["edges"]
        if key not in edges:
            edges[key] = copy.deepcopy(old)
        if old is not None:
            self.g.remove_edge(src, dst, etype)
        if attrs is not None:
            self.g.add_edge(src, dst, etype, **copy.deepcopy(attrs))
        self._touched["keys"] |= {("o", src, etype), ("i", dst, etype)}
        self._touched["chunks"].add(self.node(src)["chunk"])

    def _put_meta(self, name: str, value: Any) -> None:
        self._touched["meta"].setdefault(name, self.meta.get(name))
        if value is None:
            self.meta.pop(name, None)
        else:
            self.meta[name] = value
        self._touched["keys"].add(("m", name))

    # ---- op execution -------------------------------------------------------------------
    def _check_refs(self, node_id: str, exprs: Iterable[str]) -> None:
        for text in exprs:
            for ref, want in expr.parse(text).refs:
                have = self.g.nodes[ref]["type"] if ref in self.g else None
                if have != want:
                    raise OntologyError(f"{node_id}: {text!r} needs {ref} to be a {want}, "
                                        + (f"but it is a {have}" if have else "but it does not exist"))

    def _node_exprs(self, data: dict[str, Any]) -> list[str]:
        f = data["fields"]
        return ([f["expression"]] if data["type"] == "Constraint"
                else f.get("preconditions") or f.get("assumptions") or [])

    def _live(self, node_id: str) -> dict[str, Any]:
        d = self.node(node_id)
        if d["retired"]:
            raise StoreError(f"{node_id} was removed; roll that change back to edit it again")
        return d

    def _check_acyclic(self, src: str, dst: str) -> None:
        """Would src -depends_on-> dst close a loop? Follows existing dependencies from dst."""
        stack, seen = [dst], set()
        while stack:
            n = stack.pop()
            if n == src:
                raise StoreError(f"dependency {src} -> {dst} would create a cycle")
            if n not in seen:
                seen.add(n)
                stack += [v for v, _ in self.out(n, "depends_on")]

    def _validate_edge(self, key: EdgeKey, attrs: dict[str, Any]) -> None:
        src, etype, dst = key
        validate_edge(etype, src, self.node(src)["type"], dst, self.node(dst)["type"], attrs)
        if via := attrs.get("via"):
            if via not in self.g or self.node(via)["type"] != "Dependency":
                raise OntologyError(f"{src} -{etype}-> {dst}: via {via!r} is not a Dependency")
        if etype == "depends_on":
            self._check_acyclic(src, dst)

    def _execute(self, op: Op, homes: dict[str, str]) -> None:
        if op.op not in OP_KINDS:
            raise StoreError(f"unknown op {op.op!r} (known: {', '.join(OP_KINDS)})")
        if op.op == "add_node":
            if op.id in self.g:
                raise StoreError(f"{op.id} already exists")
            if not op.id or "|" in op.id:
                raise StoreError(f"invalid id {op.id!r}")
            values = validate_node(op.type, op.values, op.id)
            data = {"type": op.type, "fields": values, "retired": False, "chunk": homes[op.id]}
            self._put_node(op.id, data)
        elif op.op == "set":
            d = self._live(op.id)
            values = validate_node(d["type"], {**d["fields"], **op.values}, op.id)
            data = {**d, "fields": values}
            self._check_refs(op.id, self._node_exprs(data))
            self._put_node(op.id, data)
        elif op.op == "retire":
            self._put_node(op.id, {**self._live(op.id), "retired": True})
        elif op.op == "set_meta":
            if op.id != "as_of":
                raise StoreError(f"unknown setting {op.id!r} (known: as_of)")
            value = op.values.get("value")
            validate_node("Action", {"description": "x", "start_date": value, "due_date": value},
                          "as_of")  # reuses the date check
            self._put_meta(op.id, value)
        else:
            key = (op.id, op.type, op.dst)
            old = self.edge(*key)
            if op.op == "remove_edge":
                if old is None:
                    raise StoreError(f"no edge {op.id} -{op.type}-> {op.dst}")
                self._put_edge(key, None)
                return
            self._live(op.id), self._live(op.dst)
            if op.op == "add_edge" and old is not None:
                raise StoreError(f"edge {op.id} -{op.type}-> {op.dst} already exists")
            if op.op == "set_edge" and old is None:
                raise StoreError(f"no edge {op.id} -{op.type}-> {op.dst}")
            attrs = {**(old or {}), **op.values}
            self._validate_edge(key, attrs)
            self._put_edge(key, attrs)

    def _begin(self) -> None:
        self._touched = {"nodes": {}, "edges": {}, "meta": {}, "keys": set(), "chunks": set()}

    def _restore(self, nodes: dict, edges: dict, meta: dict) -> None:
        """Put elements back to given states: edges out first, then nodes, then edges in."""
        for key, attrs in edges.items():
            if attrs is None and self.edge(*key) is not None:
                self._put_edge(key, None)
        for node_id, data in nodes.items():
            if data is not None:
                self._put_node(node_id, data)
        for key, attrs in edges.items():
            if attrs is not None:
                self._put_edge(key, attrs)
        for node_id, data in nodes.items():
            if data is None and node_id in self.g:
                self._put_node(node_id, None)
        for name, value in meta.items():
            self._put_meta(name, value)

    def _abort(self) -> None:
        t = self._touched
        before = (dict(t["nodes"]), dict(t["edges"]), dict(t["meta"]))
        self._restore(*before)
        self._touched = None

    def execute(self, ops: list[Op]) -> dict[str, Any]:
        """Apply ops atomically. Returns {before, after, keys, chunks}; nothing is logged yet."""
        homes = self._place(ops)
        self._begin()
        try:
            for op in ops:
                self._execute(op, homes)
            for op in ops:  # new nodes may refer to each other, so check once all exist
                if op.op == "add_node":
                    self._check_refs(op.id, self._node_exprs(self.node(op.id)))
        except (ValueError, TypeError):
            self._abort()
            raise
        return self._delta()

    def _delta(self) -> dict[str, Any]:
        t, self._touched = self._touched, None
        now_nodes = {n: copy.deepcopy(dict(self.g.nodes[n])) if n in self.g else None
                     for n in t["nodes"]}
        now_edges = {k: copy.deepcopy(self.edge(*k)) for k in t["edges"]}
        pack = lambda nodes, edges, meta: {
            "nodes": nodes, "edges": {_edge_str(k): v for k, v in edges.items()}, "meta": meta}
        return {"before": pack(t["nodes"], t["edges"], t["meta"]),
                "after": pack(now_nodes, now_edges, {m: self.meta.get(m) for m in t["meta"]}),
                "keys": t["keys"], "chunks": t["chunks"]}

    def revert(self, state: dict[str, Any], strict: bool = False) -> dict[str, Any]:
        """Restore a recorded state. With strict, refuse if it no longer fits the graph."""
        edges = {tuple(k.split("|")): v for k, v in state["edges"].items()}
        if strict:
            for node_id, data in state["nodes"].items():
                if data is None and node_id in self.g:
                    extra = [f"{u} -{k}-> {v}" for u, v, k in
                             [*self.g.in_edges(node_id, keys=True), *self.g.out_edges(node_id, keys=True)]
                             if (u, k, v) not in edges]
                    users = [n for n, d in self.g.nodes(data=True) if n != node_id
                             and state["nodes"].get(n, 0) is not None
                             and any(r == node_id for e in self._node_exprs(d)
                                     for r, _ in expr.parse(e).refs)]
                    if extra or users:
                        raise StoreError(f"{node_id} is now used by later changes: "
                                         + ", ".join(sorted(extra) + sorted(users)))
        self._begin()
        try:
            self._restore(state["nodes"], edges, state["meta"])
            for key, attrs in edges.items():
                if attrs is not None:
                    self._validate_edge(key, attrs)
        except (ValueError, KeyError):
            self._abort()
            raise
        return self._delta()

    # ---- chunk placement ------------------------------------------------------------------
    def _place(self, ops: list[Op]) -> dict[str, str]:
        """Choose a home chunk for each new node from the edges added alongside it."""
        new = {op.id: op.type for op in ops if op.op == "add_node"}
        if not new:
            return {}
        links = [(op.id, op.type, op.dst, op.values) for op in ops if op.op == "add_edge"]
        homes: dict[str, str] = {}
        for n, t in new.items():
            if t in ("Intent", "Strategy"):
                homes[n] = CORE
            elif t == "Objective":
                homes[n] = f"obj:{n}"

        def home(n: str) -> str | None:
            return homes.get(n) or (self.g.nodes[n]["chunk"] if n in self.g else None)

        def settle(types: set[str], users) -> None:
            for n in [n for n, t in new.items() if t in types]:
                found = {home(u) for u in users(n)} - {None}
                homes[n] = found.pop() if len(found) == 1 else CROSS

        settle({"Plan"}, lambda n: [s for s, k, d, _ in links if k == "decomposed_into" and d == n])
        settle({"Action"}, lambda n: [s for s, k, d, _ in links if k == "decomposed_into" and d == n])
        settle({"Metric", "Resource", "Assumption"}, lambda n: [s for s, k, d, _ in links if d == n])
        settle({"Constraint"}, lambda n: [s for s, k, d, _ in links if d == n])
        settle({"Dependency"}, lambda n: [x for s, k, d, a in links if a.get("via") == n
                                          for x in (s, d)])
        return homes

    # ---- chunk content ----------------------------------------------------------------------
    def chunk_payload(self, chunk: str) -> dict[str, Any]:
        nodes, edges, derived = {}, {}, {}
        for n in sorted(self.members.get(chunk, ())):
            d = self.g.nodes[n]
            nodes[n] = {"type": d["type"], "fields": d["fields"], "retired": d["retired"]}
            for _, v, k, a in self.g.out_edges(n, keys=True, data=True):
                edges[_edge_str((n, k, v))] = a
            if self.derived.get(n):
                derived[n] = self.derived[n]
        return {"nodes": nodes, "edges": edges, "derived": derived}

    def seal(self, candidates: Iterable[str]) -> list[str]:
        """Re-hash candidate chunks; bump the version of those whose content really changed."""
        rewritten = []
        for chunk in sorted(candidates):
            if not self.members.get(chunk):
                self.members.pop(chunk, None)
                if self.hashes.pop(chunk, None):
                    rewritten.append(chunk)
                continue
            digest = hashlib.sha256(canonical(self.chunk_payload(chunk)).encode()).hexdigest()[:16]
            if digest != self.hashes.get(chunk):
                self.hashes[chunk] = digest
                self.versions[chunk] = self.versions.get(chunk, 0) + 1
                rewritten.append(chunk)
        self.unsaved |= set(rewritten)
        self.last_rewritten = rewritten
        return rewritten

    # ---- log --------------------------------------------------------------------------------
    def append_log(self, kind: str, summary: str, ops: list[Op], delta: dict, chunks: list[str],
                   timestamp: str, reverts: str | None = None) -> dict[str, Any]:
        entry = {"id": f"CH{len(self.log) + 1:04d}", "kind": kind, "summary": summary,
                 "ops": [asdict(o) for o in ops], "before": delta["before"],
                 "after": delta["after"], "chunks": chunks, "timestamp": timestamp,
                 "reverts": reverts}
        self.log.append(entry)
        return entry

    # ---- persistence --------------------------------------------------------------------------
    def load_document(self, doc: dict[str, Any], quarantine: bool = False) -> None:
        """Fill an empty store from {meta, nodes, edges}. Bad elements raise, or with
        `quarantine` are set aside in `self.quarantine` along with the reason."""
        problems: list[dict[str, Any]] = []
        if not isinstance(doc, dict) or not isinstance(doc.get("nodes"), list):
            raise StoreError("plan document needs a 'nodes' list")
        node_ops, seen = [], set()
        for raw in doc["nodes"]:
            try:
                values = {k: v for k, v in raw.items() if k not in ("id", "node", "retired")}
                op = Op("add_node", raw["id"], raw["node"], values=values)
                validate_node(op.type, op.values, op.id)
                if op.id in seen:
                    raise StoreError(f"{op.id}: duplicate id")
                seen.add(op.id)
                node_ops.append(op)
            except (ValueError, KeyError, AttributeError, TypeError) as err:
                problems.append({"element": raw, "reason": str(err) or repr(err)})
        types = {op.id: op.type for op in node_ops}
        edge_ops = []
        for raw in doc.get("edges", []):
            try:
                src, etype, dst, *rest = raw
                attrs = rest[0] if rest else {}
                for end in (src, dst):
                    if end not in types:
                        raise StoreError(f"{src} -{etype}-> {dst}: unknown element {end}")
                validate_edge(etype, src, types[src], dst, types[dst], attrs)
                edge_ops.append(Op("add_edge", src, etype, dst, attrs))
            except (ValueError, TypeError) as err:
                problems.append({"element": raw, "reason": str(err)})
        if problems and not quarantine:
            raise OntologyError([p["reason"] for p in problems])
        homes = self._place(node_ops + edge_ops)
        self._begin()
        self._put_meta("as_of", (doc.get("meta") or {}).get("as_of"))
        for op in node_ops:
            self._execute(op, homes)
        # Expression references are checked once every node exists; dropping one bad node can
        # break another's references, so repeat until stable.
        while True:
            bad = []
            for op in node_ops:
                if op.id in self.g:
                    try:
                        self._check_refs(op.id, self._node_exprs(self.node(op.id)))
                    except OntologyError as err:
                        bad.append((op, str(err)))
            if not bad:
                break
            if not quarantine:
                self.__init__()
                raise OntologyError([reason for _, reason in bad])
            for op, reason in bad:
                problems.append({"element": asdict(op), "reason": reason})
                self._put_node(op.id, None)
        for op in edge_ops:
            try:
                self._execute(op, homes)
            except ValueError as err:
                if not quarantine:
                    self.__init__()
                    raise
                problems.append({"element": asdict(op), "reason": str(err)})
        for raw in doc["nodes"]:
            if isinstance(raw, dict) and raw.get("retired") and raw.get("id") in self.g:
                self._put_node(raw["id"], {**self.node(raw["id"]), "retired": True})
        self._touched = None
        self.quarantine = problems

    def to_document(self) -> dict[str, Any]:
        nodes = []
        for n in self.ids(retired=True):
            d = self.g.nodes[n]
            nodes.append({"id": n, "node": d["type"], **d["fields"],
                          **({"retired": True} if d["retired"] else {})})
        edges = [[u, k, v, d] if d else [u, k, v] for u, v, k, d in
                 sorted(self.g.edges(keys=True, data=True),
                        key=lambda e: (natural(e[0]), e[2], natural(e[1])))]
        return {"meta": dict(self.meta), "nodes": nodes, "edges": edges}

    def save_db(self, path: str | Path, extra: dict[str, Any] | None = None) -> list[str]:
        """Write only unsaved chunks and new log entries, in one transaction."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path)
        try:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")
            con.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, version INT, hash TEXT, payload TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS log(seq INTEGER PRIMARY KEY, entry TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT)")
            head = con.execute("SELECT COALESCE(MAX(seq), 0) FROM log").fetchone()[0]
            if head != self._saved_head:
                raise StoreError(f"{path} was changed by another process; reload and retry")
            written = sorted(self.unsaved)
            for c in written:
                if c in self.hashes:
                    con.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?)",
                                (c, self.versions[c], self.hashes[c], canonical(self.chunk_payload(c))))
                else:
                    con.execute("DELETE FROM chunks WHERE id=?", (c,))
            for seq, entry in enumerate(self.log[head:], head + 1):
                con.execute("INSERT INTO log VALUES(?,?)", (seq, canonical(entry)))
            for k, v in {"meta": self.meta, "versions": self.versions, **(extra or {})}.items():
                con.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (k, canonical(v)))
            con.execute("COMMIT")
        finally:
            con.close()  # an open transaction is rolled back
        self.unsaved.clear()
        self._saved_head = len(self.log)
        return written

    def load_db(self, path: str | Path) -> dict[str, Any]:
        """Load a database written by save_db; returns the kv table for the caller."""
        con = sqlite3.connect(path)
        try:
            rows = con.execute("SELECT id, version, hash, payload FROM chunks ORDER BY id").fetchall()
            log = con.execute("SELECT entry FROM log ORDER BY seq").fetchall()
            kv = {k: json.loads(v) for k, v in con.execute("SELECT k, v FROM kv")}
        except sqlite3.DatabaseError as err:
            raise StoreError(f"{path} is not an HPU database: {err}") from None
        finally:
            con.close()
        edges: dict[str, dict] = {}
        for chunk, _, digest, payload in rows:
            if hashlib.sha256(payload.encode()).hexdigest()[:16] != digest:
                raise StoreError(f"chunk {chunk} is corrupt (hash mismatch)")
            data = json.loads(payload)
            for n, d in data["nodes"].items():
                self.g.add_node(n, **d, chunk=chunk)
                self.members.setdefault(chunk, set()).add(n)
            edges.update(data["edges"])
            self.derived.update(data["derived"])
            self.hashes[chunk] = digest
        for key, attrs in edges.items():
            src, etype, dst = key.split("|")
            self.g.add_edge(src, dst, etype, **attrs)
        self.meta, self.versions = kv.get("meta", {}), kv.get("versions", {})
        self.log = [json.loads(e) for (e,) in log]
        self._saved_head = len(self.log)
        return kv


def natural(node_id: str) -> tuple:
    """Sort key putting A2 before A10."""
    head = node_id.rstrip("0123456789")
    tail = node_id[len(head):]
    return (head, int(tail) if tail else -1, node_id)
