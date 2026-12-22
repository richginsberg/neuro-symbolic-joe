"""Synthetic large plans: `copies` independent copies of a plan under one intent."""
from __future__ import annotations

import re
from typing import Any


def replicate(doc: dict[str, Any], copies: int) -> dict[str, Any]:
    ids = {n["id"] for n in doc["nodes"]}
    shared = {n["id"] for n in doc["nodes"] if n["node"] == "Intent"}
    nodes, edges = [n for n in doc["nodes"] if n["id"] in shared], []
    for k in range(copies):
        name = lambda i: i if i in shared else f"{i}.{k}"
        fix = lambda text: re.sub(r"\((\w+)\)", lambda m: f"({name(m[1])})" if m[1] in ids else m[0], text)
        for n in doc["nodes"]:
            if n["id"] in shared:
                continue
            n = {**n, "id": name(n["id"])}
            if "expression" in n:
                n["expression"] = fix(n["expression"])
            if "preconditions" in n:
                n["preconditions"] = [fix(t) for t in n["preconditions"]]
            nodes.append(n)
        for src, etype, dst, *rest in doc["edges"]:
            attrs = dict(rest[0]) if rest else {}
            if "via" in attrs:
                attrs["via"] = name(attrs["via"])
            edges.append([name(src), etype, name(dst), attrs])
    return {"meta": doc["meta"], "nodes": nodes, "edges": edges}
