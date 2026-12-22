"""Impact engine: incremental forward chaining to a fixpoint, and the ImpactReport."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Iterable

from .rules import HARD, RANK, Reader, evaluate
from .store import Store, natural

COMMITMENTS = ("Action", "Plan")


class Engine:
    """Keeps `store.derived` equal to the fixpoint of the rules.

    `readers` is the reverse dependency index: fact key -> nodes whose last evaluation read it.
    """

    def __init__(self, store: Store):
        self.store = store
        self.readers: dict[tuple, set[str]] = {}
        self.reads: dict[str, set[tuple]] = {}

    def _record(self, node: str, reads: set[tuple]) -> None:
        old = self.reads.get(node, set())
        for key in old - reads:
            self.readers[key].discard(node)
            if not self.readers[key]:
                del self.readers[key]
        for key in reads - old:
            self.readers.setdefault(key, set()).add(node)
        if reads:
            self.reads[node] = reads
        else:
            self.reads.pop(node, None)

    def run(self, keys: Iterable[tuple] = (), full: bool = False) -> dict[str, Any]:
        """Re-evaluate the readers of `keys` (or, with full, every node from nothing) until
        no finding changes. Returns the nodes evaluated and the previous findings of those
        whose findings changed."""
        g, derived = self.store.g, self.store.derived
        before: dict[str, list[dict]] = {}
        if full:
            before = {n: f for n, f in derived.items()}
            derived.clear()
            self.readers.clear()
            self.reads.clear()
        queue: list[tuple] = []
        queued: set[str] = set()
        evaluated: set[str] = set()
        runs = 0

        def push(n: str) -> None:
            if n not in queued:
                queued.add(n)
                rank = RANK[g.nodes[n]["type"]] if n in g else -1
                heapq.heappush(queue, (rank, natural(n), n))

        if full:
            for n in g:
                push(n)
        else:
            for key in keys:
                for n in self.readers.get(key, ()):
                    push(n)
                if key[0] == "f":
                    push(key[1])  # covers new nodes, which nothing has read yet
        while queue:
            n = heapq.heappop(queue)[2]
            queued.discard(n)
            if n in g:
                reader = Reader(self.store, derived)
                result = evaluate(reader, n, g.nodes[n]["type"])
                self._record(n, reader.reads)
                evaluated.add(n)
                runs += 1
            else:
                result = []
                self._record(n, set())
            old = derived.get(n, [])
            if result != old:
                if not full:
                    before.setdefault(n, old)
                if result:
                    derived[n] = result
                else:
                    derived.pop(n, None)
                for reader_id in self.readers.get(("d", n), ()):
                    push(reader_id)
        # Keep only real differences, so both modes return the same thing.
        touched = set(before) | (set(derived) if full else set())
        before = {n: before.get(n, []) for n in touched if before.get(n, []) != derived.get(n, [])}
        return {"evaluated": evaluated, "runs": runs, "before": before}


def problem_keys(findings: dict[str, list[dict]]) -> set[tuple[str, str]]:
    """(node, level) of every hard problem or stale item; used to compare two states."""
    return {(n, f["level"]) for n, fs in findings.items() for f in fs
            if f["level"] in HARD or f["level"] == "stale"}


@dataclass
class ImpactReport:
    change_id: str
    summary: str
    ops: list[str]
    notes: list[str]
    findings: list[dict]                    # everything currently flagged, stable order
    new: list[str]                          # "node:level" that appeared with this change
    resolved: list[str]                     # "node:level" that went away
    names: dict[str, str]
    suggestions: list[str] = field(default_factory=list)
    locality: dict[str, Any] = field(default_factory=dict)

    def _pick(self, *levels: str, types: tuple[str, ...] = ()) -> list[dict]:
        return [f for f in self.findings if f["level"] in levels
                and (not types or f["type"] in types)]

    @property
    def invalid(self) -> list[dict]:
        return self._pick("invalid", types=COMMITMENTS)

    @property
    def stale(self) -> list[dict]:
        return self._pick("stale", types=COMMITMENTS)

    @property
    def uncovered(self) -> list[dict]:
        return self._pick("uncovered")

    @property
    def violations(self) -> list[dict]:
        return self._pick("violated", "violated_soft")

    @property
    def conflicts(self) -> list[dict]:
        return self._pick("conflict")

    @property
    def orphans(self) -> list[dict]:
        return [f for f in self.findings if f["data"].get("orphan")]

    @property
    def warnings(self) -> list[dict]:
        return self._pick("warning")

    def semantic(self) -> dict[str, Any]:
        """Everything except measurements: must be identical however it was computed."""
        return {"change_id": self.change_id, "summary": self.summary, "ops": self.ops,
                "notes": self.notes, "invalid": self.invalid, "stale": self.stale,
                "uncovered": self.uncovered, "constraint_violations": self.violations,
                "conflicts": self.conflicts, "orphaned": self.orphans, "warnings": self.warnings,
                "new": self.new, "resolved": self.resolved, "suggestions": self.suggestions}

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic(), "locality": self.locality}

    def to_text(self, max_trace: int = 6) -> str:
        lines = [f"Impact report {self.change_id}: {self.summary}"]
        lines += [f"  op: {o}" for o in self.ops[:12]]
        if len(self.ops) > 12:
            lines.append(f"  ... and {len(self.ops) - 12} more ops")
        lines += [f"  note: {n}" for n in self.notes]
        fresh = set(self.new)

        def section(title: str, items: list[dict]) -> None:
            if not items:
                return
            by_node: dict[str, list[dict]] = {}
            for f in items:
                by_node.setdefault(f["subject"], []).append(f)
            lines.append(f"\n{title} ({len(by_node)})")
            for node, fs in by_node.items():
                mark = "NEW " if f"{node}:{fs[0]['level']}" in fresh else ""
                lines.append(f"  {mark}{node} {self.names.get(node, '')}".rstrip())
                for f in fs:
                    lines.append(f"    - {f['message']} [{f['rule']}]")
                    for rule, where, text in f["trace"][1:max_trace]:
                        lines.append(f"        because {where}: {text} [{rule}]")
                    if len(f["trace"]) > max_trace:
                        lines.append(f"        ... {len(f['trace']) - max_trace} more steps in JSON")

        section("Uncovered objectives", self.uncovered)
        section("Invalid", self.invalid)
        section("Stale", self.stale)
        section("Constraint and capacity violations", self.violations)
        section("Constraint conflicts", self.conflicts)
        section("Warnings", self.warnings)
        if self.resolved:
            lines.append(f"\nResolved: {', '.join(self.resolved)}")
        if not self.findings:
            lines.append("\nNo problems: every objective is covered and every commitment is valid.")
        if self.suggestions:
            lines.append("\nSuggested next actions")
            lines += [f"  * {s}" for s in self.suggestions]
        if loc := self.locality:
            lines.append(
                f"\nLocality ({loc['mode']}): {loc['chunks_rewritten']} of {loc['chunks_total']} chunks "
                f"rewritten {loc['chunk_ids']}, {loc['nodes_written']} authored nodes written, "
                f"{loc['nodes_evaluated']} of {loc['nodes_total']} nodes re-evaluated, "
                f"{loc['elapsed_ms']:.2f} ms")
        return "\n".join(lines)


def build_findings(store: Store, nodes: Iterable[str]) -> list[dict]:
    """Findings with node types attached, ordered by kind then natural id."""
    order = {"Objective": 0, "Plan": 1, "Action": 2}
    out = []
    for n in sorted(nodes, key=lambda n: (order.get(store.node(n)["type"], 3), natural(n))):
        out += [{**f, "type": store.node(n)["type"]} for f in store.derived[n]]
    return out
