"""The HPU facade: compile, execute, propagate, report. This is the public Python API."""
from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import compiler
from .heuristics import (Context, HeuristicProposer, LLMCompiler, Proposal, TemplateProposer,
                         Verdict, detach, suggest)
from .impact import Engine, ImpactReport, build_findings, problem_keys
from .store import Change, Op, Store, StoreError, natural


class Rejected(ValueError):
    """The verifier refused a proposal. `verdict` holds the reasons."""

    def __init__(self, verdict: Verdict):
        self.verdict = verdict
        super().__init__("proposal rejected: " + "; ".join(verdict.reasons))


class HPU:
    """mode='incremental' re-evaluates only affected nodes; mode='full' is the baseline."""

    def __init__(self, store: Store | None = None, mode: str = "incremental"):
        if mode not in ("incremental", "full"):
            raise ValueError(f"unknown mode {mode!r}")
        self.store = store or Store()
        self.engine = Engine(self.store)
        self.mode = mode
        self.db: Path | None = None
        self.proposals: list[Proposal] = []
        self._proposals_head = -1
        self.engine.run(full=True)
        self._seal_all()

    # ---- load and save --------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, mode: str = "incremental", quarantine: bool = False) -> "HPU":
        """Load .json, .yaml/.yml, or an HPU SQLite database (any other suffix)."""
        path, store = Path(path), Store()
        if not path.exists():
            raise StoreError(f"{path} does not exist")
        if path.suffix in (".json", ".yaml", ".yml"):
            return cls.from_document(_read(path), mode, quarantine)
        kv = store.load_db(path)
        hpu = cls(store, mode)
        hpu.db = path
        saved = kv.get("proposals") or {"head": -1, "items": []}
        hpu.proposals = [Proposal(**p) for p in saved["items"]]
        hpu._proposals_head = saved["head"]
        return hpu

    @classmethod
    def from_document(cls, doc: dict[str, Any], mode: str = "incremental",
                      quarantine: bool = False) -> "HPU":
        store = Store()
        store.load_document(doc, quarantine)
        return cls(store, mode)

    def save(self, path: str | Path | None = None) -> list[str]:
        """Save to a JSON file, or to SQLite writing only changed chunks. Returns chunks written."""
        path = Path(path) if path else self.db
        if path is None:
            raise StoreError("no database attached; give a path")
        if path.suffix == ".json":
            path.write_text(json.dumps(self.store.to_document(), indent=1, ensure_ascii=False) + "\n")
            return sorted(self.store.hashes)
        if path != self.db:  # a new database needs every chunk
            if path.exists():
                raise StoreError(f"{path} already exists")
            self.store.unsaved = set(self.store.hashes)
            self.store._saved_head = 0
        extra = {"proposals": {"head": self._proposals_head, "items": [asdict(p) for p in self.proposals]}}
        written = self.store.save_db(path, extra)
        self.db = path
        return written

    def _seal_all(self) -> None:
        self.store.seal(self.store.members)

    # ---- execution ------------------------------------------------------------------------------
    def apply(self, change: Change, kind: str = "edit") -> ImpactReport:
        """Execute a typed change, propagate it, log it, and report."""
        started = time.perf_counter()
        delta = self.store.execute(change.ops)
        return self._commit(change, delta, kind, started)

    def _commit(self, change: Change, delta: dict, kind: str, started: float,
                reverts: str | None = None) -> ImpactReport:
        store, full = self.store, self.mode == "full"
        try:
            result = self.engine.run(delta["keys"], full=full)
        except Exception:  # a faulty rule must not leave a half-applied change behind
            store.revert(delta["before"])
            self.engine.run(full=True)
            raise
        after = {n: store.derived.get(n, []) for n in result["before"]}
        dirty = set(delta["chunks"]) | {store.node(n)["chunk"] for n in after if n in store}
        rewritten = store.seal(store.members if full else dirty)
        if full:  # a chunk emptied by the change is no longer a member
            rewritten = sorted(set(rewritten) | set(store.seal(dirty)))
            store.last_rewritten = rewritten
        elapsed = (time.perf_counter() - started) * 1000
        entry = store.append_log(kind, change.summary, change.ops, delta, rewritten,
                                 dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), reverts)
        was, now = problem_levels(result["before"]), problem_levels(after)
        locality = {"mode": self.mode, "chunks_rewritten": len(rewritten),
                    "chunks_total": len(store.hashes), "chunk_ids": rewritten,
                    "nodes_written": len(delta["after"]["nodes"]),
                    "nodes_evaluated": len(result["evaluated"]), "rule_passes": result["runs"],
                    "nodes_total": store.g.number_of_nodes(), "elapsed_ms": elapsed}
        return self._report(entry["id"], change, sorted(now - was, key=_label_key),
                            sorted(was - now, key=_label_key), locality)

    def _report(self, change_id: str, change: Change, new: list[str], resolved: list[str],
                locality: dict | None = None) -> ImpactReport:
        findings = build_findings(self.store, self.store.derived)
        names = {n: compiler.title(self.store, n) for n in self.store.derived}
        return ImpactReport(change_id, change.summary, [str(o) for o in change.ops], change.notes,
                            findings, new, resolved, names, suggest(findings), locality or {})

    def status(self) -> ImpactReport:
        """Everything flagged right now, without making a change."""
        return self._report("(current state)", Change("no change", []), [], [])

    def preview(self, change: Change) -> Verdict:
        """Critic: what would this change do? Executes it, looks, and undoes it."""
        was = problem_keys(self.store.derived)
        try:
            delta = self.store.execute(change.ops)
        except (ValueError, TypeError) as err:
            return Verdict(False, [f"not a valid edit: {err}"])
        try:
            self.engine.run(delta["keys"])
            now = problem_keys(self.store.derived)
            fresh = sorted((k for k in now - was if k[1] != "stale"), key=lambda k: natural(k[0]))
            stale = sorted((k for k in now - was if k[1] == "stale"), key=lambda k: natural(k[0]))
            reasons = [f"{n} becomes {level}: "
                       + next(f["message"] for f in self.store.derived[n] if f["level"] == level)
                       for n, level in fresh]
        finally:
            undo = self.store.revert(delta["before"])
            self.engine.run(undo["keys"])
        gone = sorted(was - now, key=lambda k: natural(k[0]))
        return Verdict(not fresh, reasons, [f"{n}:{lv}" for n, lv in gone], [f"{n}:{lv}" for n, lv in fresh],
                       [f"{n}:{lv}" for n, lv in stale])

    # ---- typed edits --------------------------------------------------------------------------------
    def edit(self, element: str, **changes) -> ImpactReport:
        """Edit fields of any element, e.g. edit("H1", holds=False)."""
        return self.apply(compiler.compile_edit(self.store, element, changes))

    def edit_objective(self, id: str, **changes) -> ImpactReport:
        return self.apply(compiler.compile_edit(self.store, id, changes, "Objective"))

    def add_objective(self, statement: str, metric: str, target: Any, deadline: str, **options) -> ImpactReport:
        """Options: strategy, priority, basis ('absolute' or 'delta')."""
        return self.apply(compiler.compile_add_objective(self.store, statement, metric, target,
                                                         deadline, **options))

    def add_plan(self, objective: str, name: str, owner: str | None = None) -> ImpactReport:
        return self.apply(compiler.compile_add_plan(self.store, objective, name, owner))

    def add_action(self, description: str, plan: str, start: str, due: str, **options) -> ImpactReport:
        """Options: supports={objective: contribution}, consumes={resource: amount}, depends_on, owner."""
        return self.apply(compiler.compile_add_action(self.store, description, plan, start, due, **options))

    def remove_action(self, id: str) -> ImpactReport:
        return self.apply(compiler.compile_retire(self.store, id, "Action"))

    def remove(self, id: str) -> ImpactReport:
        return self.apply(compiler.compile_retire(self.store, id))

    def link_dependency(self, a: str, b: str, kind: str = "finish_to_start", lag: int = 0) -> ImpactReport:
        """Make action `a` depend on action `b`."""
        return self.apply(compiler.compile_link(self.store, a, b, kind, lag))

    def unlink_dependency(self, a: str, b: str) -> ImpactReport:
        return self.apply(Change(f"{a} no longer depends on {b}", compiler.unlink_ops(self.store, a, b)))

    def set_resource(self, id: str | None = None, **fields) -> ImpactReport:
        """Edit a resource, or create one when no id is given."""
        return self.apply(compiler.compile_resource(self.store, id, fields))

    def set_date(self, as_of: str) -> ImpactReport:
        """Move the plan's reference date, which decides what is overdue."""
        return self.apply(Change(f"as of {as_of}", [Op("set_meta", "as_of", values={"value": as_of})]))

    def tell(self, text: str, llm: LLMCompiler | None = None) -> ImpactReport:
        """Natural-language edit, compiled by the built-in grammar or by an LLM."""
        if llm is None:
            return self.apply(compiler.compile_nl(self.store, text))
        elements = {n: {"type": self.store.node(n)["type"], **self.store.node(n)["fields"]}
                    for n in self.store.ids()}
        return self.apply(llm.compile(text, detach(elements), self.preview))

    # ---- history ------------------------------------------------------------------------------------------
    def history(self) -> list[dict[str, Any]]:
        return self.store.log

    def chunks_rewritten(self) -> list[str]:
        """Chunks rewritten by the last change."""
        return list(self.store.last_rewritten)

    def rollback(self, change_id: str) -> ImpactReport:
        """Undo one change. Refused if later changes touched or rely on the same elements.
        The rollback is itself logged, so it can be rolled back too."""
        started = time.perf_counter()
        entry = next((e for e in self.store.log if e["id"].lower() == change_id.lower()), None)
        if entry is None:
            raise StoreError(f"no change {change_id!r} in the history")
        after, store = entry["after"], self.store
        moved = [n for n, d in after["nodes"].items()
                 if (dict(store.g.nodes[n]) if n in store else None) != d]
        moved += [k for k, a in after["edges"].items() if store.edge(*k.split("|")) != a]
        moved += [m for m, v in after["meta"].items() if store.meta.get(m) != v]
        if moved:
            raise StoreError(f"cannot roll back {entry['id']}: changed again since: {', '.join(sorted(moved))}")
        delta = store.revert(entry["before"], strict=True)
        return self._commit(Change(f"roll back {entry['id']} ({entry['summary']})", []), delta,
                            "rollback", started, reverts=entry["id"])

    # ---- heuristics ----------------------------------------------------------------------------------------
    def context(self) -> Context:
        """A detached copy of the flagged elements, their neighbours, and incident edges."""
        g, flagged = self.store.g, [f["subject"] for f in build_findings(self.store, self.store.derived)]
        flagged = list(dict.fromkeys(flagged))
        edges = {}
        for n in flagged:
            for u, v, k, a in [*g.out_edges(n, keys=True, data=True), *g.in_edges(n, keys=True, data=True)]:
                edges[(u, k, v)] = a
        # Whatever depended on a removed action matters as well.
        gone = {v for u, k, v in edges if k == "depends_on" and g.nodes[v]["retired"]}
        for n in gone:
            for u, v, k, a in g.in_edges(n, keys=True, data=True):
                edges[(u, k, v)] = a
        near = sorted({x for u, _, v in edges for x in (u, v)} - set(flagged), key=natural)
        nodes = {n: {**{k: g.nodes[n][k] for k in ("type", "fields", "retired")},
                     "findings": self.store.derived.get(n, [])} for n in [*flagged, *near]}
        ordered = sorted(edges, key=lambda e: (natural(e[0]), e[1], natural(e[2])))
        return Context(detach(self.status().semantic()), detach(nodes),
                       [(u, k, v, detach(edges[(u, k, v)])) for u, k, v in ordered],
                       self.store.next_id, self.preview, self.store.meta.get("as_of"))

    def propose(self, proposer: HeuristicProposer | None = None) -> list[Proposal]:
        """Ask a proposer for repairs. Nothing is applied."""
        self.proposals = (proposer or TemplateProposer()).propose(self.context())
        self._proposals_head = len(self.store.log)
        return self.proposals

    def apply_proposal(self, k: int) -> ImpactReport:
        """Apply proposal number k (from 1) if the verifier still accepts it."""
        if not self.proposals or self._proposals_head != len(self.store.log):
            raise StoreError("no proposals for the current state; run propose first")
        if not 1 <= k <= len(self.proposals):
            raise StoreError(f"proposal must be between 1 and {len(self.proposals)}")
        change = compiler.compile_json(self.proposals[k - 1].change)
        verdict = self.preview(change)
        if not verdict.ok:
            raise Rejected(verdict)
        return self.apply(change, kind="proposal")

    # ---- inspection --------------------------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        s = self.store
        counts = {t: len(s.ids(t)) for t in ("Intent", "Strategy", "Objective", "Plan", "Action", "Constraint",
                                             "Resource", "Metric", "Dependency", "Assumption")}
        objectives = []
        for o in s.ids("Objective"):
            f = s.node(o)["fields"]
            metric = next((s.node(m)["fields"]["name"] for m, _ in s.out(o, "measured_by")), None)
            covered = not any(x["level"] == "uncovered" for x in s.derived.get(o, []))
            objectives.append({"id": o, "statement": f["statement"], "metric": metric,
                               "target": f["target_value"], "basis": f["target_basis"],
                               "deadline": f["deadline"], "status": f["status"], "covered": covered})
        return {"intent": [s.node(i)["fields"]["statement"] for i in s.ids("Intent")],
                "as_of": s.meta.get("as_of"), "counts": counts, "edges": s.g.number_of_edges(),
                "chunks": {c: {"version": s.versions[c], "hash": s.hashes[c], "nodes": len(s.members[c])}
                           for c in sorted(s.hashes)},
                "objectives": objectives, "flagged": len(s.derived)}

    def verify(self) -> bool:
        """Do the maintained findings equal a from-scratch recompute?"""
        maintained = detach(self.store.derived)
        self.engine.run(full=True)
        return maintained == self.store.derived


def problem_levels(findings: dict[str, list[dict]]) -> set[str]:
    return {f"{n}:{f['level']}" for n, fs in findings.items() for f in fs}


def _label_key(label: str) -> tuple:
    n, _, level = label.rpartition(":")
    return natural(n), level


def _read(path: Path) -> dict[str, Any]:
    text = path.read_text()
    try:
        if path.suffix == ".json":
            return json.loads(text)
        try:
            import yaml
        except ImportError:
            raise StoreError("reading YAML needs the optional pyyaml package") from None
        # YAML parses bare dates into date objects; turn them back into ISO text.
        return json.loads(json.dumps(yaml.safe_load(text), default=str))
    except ValueError as err:
        raise StoreError(f"cannot read {path}: {err}") from None
