"""Command line for the HPU. State lives in a SQLite file, created with `hpu init`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .api import HPU
from .compiler import CompileError, compile_json
from .heuristics import LLMClient, LLMCompiler, LLMError, LLMProposer
from .rules import RULES
from .store import StoreError

SEED = Path(__file__).resolve().parent.parent / "data" / "seed_plan.json"


def _pairs(items: list[str] | None, what: str = "field=value") -> dict[str, str]:
    out = {}
    for item in items or []:
        key, eq, value = item.partition("=")
        if not eq or not key.strip():
            raise CompileError(f"expected {what}, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=os.environ.get("HPU_DB", ".hpu/plan.db"), help="plan database")
    common.add_argument("--json", action="store_true", help="print JSON")
    p = argparse.ArgumentParser(prog="hpu", description="Heuristic Processing Unit for business plans")
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda name, help: sub.add_parser(name, help=help, parents=[common])

    c = add("init", "create the database from a plan document")
    c.add_argument("--seed", default=str(SEED))
    c.add_argument("--quarantine", action="store_true", help="set bad elements aside instead of failing")
    add("summary", "what is in the plan")
    add("status", "everything currently flagged")
    c = add("change", "edit one element, or describe the edit in words")
    target = c.add_mutually_exclusive_group(required=True)
    target.add_argument("--objective", metavar="ID")
    target.add_argument("--element", metavar="ID", help="any element, e.g. A7, C1, H1")
    target.add_argument("--nl", metavar="TEXT", help="natural language")
    c.add_argument("--set", action="append", metavar="FIELD=VALUE", help="values may be relative: 2x, +10%%")
    c.add_argument("--llm", action="store_true", help="compile --nl with the configured LLM")
    c = add("add-objective", "add an objective")
    c.add_argument("--statement", required=True)
    c.add_argument("--metric", required=True, help="metric id or name")
    c.add_argument("--target", required=True)
    c.add_argument("--deadline", required=True)
    c.add_argument("--strategy")
    c.add_argument("--priority", default="3")
    c.add_argument("--basis", choices=("absolute", "delta"))
    c = add("add-plan", "add a plan to an objective")
    c.add_argument("--objective", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--owner")
    c = add("add-action", "add an action to a plan")
    c.add_argument("--plan", required=True)
    c.add_argument("--description", required=True)
    c.add_argument("--start", required=True)
    c.add_argument("--due", required=True)
    c.add_argument("--owner")
    c.add_argument("--supports", action="append", metavar="OBJECTIVE=CONTRIBUTION")
    c.add_argument("--consumes", action="append", metavar="RESOURCE=AMOUNT")
    c.add_argument("--depends-on", action="append", metavar="ACTION")
    add("remove-action", "remove an action").add_argument("id")
    add("remove", "remove any element").add_argument("id")
    for name, help in (("link", "make action A depend on action B"), ("unlink", "remove that dependency")):
        c = add(name, help)
        c.add_argument("a")
        c.add_argument("b")
        if name == "link":
            c.add_argument("--kind", default="finish_to_start",
                           choices=("finish_to_start", "requires", "supports"))
            c.add_argument("--lag", default="0", help="days")
    add("set-date", "set the date used to decide what is overdue").add_argument("date")
    add("apply", "apply a typed change from a JSON file").add_argument("file")
    c = add("propose", "suggest repairs; nothing is applied without --apply-proposal")
    c.add_argument("--llm", action="store_true", help="use the configured LLM")
    c.add_argument("--apply-proposal", type=int, metavar="K", help="apply number K of the last list")
    add("rollback", "undo a change").add_argument("change_id")
    add("history", "list changes")
    add("rules", "show the rule table")
    add("verify", "compare maintained findings with a full recompute")
    add("export", "write the plan as JSON").add_argument("file")
    return p


def _show_proposals(items) -> str:
    if not items:
        return "No proposals."
    lines = ["Proposals (none applied; use: hpu propose --apply-proposal K)"]
    for k, p in enumerate(items, 1):
        v = p.verdict
        lines.append(f"\n{k}. {p.title}  [{p.source}; {'accepted' if v['ok'] else 'would be rejected'}]")
        lines.append(f"   {p.rationale}")
        lines.append(f"   resolves: {', '.join(v['resolves']) or 'nothing yet'}")
        if v["makes_stale"]:
            lines.append(f"   side effects: {', '.join(v['makes_stale'])}")
        lines += [f"   verifier: {r}" for r in v["reasons"]]
    return "\n".join(lines)


def _summary(s: dict) -> str:
    lines = [f"Intent: {'; '.join(s['intent'])}", f"As of {s['as_of']}",
             "Elements: " + ", ".join(f"{n} {t}" for t, n in s["counts"].items() if n) + f"; {s['edges']} edges"]
    lines.append("\nObjectives")
    for o in s["objectives"]:
        sign = "+" if o["basis"] == "delta" else ""
        lines.append(f"  {o['id']:4} {'covered  ' if o['covered'] else 'UNCOVERED'} {o['deadline']}  "
                     f"{o['statement']} ({o['metric']} {sign}{o['target']:,})")
    lines.append("\nChunks")
    lines += [f"  {c:13} v{d['version']}  {d['hash']}  {d['nodes']} nodes" for c, d in s["chunks"].items()]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    def out(data, text: str) -> None:
        print(json.dumps(data, indent=2, ensure_ascii=False) if args.json else text)

    if args.cmd == "rules":
        out([{"id": r.id, "applies_to": r.node_type, "rule": r.horn} for r in RULES.values()],
            "\n".join(f"{r.id:16} {r.node_type:11} {r.horn}" for r in RULES.values()))
        return 0
    if args.cmd == "init":
        hpu = HPU.load(args.seed, quarantine=args.quarantine)
        hpu.save(args.db)
        s = hpu.summary()
        out({**s, "quarantined": hpu.store.quarantine}, f"Created {args.db}\n\n{_summary(s)}" + "".join(
            f"\nquarantined: {q['reason']}" for q in hpu.store.quarantine))
        return 0
    if not Path(args.db).exists():
        raise StoreError(f"no plan at {args.db}; run 'hpu init' first")
    hpu = HPU.load(args.db)

    if args.cmd == "summary":
        out(s := hpu.summary(), _summary(s))
    elif args.cmd == "history":
        rows = [{k: e[k] for k in ("id", "timestamp", "kind", "summary", "chunks", "reverts")}
                for e in hpu.history()]
        out(rows, "\n".join(f"{r['id']}  {r['timestamp']}  {r['kind']:8}  {r['summary']}  "
                            f"[{', '.join(r['chunks'])}]" for r in rows) or "No changes yet.")
    elif args.cmd == "verify":
        same = hpu.verify()
        out({"equal": same}, "Findings match a full recompute." if same else "MISMATCH with full recompute.")
        return 0 if same else 1
    elif args.cmd == "export":
        hpu.save(Path(args.file).with_suffix(".json"))
        out({"file": args.file}, f"Wrote {Path(args.file).with_suffix('.json')}")
    elif args.cmd == "propose" and args.apply_proposal is None:
        items = hpu.propose(LLMProposer(LLMClient()) if args.llm else None)
        hpu.save()
        out([p.__dict__ for p in items], _show_proposals(items))
    else:
        report = _edit(hpu, args)
        if args.cmd != "status":
            hpu.save()
        out(report.to_dict(), report.to_text())
    return 0


def _edit(hpu: HPU, a: argparse.Namespace):
    if a.cmd == "status":
        return hpu.status()
    if a.cmd == "change":
        if a.nl:
            if a.set:
                raise CompileError("use either --nl or --set, not both")
            return hpu.tell(a.nl, LLMCompiler(LLMClient()) if a.llm else None)
        fields = _pairs(a.set)
        return hpu.edit_objective(a.objective, **fields) if a.objective else hpu.edit(a.element, **fields)
    if a.cmd == "add-objective":
        return hpu.add_objective(a.statement, a.metric, a.target, a.deadline, strategy=a.strategy,
                                 priority=a.priority, basis=a.basis)
    if a.cmd == "add-plan":
        return hpu.add_plan(a.objective, a.name, a.owner)
    if a.cmd == "add-action":
        return hpu.add_action(a.description, a.plan, a.start, a.due, owner=a.owner,
                              supports=_pairs(a.supports, "OBJECTIVE=CONTRIBUTION") or None,
                              consumes=_pairs(a.consumes, "RESOURCE=AMOUNT"), depends_on=a.depends_on)
    if a.cmd == "remove-action":
        return hpu.remove_action(a.id)
    if a.cmd == "remove":
        return hpu.remove(a.id)
    if a.cmd == "link":
        return hpu.link_dependency(a.a, a.b, a.kind, a.lag)
    if a.cmd == "unlink":
        return hpu.unlink_dependency(a.a, a.b)
    if a.cmd == "set-date":
        return hpu.set_date(a.date)
    if a.cmd == "apply":
        return hpu.apply(compile_json(Path(a.file).read_text()))
    if a.cmd == "rollback":
        return hpu.rollback(a.change_id)
    return hpu.apply_proposal(a.apply_proposal)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, LLMError, OSError) as err:  # every rejection in this package is a ValueError
        print(json.dumps({"error": str(err)}) if args.json else f"Rejected: {err}", file=sys.stderr)
        return 2
