"""End-to-end demo: load, summarize, edit, analyse, add, propose, roll back, measure locality."""
from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path

from hpu import HPU
from hpu.scale import replicate

SEED = Path(__file__).parent / "data" / "seed_plan.json"


def banner(text: str) -> None:
    print(f"\n{'=' * 88}\n{text}\n{'=' * 88}")


def measure(doc: dict, objective: str, repeats: int) -> dict[str, dict]:
    """Same edit in both modes. The median is over repeated edit and rollback pairs."""
    results, reports = {}, {}
    for mode in ("incremental", "full"):
        hpu = HPU.from_document(doc, mode=mode)
        times = []
        for _ in range(repeats):
            report = hpu.edit_objective(objective, target_value="2x", deadline="2027-06-30")
            times.append(report.locality["elapsed_ms"])
            reports.setdefault(mode, report.semantic())
            hpu.rollback(report.change_id)
        results[mode] = {**report.locality, "elapsed_ms": statistics.median(times)}
    assert reports["incremental"] == reports["full"], "incremental and full reports differ"
    return results


def main() -> None:
    banner("1. Load and summarize")
    hpu = HPU.load(SEED)
    s = hpu.summary()
    print(f"Intent: {s['intent'][0]}")
    print(", ".join(f"{n} {t}" for t, n in s["counts"].items()), f"and {s['edges']} edges in {len(s['chunks'])} chunks")
    for o in s["objectives"]:
        print(f"  {o['id']} {'covered' if o['covered'] else 'UNCOVERED'}: {o['statement']} by {o['deadline']}")
    assert not hpu.status().findings, "the seed plan should be healthy"
    with tempfile.TemporaryDirectory() as tmp:
        print(f"First save writes {len(hpu.save(Path(tmp) / 'plan.db'))} chunks")
        start = dict(hpu.store.hashes)

        banner("2. Edit one objective, in words: 'Double the Q3 enterprise revenue target and move it up to June'")
        report = hpu.tell("Double the Q3 enterprise revenue target and move it up to June")
        print(report.to_text())
        first = report.change_id
        written = hpu.save()
        print(f"Saved: {len(written)} chunk(s) written to SQLite: {written}")
        assert written == hpu.chunks_rewritten() and len(written) < len(start)
        assert report.locality["nodes_evaluated"] < report.locality["nodes_total"]

        banner("3. Heuristic layer: candidate repairs, each checked by the deterministic core")
        for k, p in enumerate(hpu.propose(), 1):
            v = p.verdict
            print(f"{k}. {p.title}\n   verifier: {'accepted' if v['ok'] else 'rejected'}; "
                  f"resolves {', '.join(v['resolves']) or 'nothing'}")

        banner("4. Add a new objective: it is uncovered at once")
        report = hpu.add_objective("Launch in EU", metric="arr", target="1.5M", deadline="2027-12-31")
        print(report.to_text())
        assert "O8" in [f["subject"] for f in report.uncovered]
        second = report.change_id

        banner("5. Remove an action: consequences run down the dependency chain")
        report = hpu.remove_action("A12")
        print(report.to_text())
        third = report.change_id

        banner("6. Roll everything back")
        for change_id in (third, second, first):
            r = hpu.rollback(change_id)
            print(f"{r.change_id}: {r.summary}; resolved {len(r.resolved)} problems")
        assert hpu.store.hashes == start, "rollback must restore every chunk exactly"
        print("Every chunk hash matches the starting plan.")
        hpu.save()
        print("Audit trail:", ", ".join(f"{e['id']} {e['kind']}" for e in hpu.history()))

    banner("7. Locality: incremental vs. full recompute (same edit, identical reports)")
    doc = json.loads(SEED.read_text())
    print(f"{'plan':>12} {'mode':>12} {'nodes evaluated':>18} {'chunks rewritten':>18} {'median ms':>10}")
    for copies, repeats in ((1, 50), (10, 15), (40, 5)):
        rows = measure(doc if copies == 1 else replicate(doc, copies), "O3" if copies == 1 else "O3.0", repeats)
        for mode, r in rows.items():
            print(f"{r['nodes_total']:>6} nodes {mode:>12} {r['nodes_evaluated']:>9} of {r['nodes_total']:<5}"
                  f" {r['chunks_rewritten']:>9} of {r['chunks_total']:<5} {r['elapsed_ms']:>10.2f}")


if __name__ == "__main__":
    main()
