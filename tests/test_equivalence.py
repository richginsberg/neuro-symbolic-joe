"""Incremental == full recompute, and determinism, under random edits."""
import copy
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from hpu import HPU
from hpu.scale import replicate

ROOT = Path(__file__).resolve().parent.parent


def random_edit(rng, hpu):
    """Pick an edit from the current state. Returned as a function so both modes get the same one."""
    s = hpu.store
    pick = lambda t: rng.choice(s.ids(t))
    day = lambda: f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    kind = rng.randrange(17)
    o, a, b = pick("Objective"), pick("Action"), pick("Action")
    if kind == 0:
        v = rng.choice(["2x", "0.5x", "+10%", "-10%"]); return lambda h: h.edit_objective(o, target_value=v)
    if kind == 1:
        d = day(); return lambda h: h.edit_objective(o, deadline=d)
    if kind == 2:
        v = rng.choice(["active", "paused", "cancelled"]); return lambda h: h.edit_objective(o, status=v)
    if kind == 3:
        v = rng.randint(1, 5); return lambda h: h.edit_objective(o, priority=v)
    if kind == 4:
        lo, hi = sorted([day(), day()]); return lambda h: h.edit(a, start_date=lo, due_date=hi)
    if kind == 5:
        v = rng.choice(["planned", "done", "in_progress", "invalidated"]); return lambda h: h.edit(a, status=v)
    if kind == 6:
        return lambda h: h.remove_action(a)
    if kind == 7:
        k = rng.choice(["finish_to_start", "requires", "supports"]); return lambda h: h.link_dependency(a, b, k)
    if kind == 8:
        links = [(x, y) for x in s.ids("Action") for y, _ in s.out(x, "depends_on")]
        x, y = rng.choice(links or [(a, b)]); return lambda h: h.unlink_dependency(x, y)
    if kind == 9:
        r, v = pick("Resource"), rng.choice(["0.5x", "2x"]); return lambda h: h.set_resource(r, capacity=v)
    if kind == 10:
        x, v = pick("Assumption"), rng.random() < .5; return lambda h: h.edit(x, holds=v)
    if kind == 11:
        m, d = rng.choice(["arr", "uptime", "gross_churn"]), day(); return lambda h: h.add_objective("New goal", m, "10", d)
    if kind == 12:
        p, r = pick("Plan"), pick("Resource"); lo, hi = sorted([day(), day()])
        return lambda h: h.add_action("New work", p, lo, hi, supports={o: 5}, consumes={r: 2}, depends_on=[b])
    if kind == 13:
        c, v = pick("Constraint"), rng.choice(["hard", "soft"]); return lambda h: h.edit(c, severity=v)
    if kind == 14:
        c, v = pick("Constraint"), rng.choice(["usage(R1) <= 600000", "usage(R1) >= 700000", "finish(A1) < start(A2)"])
        return lambda h: h.edit(c, expression=v)
    if kind == 15:
        d = day(); return lambda h: h.set_date(d)
    log = s.log
    c = rng.choice(log)["id"] if log else "CH0001"
    return lambda h: h.rollback(c)


def attempt(edit, hpu):
    try:
        return edit(hpu).semantic()
    except ValueError as err:
        return f"rejected: {err}"


@pytest.mark.parametrize("seed", range(12))
def test_incremental_equals_full_recompute(doc, seed):
    rng = random.Random(seed)
    fast, slow = HPU.from_document(doc), HPU.from_document(doc, mode="full")
    applied = 0
    for _ in range(50):
        edit = random_edit(rng, fast)
        a, b = attempt(edit, fast), attempt(edit, slow)
        assert a == b
        applied += isinstance(a, dict)
        assert fast.store.hashes == slow.store.hashes
        assert fast.store.versions == slow.store.versions
    assert applied > 25
    assert fast.store.to_document() == slow.store.to_document() and fast.verify()


def test_incremental_does_less_work(doc):
    big = replicate(doc, 10)
    reports = {}
    for mode in ("incremental", "full"):
        hpu = HPU.from_document(big, mode=mode)
        assert not hpu.status().findings
        reports[mode] = hpu.edit_objective("O3.4", target_value="2x", deadline="2027-06-30")
    fast, slow = reports["incremental"], reports["full"]
    assert fast.semantic() == slow.semantic()
    print("\n", fast.locality, "\n", slow.locality)
    assert fast.locality["nodes_evaluated"] <= 10 and slow.locality["nodes_evaluated"] == 681
    assert fast.locality["chunks_rewritten"] == 1


def test_insertion_order_does_not_matter(doc):
    shuffled = copy.deepcopy(doc)
    random.Random(1).shuffle(shuffled["nodes"])
    random.Random(2).shuffle(shuffled["edges"])
    runs = []
    for d in (doc, shuffled):
        hpu = HPU.from_document(d)
        runs.append([hpu.remove_action("A1").semantic(), hpu.set_resource("R2", capacity=5).semantic(),
                     hpu.store.hashes, [p.__dict__ for p in hpu.propose()]])
    assert runs[0] == runs[1]


def test_output_does_not_depend_on_hash_seed():
    code = ("import json; from hpu import HPU; h = HPU.load('data/seed_plan.json');"
            "h.set_resource('R2', capacity=5); r = h.remove_action('A1');"
            "print(json.dumps(r.semantic()), [p.title for p in h.propose()])")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True,
                           env={**os.environ, "PYTHONHASHSEED": str(s)}).stdout for s in (0, 1, 2)}
    assert len(outs) == 1
