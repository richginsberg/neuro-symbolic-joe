"""Validation on write, atomicity, chunk locality, rollback, persistence."""
import copy
import sqlite3

import pytest

from hpu import HPU, Change, OntologyError, Op, StoreError


def state(hpu):
    return hpu.store.to_document(), dict(hpu.store.hashes), copy.deepcopy(hpu.store.derived)


@pytest.mark.parametrize("op", [
    Op("add_node", "X1", "Widget", values={}),
    Op("add_node", "O9", "Objective", values={"statement": "no target"}),
    Op("add_node", "A1", "Action", values={"description": "dup", "start_date": "2027-01-01", "due_date": "2027-01-02"}),
    Op("set", "O3", values={"deadline": "June"}),
    Op("set", "O3", values={"target_value": float("nan")}),
    Op("set", "O3", values={"target_value": True}),
    Op("set", "O3", values={"colour": "red"}),
    Op("set", "A1", values={"start_date": "2028-01-01"}),
    Op("set", "C1", values={"expression": "__import__('os')"}),
    Op("set", "C1", values={"expression": "usage(R99) <= 5"}),
    Op("set", "C1", values={"expression": "usage(A1) <= 5"}),
    Op("set", "C1", values={"expression": "finish(A1) <= 5"}),
    Op("add_edge", "O1", "realizes", "I1"),
    Op("add_edge", "A1", "consumes", "R3"),
    Op("add_edge", "A1", "consumes", "R3", {"amount": -1}),
    Op("add_edge", "A1", "depends_on", "A9"),  # A9 already depends on A1 through A3 and A2
    Op("add_edge", "A1", "depends_on", "A1"),
    Op("add_edge", "A1", "supports", "O99"),
    Op("explode", "A1"),
])
def test_bad_edits_are_rejected_and_leave_no_trace(hpu, op):
    before = state(hpu)
    with pytest.raises(ValueError):
        hpu.apply(Change("bad", [Op("set", "O1", values={"priority": 2}), op]))  # first op is fine
    assert state(hpu) == before and not hpu.history()
    assert hpu.verify()


def test_crashing_rule_undoes_the_edit(hpu, monkeypatch):
    from hpu import rules

    def crash(r, n):
        if r.get(n, "target_value") == 5:
            raise RuntimeError("faulty rule")
        return []
    monkeypatch.setitem(rules.RULES, "O-CRASH", rules.Rule("O-CRASH", "Objective", "", crash))
    before = state(hpu)
    with pytest.raises(RuntimeError):
        hpu.edit_objective("O3", target_value=5)
    assert state(hpu) == before and not hpu.history() and hpu.verify()


def test_quarantine(doc):
    doc["nodes"].append({"id": "O9", "node": "Objective", "statement": "incomplete"})
    doc["edges"] += [["O9", "pursues", "S1"], ["S1", "pursues", "O1"]]
    with pytest.raises(OntologyError):
        HPU.from_document(doc)
    hpu = HPU.from_document(doc, quarantine=True)
    assert len(hpu.store.quarantine) == 3 and "O9" not in hpu.store
    assert not hpu.status().findings


def test_every_element_has_one_chunk(hpu):
    s = hpu.store
    homes = [n for members in s.members.values() for n in members]
    assert sorted(homes) == sorted(s.g.nodes)
    assert s.node("P3")["chunk"] == "obj:O3" and s.node("P5")["chunk"] == "shared:cross"


def test_single_edit_is_local(hpu):
    versions = dict(hpu.store.versions)
    r = hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    loc = r.locality
    print(f"\nchunks rewritten {loc['chunks_rewritten']}/{loc['chunks_total']}, "
          f"nodes evaluated {loc['nodes_evaluated']}/{loc['nodes_total']}")
    assert hpu.chunks_rewritten() == ["obj:O3"] and loc["chunks_total"] == 9
    assert loc["nodes_written"] == 1 and loc["nodes_evaluated"] <= 10 < loc["nodes_total"]
    bumped = {c for c, v in hpu.store.versions.items() if v != versions.get(c)}
    assert bumped == {"obj:O3"}


def test_rewritten_chunks_match_real_content_changes(hpu):
    """Cross-chunk consequences are written too, and nothing else is."""
    before = dict(hpu.store.hashes)
    r = hpu.remove_action("A1")
    changed = {c for c in hpu.store.hashes if hpu.store.hashes[c] != before[c]}
    assert set(r.locality["chunk_ids"]) == changed == {"obj:O1", "obj:O3"}


def test_no_op_edit_rewrites_nothing(hpu):
    r = hpu.edit_objective("O3", target_value=4_000_000)
    assert hpu.chunks_rewritten() == [] and r.locality["nodes_evaluated"] <= 1


def test_rollback_restores_everything(hpu):
    start = state(hpu)
    ids = [hpu.edit_objective("O3", target_value="2x").change_id,
           hpu.add_objective("Launch in EU", "arr", "1.5M", "2027-12-31").change_id,
           hpu.remove_action("A12").change_id,
           hpu.link_dependency("A8", "A7").change_id,
           hpu.set_date("2027-06-01").change_id]
    for c in reversed(ids):
        hpu.rollback(c)
    assert state(hpu) == start
    assert len(hpu.history()) == 10 and hpu.verify()


def test_rollback_out_of_order_and_redo(hpu):
    first = hpu.edit_objective("O3", target_value="2x").change_id
    hpu.edit_objective("O4", target_value=2500)
    undo = hpu.rollback(first)
    assert hpu.store.node("O3")["fields"]["target_value"] == 4_000_000
    assert hpu.store.node("O4")["fields"]["target_value"] == 2500
    hpu.rollback(undo.change_id)
    assert hpu.store.node("O3")["fields"]["target_value"] == 8_000_000


def test_rollback_refuses_when_it_would_clobber_later_work(hpu):
    first = hpu.edit_objective("O3", target_value="2x").change_id
    hpu.edit_objective("O3", target_value="5M")
    new = hpu.add_objective("Launch in EU", "arr", "1.5M", "2027-12-31").change_id
    hpu.add_plan("O8", "EU launch")
    before = state(hpu)
    with pytest.raises(StoreError, match="changed again"):
        hpu.rollback(first)
    with pytest.raises(StoreError, match="used by later changes"):
        hpu.rollback(new)
    assert state(hpu) == before


def test_rollback_cannot_create_a_cycle(hpu):
    gone = hpu.unlink_dependency("A2", "A1").change_id
    hpu.link_dependency("A1", "A2")
    before = state(hpu)
    with pytest.raises(StoreError, match="cycle"):
        hpu.rollback(gone)
    assert state(hpu) == before and hpu.verify()


def test_sqlite_round_trip_writes_only_changed_chunks(hpu, tmp_path):
    db = tmp_path / "plan.db"
    assert len(hpu.save(db)) == 9
    hpu.edit_objective("O3", target_value="2x")
    assert hpu.save() == ["obj:O3"]
    again = HPU.load(db)
    assert state(again) == state(hpu) and again.store.versions == hpu.store.versions
    assert again.save() == []  # loading alone dirties nothing
    again.rollback("CH0001")
    assert again.save() == ["obj:O3"] and not HPU.load(db).status().findings


def test_two_writers_cannot_overwrite_each_other(hpu, tmp_path):
    hpu.save(tmp_path / "plan.db")
    a, b = HPU.load(tmp_path / "plan.db"), HPU.load(tmp_path / "plan.db")
    a.edit_objective("O3", priority=2)
    a.save()
    b.edit_objective("O4", priority=1)
    with pytest.raises(StoreError, match="another process"):
        b.save()


def test_corrupt_chunk_is_detected(hpu, tmp_path):
    db = tmp_path / "plan.db"
    hpu.save(db)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE chunks SET payload = replace(payload, '4000000', '9000000')")
    with pytest.raises(StoreError, match="corrupt"):
        HPU.load(db)


def test_json_and_yaml_round_trip(hpu, tmp_path):
    yaml = pytest.importorskip("yaml")
    hpu.remove_action("A12")
    hpu.save(tmp_path / "p.json")
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(hpu.store.to_document()))
    for name in ("p.json", "p.yaml"):
        again = HPU.load(tmp_path / name)
        assert again.store.to_document() == hpu.store.to_document()
        assert again.store.derived == hpu.store.derived
