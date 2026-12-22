"""What each kind of edit should invalidate."""
import pytest

from conftest import by_rule, flagged
from hpu import HPU


def test_seed_is_healthy_and_realistic(hpu):
    assert hpu.status().findings == []
    c = hpu.summary()["counts"]
    assert c["Objective"] == 7 and c["Plan"] == 6 and c["Action"] == 19


def test_removed_action_invalidates_downstream_chain(hpu):
    r = hpu.remove_action("A1")  # A1 <- A2 <- A3 <- A9 <- A11
    assert {"A2", "A3", "A9", "A11"} <= flagged(r.invalid)
    nodes = [step[1] for step in by_rule(r, "A11", "A-UPSTREAM")[0]["trace"]]
    assert nodes == ["A11", "A9", "A3", "A2", "A1"]  # the whole chain, root cause last
    assert {"O1", "O3"} <= flagged(r.uncovered)


def test_slipped_upstream_makes_downstream_stale(hpu):
    r = hpu.edit("A12", due_date="2027-06-10")
    assert by_rule(r, "A13", "A-SCHEDULE")[0]["data"]["ready"] == "2027-06-10"
    assert "A14" not in flagged(r.stale)  # `requires` only needs A12 before A14 finishes


def test_supports_dependency_only_warns(hpu):
    r = hpu.remove_action("A8")
    assert by_rule(r, "A10", "A-UPSTREAM")[0]["level"] == "warning"
    assert "A10" not in flagged(r.invalid + r.stale)


def test_hard_budget_violation_hits_lowest_priority_spender(hpu):
    r = _spend(hpu, "A10", 500_000)  # total 1.25M against 1.2M
    assert "C1" in flagged(r.violations)
    assert flagged(r.invalid) == {"A14"}  # last in line: lowest priority, latest start
    trace = by_rule(r, "A14", "A-CONSTRAINT")[0]["trace"]
    assert [t[1] for t in trace] == ["A14", "C1"]
    assert "O4" in flagged(r.uncovered)


def _spend(hpu, action, amount):
    from hpu import Change, Op
    return hpu.apply(Change("spend", [Op("set_edge", action, "consumes", "R1", {"amount": amount})]))


def test_soft_violation_does_not_invalidate(hpu):
    r = _spend(hpu, "A10", 400_000)  # 1.15M: over the soft 1.1M reserve only
    assert [f["level"] for f in r.violations] == ["violated_soft"]
    assert not r.invalid and not r.uncovered


def test_ordering_constraint(hpu):
    r = hpu.edit("A3", due_date="2027-07-20")
    assert "C2" in flagged(r.violations)
    assert by_rule(r, "A9", "A-CONSTRAINT")
    assert by_rule(r, "A3", "A-RESOURCE")  # also outside the auditor's availability window


def test_overallocated_people(hpu):
    r = hpu.set_resource("R2", capacity=8)
    assert "R2" in flagged(r.violations)
    assert any(f["rule"] == "A-RESOURCE" for f in r.invalid)
    assert any(s.startswith("reassign") for s in r.suggestions)


def test_failed_assumption(hpu):
    r = hpu.edit("H1", holds=False)
    assert "P1" in flagged(r.invalid)
    assert {"A1", "A2", "A3"} <= flagged(r.stale)
    assert by_rule(r, "A9", "A-UPSTREAM")  # carries over to the enterprise launch


def test_failed_precondition(hpu):
    r = hpu.edit("H2", holds=False)
    assert by_rule(r, "A9", "A-PRECONDITION") and "A11" in flagged(r.invalid)


def test_overdue(hpu):
    r = hpu.set_date("2027-04-01")
    assert {"A1", "A8"} <= {f["subject"] for f in r.stale if f["rule"] == "A-OVERDUE"}


def test_done_work_is_not_invalidated(hpu):
    hpu.edit("A1", status="done")
    r = hpu.edit("H1", holds=False)
    assert "A1" not in flagged(r.stale + r.invalid) and "A2" in flagged(r.stale)


def test_objective_shift_makes_plan_and_late_actions_stale(hpu):
    r = hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
    assert flagged(r.stale) == {"P3", "A9", "A10", "A11"}
    f = by_rule(r, "O3", "O-COVERAGE")[0]
    assert f["data"]["planned"] == 700_000 and f["data"]["required"] == 7_000_000


def test_downward_metric(hpu):
    assert "O6" in flagged(hpu.edit_objective("O6", target_value=7).uncovered)
    assert by_rule(hpu.status(), "P5", "P-DRIFT")
    assert not hpu.edit_objective("O6", target_value=10).findings  # easier than planned


def test_new_objective_is_uncovered_until_planned(hpu):
    r = hpu.add_objective("Launch in EU", "arr", "1.5M", "2027-12-31", strategy="S1")
    assert by_rule(r, "O8", "O-COVERAGE")[0]["data"]["kind"] == "no_plan"
    assert "create plan for O8" in r.suggestions and "O8:uncovered" in r.new
    assert "read as an increment" in r.notes[0]
    hpu.add_plan("O8", "EU launch")
    r = hpu.add_action("Open EU sales", "P7", "2027-02-01", "2027-10-01", supports={"O8": "1M"})
    assert by_rule(r, "O8", "O-COVERAGE")[0]["data"]["kind"] == "insufficient"
    r = hpu.add_action("Sign EU resellers", "P7", "2027-02-01", "2027-11-01", supports={"O8": "500k"})
    assert not r.findings and "O8:uncovered" in r.resolved


def test_objective_orphaned_by_losing_its_plan(hpu):
    r = hpu.remove("P4")
    assert by_rule(r, "O4", "O-COVERAGE")[0]["data"]["kind"] == "no_plan"
    assert {"A12", "A13", "A14"} <= flagged(r.stale)


def test_orphaned_actions_when_objective_is_paused(hpu):
    r = hpu.edit_objective("O4", status="paused")
    assert flagged(r.orphans) == {"P4", "A12", "A13", "A14"}
    assert not r.uncovered


def test_conflicting_constraints(hpu):
    from hpu import Change, Op
    r = hpu.apply(Change("floor", [Op("add_node", "C6", "Constraint",
                                      values={"expression": "usage(R1) >= 1250000"})]))
    assert {"C1", "C3", "C6"} == flagged(r.conflicts)


@pytest.mark.parametrize("a,b,expected", [
    (("<=", 5), (">=", 6), True), (("<=", 5), (">=", 5), False), (("<", 5), (">=", 5), True),
    (("==", 5), ("<=", 4), True), (("==", 5), ("<=", 5), False), (("<=", 1), ("<=", 9), False),
    ((">", 5), ("==", 5), True), ((">=", 6), ("<=", 5), True)])
def test_disjoint(a, b, expected):
    from hpu.rules import _disjoint
    assert _disjoint(a, b) is expected and _disjoint(b, a) is expected


def test_realized_contribution_is_not_counted_twice(hpu):
    from hpu import Change, Op
    hpu.edit("A7", status="done")
    hpu.edit("M2", current_value=1_500_000)
    r = hpu.apply(Change("realized", [Op("set_edge", "A7", "supports", "O3", {"realized": True})]))
    assert not r.uncovered
    f = by_rule(hpu.edit_objective("O3", target_value="5M"), "O3", "O-COVERAGE")[0]
    assert f["data"]["required"] == 3_500_000 and f["data"]["planned"] == 2_800_000  # without A7
