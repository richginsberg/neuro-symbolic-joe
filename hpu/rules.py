"""Rule table: deterministic predicates that derive findings about one node.

A rule reads the graph only through a `Reader`, which records every fact it looks at. Those
records are the reverse dependency index, so a new rule is incremental with no extra work.

Stratification (what may read whose *derived* findings):
    Constraint, Resource  ->  Action (-> upstream Action)  ->  Plan  ->  Objective
Constraint and Resource rules read authored data only. Keep new rules within this order.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from . import expr
from .store import Store, natural

RANK = {"Constraint": 0, "Resource": 0, "Assumption": 0, "Metric": 0, "Dependency": 0,
        "Intent": 0, "Strategy": 0, "Action": 1, "Plan": 2, "Objective": 3}
HARD = ("invalid", "uncovered", "violated", "conflict")  # levels a proposal may not introduce
EPS = 1e-9


@dataclass(frozen=True)
class Finding:
    rule: str
    subject: str
    level: str      # invalid | stale | uncovered | violated | violated_soft | conflict | warning
    message: str
    trace: tuple[tuple[str, str, str], ...] = ()  # (rule, node, explanation), root cause last
    data: dict[str, Any] = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "subject": self.subject, "level": self.level,
                "message": self.message, "trace": [list(t) for t in self.trace], "data": self.data}


class Reader:
    """Read access to authored facts and derived findings, recording each key it touches."""

    def __init__(self, store: Store, derived: dict[str, list[dict]]):
        self._s, self._derived, self.reads = store, derived, set()

    def get(self, node: str, name: str) -> Any:
        self.reads.add(("f", node, name))
        return self._s.g.nodes[node]["fields"].get(name) if node in self._s.g else None

    def alive(self, node: str) -> bool:
        self.reads.add(("f", node, "retired"))
        return node in self._s.g and not self._s.g.nodes[node]["retired"]

    def out(self, node: str, etype: str) -> list[tuple[str, dict]]:
        self.reads.add(("o", node, etype))
        return self._s.out(node, etype)

    def inn(self, node: str, etype: str) -> list[tuple[str, dict]]:
        self.reads.add(("i", node, etype))
        return self._s.inn(node, etype)

    def all(self, node_type: str) -> list[str]:
        self.reads.add(("t", node_type))
        return self._s.ids(node_type)

    def meta(self, name: str) -> Any:
        self.reads.add(("m", name))
        return self._s.meta.get(name)

    def findings(self, node: str) -> list[dict]:
        self.reads.add(("d", node))
        return self._derived.get(node, [])

    # ---- shared derived views ----
    def state(self, node: str) -> str:
        levels = {f["level"] for f in self.findings(node)}
        return "invalid" if "invalid" in levels else "stale" if "stale" in levels else "ok"

    def cause(self, node: str) -> tuple:
        """Trace of the node's most serious finding, for chaining into a downstream trace."""
        ranked = sorted(self.findings(node), key=lambda f: ("invalid", "stale").index(f["level"])
                        if f["level"] in ("invalid", "stale") else 9)
        return tuple(tuple(t) for t in ranked[0]["trace"]) if ranked else ()


@dataclass(frozen=True)
class Rule:
    id: str
    node_type: str
    horn: str  # readable statement of the rule; `fn` is what executes
    fn: Callable[[Reader, str], Iterable[Finding]]


RULES: dict[str, Rule] = {}


def rule(id: str, node_type: str, horn: str):
    """Register a rule. fn(reader, node_id) yields (level, message, upstream_trace, data)."""
    def wrap(fn):
        def run(r: Reader, n: str) -> Iterator[Finding]:
            for level, message, upstream, data in fn(r, n):
                yield Finding(id, n, level, message, ((id, n, message), *upstream), data)
        if id in RULES:
            raise ValueError(f"rule {id} is already registered")
        RULES[id] = Rule(id, node_type, horn, run)
        return fn
    return wrap


def hit(level: str, message: str, upstream: tuple = (), /, **data):
    return level, message, upstream, data


def evaluate(r: Reader, node: str, node_type: str) -> list[dict]:
    """All findings for one node, in a stable order. Retired nodes have none."""
    if not r.alive(node):
        return []
    found = [f for rl in RULES.values() if rl.node_type == node_type for f in rl.fn(r, node)]
    return [f.to_dict() for f in sorted(found, key=lambda f: (f.rule, f.message))]


# ---- helpers ------------------------------------------------------------------------------
def num(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def days(date: str, n: int) -> str:
    return (dt.date.fromisoformat(date) + dt.timedelta(days=n)).isoformat()


def is_active(r: Reader, o: str) -> bool:
    return r.alive(o) and r.get(o, "status") == "active"


def consumers(r: Reader, res: str) -> list[tuple[str, float]]:
    return [(a, e["amount"]) for a, e in r.inn(res, "consumes")
            if r.alive(a) and r.get(a, "status") != "invalidated"]


def peak(r: Reader, users: list[tuple[str, float]]) -> tuple[float, str | None]:
    """Highest concurrent use and the first day it occurs."""
    best, when = 0.0, None
    for day in sorted({r.get(a, "start_date") for a, _ in users}):
        load = sum(q for a, q in users if r.get(a, "start_date") <= day <= r.get(a, "due_date"))
        if load > best + EPS:
            best, when = load, day
    return best, when


def usage(r: Reader, res: str, users: list[tuple[str, float]], concurrent: bool) -> float:
    return peak(r, users)[0] if concurrent else sum(q for _, q in users)


def overflow(r: Reader, res: str, limit: float, concurrent: bool, strict: bool = False) -> list[str]:
    """Which consumers do not fit. Capacity is granted by (done first, most important
    objective, start date, id); whoever would push use past the limit is over."""
    def order(item):
        a = item[0]
        prio = min((r.get(o, "priority") for o, _ in r.out(a, "supports") if is_active(r, o)),
                   default=99)
        return (r.get(a, "status") != "done", prio, r.get(a, "start_date"), natural(a))

    admitted, over = [], []
    for item in sorted(consumers(r, res), key=order):
        load = usage(r, res, admitted + [item], concurrent)
        if item[1] > 0 and (load > limit + EPS or (strict and load >= limit - EPS)):
            over.append(item[0])
        else:
            admitted.append(item)
    return over


def term_value(r: Reader, t: expr.Term) -> Any:
    if t.fn in ("usage", "peak"):
        return usage(r, t.ref, consumers(r, t.ref), t.fn == "peak")
    fieldname = {"capacity": "capacity", "metric": "current_value", "target": "target_value",
                 "finish": "due_date", "start": "start_date", "deadline": "deadline",
                 "holds": "holds"}[t.fn]
    return r.get(t.ref, fieldname)


def show(v: Any) -> str:
    return num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def check(r: Reader, text: str) -> tuple[bool, str]:
    """Evaluate an expression: (is it satisfied, explanation)."""
    e = expr.parse(text)
    if not r.alive(e.left.ref):
        return False, f"{e.left.ref} was removed, so {text} cannot be met"
    left = term_value(r, e.left)
    if e.op is None:
        return bool(left), f"{e.left.ref} no longer holds: {r.get(e.left.ref, 'statement')}"
    if isinstance(e.right, expr.Term):
        if not r.alive(e.right.ref):
            return True, f"{e.right.ref} was removed, so {text} no longer applies"
        right = term_value(r, e.right)
    else:
        right = e.right
    if e.op in ("<=", ">=", "==") and isinstance(left, (int, float)):
        ok = abs(left - right) <= EPS or expr.OPS[e.op](left, right)
    else:
        ok = expr.OPS[e.op](left, right)
    return ok, f"{text} fails: {e.left} is {show(left)}" + (
        f", {e.right} is {show(right)}" if isinstance(e.right, expr.Term) else "")


# ---- constraints and resources ---------------------------------------------------------------
@rule("C-VIOLATED", "Constraint", "violated(C) :- expression(C, E), not satisfied(E).")
def _violated(r, c):
    text = r.get(c, "expression")
    e = expr.parse(text)
    if e.right is not None and not isinstance(e.right, expr.Term) and not r.alive(e.left.ref):
        return  # a limit on something that was removed no longer applies
    ok, why = check(r, text)
    if ok:
        return
    over = None
    if e.left.fn in ("usage", "peak") and e.op in ("<=", "<"):
        limit = term_value(r, e.right) if isinstance(e.right, expr.Term) else e.right
        over = overflow(r, e.left.ref, limit, e.left.fn == "peak", e.op == "<")
    label = r.get(c, "statement")
    level = "violated" if r.get(c, "severity") == "hard" else "violated_soft"
    yield hit(level, why + (f" ({label})" if label else ""), over=over)


@rule("C-CONFLICT", "Constraint",
      "conflict(C1, C2) :- bounds(C1, T, I1), bounds(C2, T, I2), disjoint(I1, I2).")
def _conflict(r, c):
    def bounds(k):
        e = expr.parse(r.get(k, "expression"))
        if e.op is None or isinstance(e.right, expr.Term):
            return None
        return e.left, e.op, e.right

    mine = bounds(c)
    if mine is None:
        return
    for other in r.all("Constraint"):
        theirs = bounds(other) if other != c else None
        if theirs is None or theirs[0] != mine[0]:
            continue
        if _disjoint(mine[1:], theirs[1:]):
            yield hit("conflict", f"cannot be met together with {other}: "
                      f"{r.get(c, 'expression')} vs {r.get(other, 'expression')}", other=other)


def _disjoint(a, b) -> bool:
    (op1, v1), (op2, v2) = a, b
    if op1 == "==":
        return not expr.OPS[op2](v1, v2)
    if op2 == "==":
        return not expr.OPS[op1](v2, v1)
    if op1[0] == op2[0]:
        return False  # both upper or both lower bounds
    high, low = (v1, v2) if op1[0] == "<" else (v2, v1)
    strict = "=" not in op1 or "=" not in op2
    return high < low or (high == low and strict)


@rule("R-OVERALLOCATED", "Resource", "violated(R) :- used(R, U), capacity(R, K), U > K.")
def _overallocated(r, res):
    concurrent = r.get(res, "type") != "budget"
    cap = r.get(res, "capacity")
    users = consumers(r, res)
    load, when = peak(r, users) if concurrent else (sum(q for _, q in users), None)
    if load > cap + EPS:
        over = overflow(r, res, cap, concurrent)
        yield hit("violated", f"{r.get(res, 'name')} is over-allocated: {num(load)} needed"
                  + (f" on {when}" if when else "") + f", {num(cap)} available", over=over)


# ---- actions ------------------------------------------------------------------------------------
def _settled(r, a) -> bool:
    """Done work stays valid; later edits cannot undo it."""
    return r.get(a, "status") == "done"


@rule("A-AUTHORED", "Action", "S(A) :- status(A, S), S in {invalidated, stale}.")
def _authored(r, a):
    status = r.get(a, "status")
    if status in ("invalidated", "stale"):
        yield hit("invalid" if status == "invalidated" else "stale", f"marked {status} by its owner")


def _constraint_hits(r, n, via=""):
    for c, _ in r.out(n, "constrained_by"):
        if r.alive(c):
            for f in r.findings(c):
                if f["level"] in ("violated", "violated_soft"):
                    yield c, f, via


@rule("A-CONSTRAINT", "Action",
      "invalid(A) :- constrained_by(A, C), hard(C), violated(C).  "
      "invalid(A) :- consumes(A, R), constrained_by(R, C), hard(C), violated(C), over(A, C).")
def _constraint(r, a):
    if _settled(r, a):
        return
    seen = set()
    sources = [(a, "")] + [(res, f" through {res}") for res, _ in r.out(a, "consumes")]
    for node, via in sources:
        for c, f, via in _constraint_hits(r, node, via):
            over = f["data"].get("over")
            if c in seen or (over is not None and a not in over):
                continue
            seen.add(c)
            level = "invalid" if f["level"] == "violated" else "warning"
            kind = "hard" if level == "invalid" else "soft"
            yield hit(level, f"breaks {kind} constraint {c}{via}", tuple(map(tuple, f["trace"])))


@rule("A-RESOURCE", "Action", "invalid(A) :- consumes(A, R), overallocated(R), over(A, R).")
def _resource(r, a):
    if _settled(r, a):
        return
    for res in sorted({x for et in ("consumes", "depends_on") for x, _ in r.out(a, et)}, key=natural):
        if r.get(res, "capacity") is None:
            continue  # an upstream action, handled by A-UPSTREAM
        if not r.alive(res):
            yield hit("invalid", f"needs {res}, which was removed")
            continue
        for f in r.findings(res):
            if f["level"] == "violated" and a in (f["data"].get("over") or ()):
                yield hit("invalid", f"does not fit in {res}", tuple(map(tuple, f["trace"])))
        window = r.get(res, "availability_window")
        start, due = r.get(a, "start_date"), r.get(a, "due_date")
        if window and (start < window[0] or due > window[1]):
            yield hit("invalid", f"runs {start} to {due}, but {res} is only available "
                                 f"{window[0]} to {window[1]}")


@rule("A-PRECONDITION", "Action", "invalid(A) :- precondition(A, E), not satisfied(E).")
def _precondition(r, a):
    if _settled(r, a):
        return
    for text in r.get(a, "preconditions"):
        ok, why = check(r, text)
        if not ok:
            yield hit("invalid", f"precondition failed: {why}")


def _failed_assumptions(r, p):
    for h, _ in r.out(p, "assumes"):
        if not r.alive(h) or not r.get(h, "holds"):
            yield h, f"assumption {h} no longer holds: {r.get(h, 'statement')}"
    for text in r.get(p, "assumptions"):
        ok, why = check(r, text)
        if not ok:
            yield text, f"assumption failed: {why}"


@rule("A-PLAN", "Action",
      "stale(A) :- decomposed_into(P, A), failed_assumption(P).  "
      "stale(A) :- all plans of A are removed or cancelled.")
def _plan(r, a):
    if _settled(r, a):
        return
    plans = [p for p, _ in r.inn(a, "decomposed_into")]
    live = [p for p in plans if r.alive(p) and r.get(p, "status") != "cancelled"]
    if plans and not live:
        yield hit("stale", f"its plan {', '.join(plans)} was removed or cancelled")
    for p in live:
        for ref, why in _failed_assumptions(r, p):
            yield hit("stale", f"belongs to {p}, whose basis has changed",
                      (("P-ASSUMPTION", p, why),))


@rule("A-UPSTREAM", "Action",
      "invalid(A) :- depends_on(A, B, requires|finish_to_start), (removed(B) ; invalid(B)).  "
      "stale(A) :- depends_on(A, B, requires|finish_to_start), stale(B).")
def _upstream(r, a):
    if _settled(r, a):
        return
    for b, e in r.out(a, "depends_on"):
        if r.get(b, "due_date") is None:
            continue  # a resource, handled by A-RESOURCE
        kind = (r.get(e["via"], "kind") if e.get("via") else None) or "finish_to_start"
        hard = kind != "supports"
        if not r.alive(b):
            yield hit("invalid" if hard else "warning",
                      f"depends on {b} ({kind}), which was removed", (("REMOVED", b, "removed"),))
            continue
        state = r.state(b)
        if state != "ok":
            yield hit(state if hard else "warning", f"depends on {b} ({kind}), which is {state}",
                      r.cause(b))


@rule("A-SCHEDULE", "Action",
      "stale(A) :- depends_on(A, B, finish_to_start), due(B) + lag > start(A).  "
      "stale(A) :- depends_on(A, B, requires), due(B) + lag > due(A).")
def _schedule(r, a):
    if _settled(r, a):
        return
    for b, e in r.out(a, "depends_on"):
        if r.get(b, "due_date") is None or not r.alive(b) or r.get(b, "status") == "done":
            continue
        via = e.get("via")
        kind = (r.get(via, "kind") if via else None) or "finish_to_start"
        lag = (r.get(via, "lag_days") if via else None) or 0
        ready = days(r.get(b, "due_date"), lag)
        name = "start_date" if kind == "finish_to_start" else "due_date"
        if kind != "supports" and ready > r.get(a, name):
            yield hit("stale", f"{name} {r.get(a, name)} is before {b} is ready on {ready}",
                      (("DATE", b, f"due_date = {r.get(b, 'due_date')}"),), upstream=b, ready=ready)


@rule("A-OVERDUE", "Action", "stale(A) :- not done(A), due(A) < as_of.")
def _overdue(r, a):
    today = r.meta("as_of")
    if today and not _settled(r, a) and r.get(a, "due_date") < today:
        yield hit("stale", f"slipped: due {r.get(a, 'due_date')}, still {r.get(a, 'status')} on {today}")


@rule("A-ALIGNMENT", "Action",
      "stale(A) :- not supports(A, O) for any active O.  "
      "stale(A) :- due(A) > deadline(O) for every active O that A supports.")
def _alignment(r, a):
    if _settled(r, a):
        return
    targets = [o for o, _ in r.out(a, "supports")]
    active = [o for o in targets if is_active(r, o)]
    if not active:
        gone = f" ({', '.join(targets)} no longer active)" if targets else ""
        yield hit("stale", f"supports no active objective{gone}", orphan=True)
        return
    due = r.get(a, "due_date")
    late = [(o, r.get(o, "deadline")) for o in active if due > r.get(o, "deadline")]
    if len(late) == len(active):
        o, deadline = max(late, key=lambda x: x[1])
        yield hit("stale", f"finishes {due}, after {o} is due on {deadline}",
                  (("DEADLINE", o, f"deadline = {deadline}"),), objective=o)


# ---- plans ------------------------------------------------------------------------------------------
@rule("P-ORPHAN", "Plan", "stale(P) :- not decomposed_into(O, P) for any active O.")
def _plan_orphan(r, p):
    owners = [o for o, _ in r.inn(p, "decomposed_into")]
    if r.get(p, "status") not in ("done", "cancelled") and not any(is_active(r, o) for o in owners):
        yield hit("stale", "serves no active objective", orphan=True)


@rule("P-ASSUMPTION", "Plan", "invalid(P) :- assumes(P, H), not holds(H).")
def _plan_assumption(r, p):
    if r.get(p, "status") != "done":
        for ref, why in _failed_assumptions(r, p):
            yield hit("invalid", why)


@rule("P-CONSTRAINT", "Plan", "invalid(P) :- constrained_by(P, C), hard(C), violated(C).")
def _plan_constraint(r, p):
    for c, f, _ in _constraint_hits(r, p):
        yield hit("invalid" if f["level"] == "violated" else "warning", f"breaks constraint {c}",
                  tuple(map(tuple, f["trace"])))


@rule("P-DRIFT", "Plan",
      "stale(P) :- decomposed_into(O, P, planned), target(O) harder than planned ; "
      "deadline(O) earlier than planned.")
def _drift(r, p):
    if r.get(p, "status") in ("done", "cancelled"):
        return
    for o, e in r.inn(p, "decomposed_into"):
        if not is_active(r, o):
            continue
        target, deadline = r.get(o, "target_value"), r.get(o, "deadline")
        planned, by = e.get("planned_target"), e.get("planned_deadline")
        down = any(r.get(m, "direction") == "down" for m, _ in r.out(o, "measured_by"))
        if down and r.get(o, "target_basis") == "absolute":
            harder = planned is not None and target < planned - EPS
        else:
            harder = planned is not None and target > planned + EPS
        if harder:
            yield hit("stale", f"designed for {o} target {num(planned)}, now {num(target)}",
                      (("TARGET", o, f"target_value = {num(target)}"),), objective=o)
        if by and deadline < by:
            yield hit("stale", f"designed for {o} deadline {by}, now {deadline}",
                      (("DEADLINE", o, f"deadline = {deadline}"),), objective=o)


@rule("P-ROLLUP", "Plan",
      "invalid(P) :- every action of P is invalid.  stale(P) :- some action of P is not ok ; "
      "P has no actions.")
def _rollup(r, p):
    if r.get(p, "status") in ("done", "cancelled"):
        return
    actions = [a for a, _ in r.out(p, "decomposed_into") if r.alive(a)]
    if not actions:
        yield hit("stale", "has no actions")
        return
    states = {a: r.state(a) for a in actions}
    bad = [a for a in actions if states[a] != "ok"]
    if bad:
        level = "invalid" if all(s == "invalid" for s in states.values()) else "stale"
        root = next((a for a in bad if states[a] == "invalid"), bad[0])
        yield hit(level, f"{len(bad)} of {len(actions)} actions need attention: {', '.join(bad)}",
                  r.cause(root))


# ---- objectives -----------------------------------------------------------------------------------------
def required_progress(r: Reader, o: str) -> tuple[str, float] | None:
    """(metric, movement still needed toward the target), or None when unmeasured."""
    for m, _ in r.out(o, "measured_by"):
        if r.alive(m):
            target, current = r.get(o, "target_value"), r.get(m, "current_value")
            if r.get(o, "target_basis") == "delta":
                return m, target
            return m, (target - current) * (1 if r.get(m, "direction") == "up" else -1)
    return None


@rule("O-COVERAGE", "Objective",
      "uncovered(O) :- active(O), (no plan ; no valid action ; none due by deadline ; "
      "sum of valid contributions < required progress).")
def _coverage(r, o):
    if r.get(o, "status") != "active":
        return
    need = required_progress(r, o)
    if need and need[1] <= EPS:
        return  # already there
    plans = [p for p, _ in r.out(o, "decomposed_into")
             if r.alive(p) and r.get(p, "status") != "cancelled"]
    if not plans:
        yield hit("uncovered", "has no plan", kind="no_plan")
        return
    deadline = r.get(o, "deadline")
    actions = [(a, e) for a, e in r.inn(o, "supports") if r.alive(a)]
    valid = [(a, e) for a, e in actions if r.state(a) == "ok"]
    in_time = [(a, e) for a, e in valid if r.get(a, "due_date") <= deadline]
    if not in_time:
        broken = next((a for a, _ in actions if r.state(a) != "ok"), None)
        if not actions:
            yield hit("uncovered", "has a plan but no supporting actions", kind="no_actions")
        elif not valid:
            yield hit("uncovered", f"none of its {len(actions)} actions is still valid",
                      r.cause(broken), kind="all_invalid")
        else:
            yield hit("uncovered", f"no valid action finishes by {deadline}", kind="too_late")
        return
    if need:
        metric, gap = need
        planned = sum(e.get("contribution", 0) for _, e in in_time if not e.get("realized"))
        if planned < gap - EPS:
            lost = [a for a, _ in actions if a not in {x for x, _ in in_time}]
            yield hit("uncovered", f"valid actions add {num(planned)} of the {num(gap)} "
                      f"{r.get(metric, 'unit')} still needed on {r.get(metric, 'name')} by {deadline}"
                      + (f"; not counted: {', '.join(lost)}" if lost else ""),
                      r.cause(lost[0]) if lost else (), kind="insufficient",
                      planned=planned, required=gap)


@rule("O-LINKS", "Objective",
      "warning(O) :- active(O), (not measured_by(O, M) ; not pursues(O, S)).")
def _links(r, o):
    if r.get(o, "status") != "active":
        return
    if required_progress(r, o) is None:
        yield hit("warning", "has no metric, so coverage cannot be measured")
    if not any(r.alive(s) for s, _ in r.out(o, "pursues")):
        yield hit("warning", "is not linked to a strategy")


@rule("O-CONSTRAINT", "Objective", "warning(O) :- constrained_by(O, C), violated(C).")
def _objective_constraint(r, o):
    for c, f, _ in _constraint_hits(r, o):
        yield hit("warning", f"constraint {c} is violated", tuple(map(tuple, f["trace"])))


@rule("S-IDLE", "Strategy", "warning(S) :- not pursues(O, S) for any active O.")
def _idle(r, s):
    if not any(is_active(r, o) for o, _ in r.inn(s, "pursues")):
        yield hit("warning", "no active objective pursues this strategy")
