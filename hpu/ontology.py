"""Typed ontology: node classes, edge domain/range, and write-time validation.

The dataclasses are the schema. The store keeps plain dicts of field values; everything
written to it goes through `validate_node` / `validate_edge` first.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from . import expr


class OntologyError(ValueError):
    """One or more ontology violations. `errors` is a list of readable reasons."""

    def __init__(self, errors: list[str] | str):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


def _f(kind: str, default: Any = MISSING, enum: tuple[str, ...] = (), minimum: float | None = None):
    """A schema field. With no default the field is required; default None means optional."""
    meta = {"kind": kind, "enum": enum, "min": minimum}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: type(default)(default), metadata=meta)
    if default is MISSING:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class Intent:
    """Why the business exists."""
    statement: str = _f("str")
    horizon: str = _f("str", None)


@dataclass
class Strategy:
    """Chosen approach to realize intent."""
    statement: str = _f("str")
    owner: str = _f("str", None)


@dataclass
class Objective:
    """Measurable goal. Its target metric is the `measured_by` edge.

    target_basis: `absolute` = the metric should reach target_value;
    `delta` = the objective should add target_value on top of the metric's current value.
    """
    statement: str = _f("str")
    target_value: float = _f("number")
    deadline: str = _f("date")
    target_basis: str = _f("enum", "absolute", ("absolute", "delta"))
    priority: int = _f("int", 3, minimum=1)  # 1 is most important
    status: str = _f("enum", "active", ("active", "achieved", "paused", "cancelled"))


@dataclass
class Plan:
    """HTN-style decomposition of an objective. `assumptions` are checkable expressions;
    prose assumptions are Assumption nodes linked by `assumes`."""
    name: str = _f("str")
    owner: str = _f("str", None)
    status: str = _f("enum", "active", ("draft", "active", "done", "cancelled"))
    assumptions: list = _f("exprs", [])


@dataclass
class Action:
    """Executable commitment. `preconditions` are checkable expressions."""
    description: str = _f("str")
    start_date: str = _f("date")
    due_date: str = _f("date")
    owner: str = _f("str", None)
    status: str = _f("enum", "planned", ("planned", "in_progress", "done", "invalidated", "stale"))
    preconditions: list = _f("exprs", [])


@dataclass
class Constraint:
    expression: str = _f("expr")
    severity: str = _f("enum", "hard", ("hard", "soft"))
    scope: str = _f("str", None)
    statement: str = _f("str", None)


@dataclass
class Resource:
    """`budget` is used up in total; every other type is limited by peak concurrent use."""
    name: str = _f("str")
    type: str = _f("enum", "people", ("people", "budget", "system", "vendor"))
    capacity: float = _f("number", 1, minimum=0)
    availability_window: list = _f("window", None)  # [start, end] or None


@dataclass
class Metric:
    name: str = _f("str")
    unit: str = _f("str")
    current_value: float = _f("number")
    direction: str = _f("enum", "up", ("up", "down"))


@dataclass
class Dependency:
    """Reified semantics of a `depends_on` edge, which points here through its `via`."""
    kind: str = _f("enum", "finish_to_start", ("finish_to_start", "requires", "supports"))
    lag_days: int = _f("int", 0, minimum=0)


@dataclass
class Assumption:
    statement: str = _f("str")
    holds: bool = _f("bool", True)


NODE_TYPES = {c.__name__: c for c in (Intent, Strategy, Objective, Plan, Action, Constraint,
                                      Resource, Metric, Dependency, Assumption)}
ID_PREFIX = {"Intent": "I", "Strategy": "S", "Objective": "O", "Plan": "P", "Action": "A",
             "Constraint": "C", "Resource": "R", "Metric": "M", "Dependency": "D",
             "Assumption": "H"}

ANY = tuple(NODE_TYPES)
# edge type -> (allowed (source, target) pairs, {attr: (kind, required)})
EDGE_TYPES: dict[str, tuple[set[tuple[str, str]], dict[str, tuple[str, bool]]]] = {
    "realizes": ({("Strategy", "Intent")}, {}),
    "pursues": ({("Objective", "Strategy")}, {}),
    # planned_* record what the plan was designed for, so drift can be detected.
    "decomposed_into": ({("Objective", "Plan"), ("Plan", "Action")},
                        {"planned_target": ("number", False), "planned_deadline": ("date", False)}),
    "depends_on": ({("Action", "Action"), ("Action", "Resource")}, {"via": ("str", False)}),
    "constrained_by": ({(t, "Constraint") for t in ANY if t != "Constraint"}, {}),
    "measured_by": ({("Objective", "Metric")}, {}),
    "consumes": ({("Action", "Resource")}, {"amount": ("amount", True)}),
    # contribution: planned movement toward the target, in metric units, always positive.
    # realized: already included in the metric's current_value, so not counted again.
    "supports": ({("Action", "Objective")},
                 {"contribution": ("amount", False), "realized": ("bool", False)}),
    "assumes": ({("Plan", "Assumption")}, {}),
}


def schema(node_type: str) -> dict[str, Any]:
    return {f.name: f for f in fields(NODE_TYPES[node_type])}


def _is_date(v: Any) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        dt.date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _check(kind: str, v: Any, enum=(), minimum=None) -> str | None:
    """Return a problem description, or None when `v` is a valid `kind`."""
    if kind == "str":
        return None if isinstance(v, str) and v.strip() else "must be a non-empty string"
    if kind == "bool":
        return None if isinstance(v, bool) else "must be true or false"
    if kind == "enum":
        return None if v in enum else f"must be one of {', '.join(enum)}"
    if kind in ("number", "int", "amount"):
        ok = isinstance(v, int if kind == "int" else (int, float)) and not isinstance(v, bool)
        if not ok or not math.isfinite(v):
            return "must be an integer" if kind == "int" else "must be a finite number"
        low = 0 if kind == "amount" else minimum
        return f"must be >= {low}" if low is not None and v < low else None
    if kind == "date":
        return None if _is_date(v) else "must be a date (YYYY-MM-DD)"
    if kind == "window":
        ok = isinstance(v, list) and len(v) == 2 and all(map(_is_date, v)) and v[0] <= v[1]
        return None if ok else "must be [start, end] dates in order"
    if kind in ("expr", "exprs"):
        if kind == "exprs" and not isinstance(v, list):
            return "must be a list of expressions"
        for e in ([v] if kind == "expr" else v):
            try:
                expr.parse(e)
            except expr.ExprError as err:
                return str(err)
        return None
    raise AssertionError(kind)


def validate_node(node_type: str, values: dict[str, Any], label: str = "node") -> dict[str, Any]:
    """Check a full set of field values; return them with defaults filled in."""
    if node_type not in NODE_TYPES:
        raise OntologyError(f"{label}: unknown node type {node_type!r}")
    spec, errors, out = schema(node_type), [], {}
    for name in sorted(set(values) - set(spec)):
        errors.append(f"{label}: {node_type} has no field {name!r} (fields: {', '.join(spec)})")
    for name, f in spec.items():
        if name in values:
            v = values[name]
        elif f.default_factory is not MISSING:
            v = f.default_factory()
        elif f.default is not MISSING:
            v = f.default
        else:
            errors.append(f"{label}: missing required field {name!r}")
            continue
        if not (v is None and f.default is None):  # None is valid only for optional fields
            problem = _check(f.metadata["kind"], v, f.metadata["enum"], f.metadata["min"])
            if problem:
                errors.append(f"{label}.{name}: {problem}, got {v!r}")
        out[name] = v
    if not errors and node_type == "Action" and out["start_date"] > out["due_date"]:
        errors.append(f"{label}: start_date {out['start_date']} is after due_date {out['due_date']}")
    if errors:
        raise OntologyError(errors)
    return out


def validate_edge(etype: str, src: str, src_type: str, dst: str, dst_type: str,
                  attrs: dict[str, Any]) -> None:
    label = f"{src} -{etype}-> {dst}"
    if etype not in EDGE_TYPES:
        raise OntologyError(f"{label}: unknown edge type {etype!r}")
    pairs, spec = EDGE_TYPES[etype]
    errors = []
    if (src_type, dst_type) not in pairs:
        allowed = ", ".join(sorted(f"{a}->{b}" for a, b in pairs))
        errors.append(f"{label}: {src_type}->{dst_type} not allowed (allowed: {allowed})")
    for name in sorted(set(attrs) - set(spec)):
        errors.append(f"{label}: unknown attribute {name!r}")
    for name, (kind, required) in spec.items():
        if name in attrs:
            if problem := _check(kind, attrs[name]):
                errors.append(f"{label}.{name}: {problem}, got {attrs[name]!r}")
        elif required:
            errors.append(f"{label}: missing required attribute {name!r}")
    if errors:
        raise OntologyError(errors)
