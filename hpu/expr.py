"""Constraint expression language. A tiny grammar, parsed with regexes; never `eval`.

    expression := term OP (term | number | date)   |   holds(ID)
    term       := usage(R) | peak(R) | capacity(R) | finish(A) | start(A)
                | metric(M) | target(O) | deadline(O)
    OP         := <= | < | >= | > | ==
"""
from __future__ import annotations

import datetime as dt
import math
import operator
import re
from dataclasses import dataclass
from functools import lru_cache

# term function -> (node type of its argument, value kind)
TERMS = {
    "usage": ("Resource", "number"), "peak": ("Resource", "number"),
    "capacity": ("Resource", "number"), "metric": ("Metric", "number"),
    "target": ("Objective", "number"), "finish": ("Action", "date"),
    "start": ("Action", "date"), "deadline": ("Objective", "date"),
    "holds": ("Assumption", "bool"),
}
OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt, "==": operator.eq}
_TERM = re.compile(r"(\w+)\(\s*([\w.\-]+)\s*\)")
_SPLIT = re.compile(r"(<=|>=|==|<|>)")


class ExprError(ValueError):
    pass


@dataclass(frozen=True)
class Term:
    fn: str
    ref: str

    def __str__(self) -> str:
        return f"{self.fn}({self.ref})"


@dataclass(frozen=True)
class Expr:
    text: str
    left: Term
    op: str | None = None          # None for the bare holds(H) form
    right: Term | float | str | None = None

    @property
    def refs(self) -> list[tuple[str, str]]:
        """(node id, required node type) for everything the expression mentions."""
        return [(t.ref, TERMS[t.fn][0]) for t in (self.left, self.right) if isinstance(t, Term)]


def _term(text: str) -> Term | None:
    m = _TERM.fullmatch(text.strip())
    if not m:
        return None
    if m[1] not in TERMS:
        raise ExprError(f"unknown function {m[1]!r} (known: {', '.join(TERMS)})")
    return Term(m[1], m[2])


@lru_cache(maxsize=4096)
def _parse(text: str) -> Expr:
    parts = [p.strip() for p in _SPLIT.split(text)]
    left = _term(parts[0])
    if left is None:
        raise ExprError(f"cannot parse expression {text!r}")
    kind = TERMS[left.fn][1]
    if len(parts) == 1:
        if kind != "bool":
            raise ExprError(f"{text!r} needs a comparison")
        return Expr(text, left)
    if len(parts) != 3 or kind == "bool":
        raise ExprError(f"cannot parse expression {text!r}")
    right: Term | float | str | None = _term(parts[2])
    if isinstance(right, Term):
        if TERMS[right.fn][1] != kind:
            raise ExprError(f"{text!r} compares a {kind} with a {TERMS[right.fn][1]}")
    elif kind == "number":
        try:
            right = float(parts[2])
        except ValueError:
            right = math.nan
        if not math.isfinite(right):
            raise ExprError(f"{text!r}: right side must be a number")
    else:
        try:
            right = dt.date.fromisoformat(parts[2]).isoformat()
        except ValueError:
            raise ExprError(f"{text!r}: right side must be a date (YYYY-MM-DD)") from None
    return Expr(text, left, parts[1], right)


def parse(text: object) -> Expr:
    if not isinstance(text, str):
        raise ExprError(f"expression must be text, got {text!r}")
    return _parse(text)
