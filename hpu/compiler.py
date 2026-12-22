"""Compiler front-end: UI, natural-language, or LLM input -> validated typed Change.

Nothing here touches the graph. Output is a `Change`; the store validates it again against
the ontology when it executes. Input that is ambiguous or only partly understood is rejected
with a reason rather than guessed at.
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import re
from typing import Any

from .ontology import EDGE_TYPES, NODE_TYPES, schema
from .store import OP_KINDS, Change, Op, Store


class CompileError(ValueError):
    pass


# ---- values ---------------------------------------------------------------------------------
_SCALE = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}
_NUM = re.compile(r"\$?([+-]?\d[\d,]*(?:\.\d+)?|[+-]?\.\d+)\s*([kmb]?)", re.I)


def _tidy(x: float) -> float | int:
    x = round(x, 9)
    return int(x) if float(x).is_integer() else x


def parse_number(text: str, current: float | None = None) -> float | int:
    """`4000000`, `$1.5M`, `200k`; relative to `current`: `2x`, `+10%`, `-5%`."""
    t = str(text).strip()
    relative = re.fullmatch(r"(\d+(?:\.\d+)?)\s*x", t, re.I)
    percent = re.fullmatch(r"([+-]\d+(?:\.\d+)?)\s*%", t)
    if relative or percent:
        if current is None:
            raise CompileError(f"{t!r} is relative, but there is no current value")
        factor = float(relative[1]) if relative else 1 + float(percent[1]) / 100
        return _tidy(current * factor)
    m = _NUM.fullmatch(t.removesuffix("%").strip())
    if not m:
        raise CompileError(f"cannot read {text!r} as a number")
    return _tidy(float(m[1].replace(",", "")) * _SCALE[m[2].lower()])


def parse_value(kind: str, raw: Any, current: Any = None) -> Any:
    """Turn command-line text into a typed value; non-text values pass through."""
    if not isinstance(raw, str):
        return raw
    if raw.lower() in ("none", "null"):
        return None
    if kind in ("number", "int", "amount"):
        return parse_number(raw, current)
    if kind == "bool":
        if raw.lower() not in ("true", "false", "yes", "no"):
            raise CompileError(f"cannot read {raw!r} as true or false")
        return raw.lower() in ("true", "yes")
    if kind == "window":
        return [p.strip() for p in raw.split(",")]
    if kind == "exprs":
        return [p.strip() for p in raw.split(";") if p.strip()]
    return raw


# ---- entity resolution --------------------------------------------------------------------------
def resolve(store: Store, ref: str, *types: str) -> str:
    """Find a live element by id, or by exact name (case-insensitive)."""
    allowed = [n for t in types for n in store.ids(t)] if types else store.ids()
    by_id = [n for n in allowed if n.lower() == ref.lower()]
    named = by_id or [n for n in allowed
                      if str(store.node(n)["fields"].get("name", "")).lower() == ref.lower()]
    if len(named) == 1:
        return named[0]
    what = " or ".join(types) or "element"
    options = ", ".join(f"{n} ({store.node(n)['fields'].get('name') or title(store, n)})"
                        for n in allowed[:12])
    raise CompileError(f"{'ambiguous' if named else 'unknown'} {what} {ref!r}. Known: {options}")


def title(store: Store, n: str) -> str:
    f = store.node(n)["fields"]
    return next((str(f[k]) for k in ("statement", "name", "description", "expression", "kind")
                 if f.get(k)), n)


# ---- structured requests -------------------------------------------------------------------------
def compile_edit(store: Store, ref: str, changes: dict[str, Any], *types: str) -> Change:
    """Field edits on one element. For objectives, `target_metric` rewires `measured_by`."""
    if not changes:
        raise CompileError("nothing to change; give at least one field=value")
    node_id = resolve(store, ref, *types)
    node = store.node(node_id)
    spec, values, ops, shown = schema(node["type"]), {}, [], []
    for name, raw in changes.items():
        if node["type"] == "Objective" and name == "target_metric":
            metric = resolve(store, str(raw), "Metric")
            old = [m for m, _ in store.out(node_id, "measured_by")]
            if old != [metric]:
                ops += [Op("remove_edge", node_id, "measured_by", m) for m in old]
                ops.append(Op("add_edge", node_id, "measured_by", metric))
            shown.append(f"target_metric {', '.join(old) or 'none'} -> {metric}")
            continue
        if name not in spec:
            raise CompileError(f"{node['type']} has no field {name!r}. Fields: {', '.join(spec)}")
        old = node["fields"][name]
        values[name] = parse_value(spec[name].metadata["kind"], raw, old)
        shown.append(f"{name} {old} -> {values[name]}")
    if values:
        ops.insert(0, Op("set", node_id, values=values))
    return Change(f"edit {node_id}: {', '.join(shown)}", ops)


def compile_add_objective(store: Store, statement: str, metric: str, target: Any, deadline: str,
                          strategy: str | None = None, priority: Any = 3,
                          basis: str | None = None) -> Change:
    metric_id = resolve(store, metric, "Metric")
    m = store.node(metric_id)["fields"]
    value, notes = parse_number(target, m["current_value"]), []
    if basis is None:
        up = m["direction"] == "up"
        met = value <= m["current_value"] if up else value >= m["current_value"]
        basis = "delta" if met else "absolute"
        if met:
            notes.append(f"{m['name']} is already {m['current_value']}, so a target of {value} was read "
                         "as an increment (target_basis=delta); set the basis to absolute to override")
    new = store.next_id("Objective")
    ops = [Op("add_node", new, "Objective",
              values={"statement": statement, "target_value": value, "deadline": deadline,
                      "priority": parse_value("int", priority), "target_basis": basis}),
           Op("add_edge", new, "measured_by", metric_id)]
    if strategy:
        ops.append(Op("add_edge", new, "pursues", resolve(store, strategy, "Strategy")))
    return Change(f"add objective {new}: {statement}", ops, notes)


def compile_add_plan(store: Store, objective: str, name: str, owner: str | None = None) -> Change:
    o = resolve(store, objective, "Objective")
    f, new = store.node(o)["fields"], store.next_id("Plan")
    return Change(f"add plan {new} for {o}: {name}", [
        Op("add_node", new, "Plan", values={"name": name, "owner": owner}),
        Op("add_edge", o, "decomposed_into", new, stamp(f))])


def stamp(objective_fields: dict[str, Any]) -> dict[str, Any]:
    """What a plan was designed for; compared later to detect drift."""
    return {"planned_target": objective_fields["target_value"],
            "planned_deadline": objective_fields["deadline"]}


def compile_add_action(store: Store, description: str, plan: str, start: str, due: str,
                       supports: dict[str, Any] | None = None,
                       consumes: dict[str, Any] | None = None,
                       depends_on: list[str] | None = None, owner: str | None = None) -> Change:
    p, new = resolve(store, plan, "Plan"), store.next_id("Action")
    ops = [Op("add_node", new, "Action", values={"description": description, "owner": owner,
                                                 "start_date": start, "due_date": due}),
           Op("add_edge", p, "decomposed_into", new)]
    if supports is None:  # by default an action supports the objectives its plan serves
        supports = {o: 0 for o, _ in store.inn(p, "decomposed_into") if not store.node(o)["retired"]}
    for o, amount in supports.items():
        ops.append(Op("add_edge", new, "supports", resolve(store, o, "Objective"),
                      {"contribution": parse_value("amount", amount)}))
    for r, amount in (consumes or {}).items():
        ops.append(Op("add_edge", new, "consumes", resolve(store, r, "Resource"),
                      {"amount": parse_value("amount", amount)}))
    taken: list[str] = []
    for b in depends_on or []:
        taken.append(store.next_id("Dependency", taken))
        ops += _dependency(new, resolve(store, b, "Action"), taken[-1], "finish_to_start", 0)
    return Change(f"add action {new} to {p}: {description}", ops)


def _dependency(a: str, b: str, dep: str, kind: str, lag: int) -> list[Op]:
    return [Op("add_node", dep, "Dependency", values={"kind": kind, "lag_days": lag}),
            Op("add_edge", a, "depends_on", b, {"via": dep})]


def compile_link(store: Store, a: str, b: str, kind: str = "finish_to_start", lag: Any = 0) -> Change:
    a, b = resolve(store, a, "Action"), resolve(store, b, "Action")
    dep = store.next_id("Dependency")
    return Change(f"{a} now depends on {b} ({kind})",
                  _dependency(a, b, dep, kind, parse_value("int", lag)))


def unlink_ops(store: Store, a: str, b: str) -> list[Op]:
    edge = store.edge(a, "depends_on", b)
    if edge is None:
        raise CompileError(f"{a} does not depend on {b}")
    ops = [Op("remove_edge", a, "depends_on", b)]
    return ops + ([Op("retire", edge["via"])] if edge.get("via") else [])


def compile_retire(store: Store, ref: str, *types: str) -> Change:
    n = resolve(store, ref, *types)
    return Change(f"remove {n}: {title(store, n)}", [Op("retire", n)])


def compile_resource(store: Store, ref: str | None, fields: dict[str, Any]) -> Change:
    """Edit a resource, or create one when `ref` is None."""
    if ref is not None:
        return compile_edit(store, ref, fields, "Resource")
    spec = schema("Resource")
    if unknown := set(fields) - set(spec):
        raise CompileError(f"Resource has no field {sorted(unknown)[0]!r}. Fields: {', '.join(spec)}")
    new = store.next_id("Resource")
    values = {k: parse_value(spec[k].metadata["kind"], v) for k, v in fields.items()}
    return Change(f"add resource {new}: {fields.get('name', '')}", [Op("add_node", new, "Resource", values=values)])


# ---- typed JSON (LLM output, `hpu apply`) -------------------------------------------------------
def compile_json(raw: Any) -> Change:
    """Strict shape check for a change given as JSON; the ontology check follows on execution."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as err:
            raise CompileError(f"not valid JSON: {err}") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("ops"), list) or not raw["ops"]:
        raise CompileError("a change needs a non-empty 'ops' list")
    ops = []
    for i, o in enumerate(raw["ops"]):
        where = f"ops[{i}]"
        if not isinstance(o, dict):
            raise CompileError(f"{where} must be an object")
        if extra := set(o) - {"op", "id", "type", "dst", "values"}:
            raise CompileError(f"{where}: unknown keys {sorted(extra)}")
        if o.get("op") not in OP_KINDS:
            raise CompileError(f"{where}: op must be one of {', '.join(OP_KINDS)}")
        for key in ("id", "type", "dst"):
            if not isinstance(o.get(key, ""), str):
                raise CompileError(f"{where}.{key} must be text")
        if not o.get("id"):
            raise CompileError(f"{where}: missing 'id'")
        if not isinstance(o.get("values", {}), dict):
            raise CompileError(f"{where}.values must be an object")
        known = NODE_TYPES if o["op"] == "add_node" else EDGE_TYPES if "edge" in o["op"] else None
        if known is not None and o.get("type") not in known:
            raise CompileError(f"{where}: type must be one of {', '.join(known)}")
        ops.append(Op(o["op"], o["id"], o.get("type", ""), o.get("dst", ""), dict(o.get("values", {}))))
    return Change(str(raw.get("summary") or "typed change"), ops,
                  [str(n) for n in raw.get("notes", [])] if isinstance(raw.get("notes", []), list) else [])


# ---- natural language, deterministic grammar ------------------------------------------------------
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS |= {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE = rf"(?:end of |the end of )?(?:\d{{4}}-\d{{2}}-\d{{2}}|q[1-4](?: \d{{4}})?|(?:{_MONTH})(?: \d{{1,2}})?(?:,? \d{{4}})?)"
_AMOUNT = r"\$?\d[\d,]*(?:\.\d+)?\s*(?:[kmb]\b|%)?"
_SYNONYMS = {"revenue": {"arr"}, "sales": {"arr", "revenue"}, "reliability": {"uptime"},
             "signup": {"signups"}, "retention": {"nrr"}, "compliance": {"soc"}}
_STOP = set("""a an the our it its to of for by in on up down target goal objective deadline date move pull
push bring forward back out increase raise grow lower reduce cut set change double triple halve make and
then please end earlier later from""".split())


def parse_date(text: str, year: int) -> str:
    """ISO date, or a month / quarter, which mean their last day."""
    t = re.sub(r"^(the )?end of ", "", text.strip().lower())
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return t
    if m := re.fullmatch(r"q([1-4])(?: (\d{4}))?", t):
        month, day, y = int(m[1]) * 3, None, m[2]
    elif m := re.fullmatch(rf"({_MONTH})(?: (\d{{1,2}}))?(?:,? (\d{{4}}))?", t):
        month, day, y = _MONTHS[m[1]], m[2], m[3]
    else:
        raise CompileError(f"cannot read {text!r} as a date")
    y = int(y or year)
    try:
        return dt.date(y, month, int(day or calendar.monthrange(y, month)[1])).isoformat()
    except ValueError as err:
        raise CompileError(f"{text!r}: {err}") from None


def _find_objective(store: Store, text: str) -> tuple[str, list[str]]:
    """Resolve the objective a sentence talks about: by id, else by words and quarter."""
    objectives = store.ids("Objective")
    named = [o for o in objectives if re.search(rf"\b{re.escape(o)}\b", text, re.I)]
    if len(named) == 1:
        return named[0], []
    if len(named) > 1:
        raise CompileError(f"the request names several objectives ({', '.join(named)}); edit one at a time")
    low = text.lower()
    quarter = re.search(r"\bq([1-4])\b(?= )", re.sub(rf"\b(?:to|by) {_DATE}", " ", low))
    words = {w for w in re.findall(r"[a-z]+", re.sub(rf"\b(?:to|by) {_DATE}", " ", low))} - _STOP - {"q"}
    scored = []
    for o in objectives:
        f = store.node(o)["fields"]
        if quarter and (int(f["deadline"][5:7]) + 2) // 3 != int(quarter[1]):
            continue
        hay = f["statement"] + " " + " ".join(
            store.node(m)["fields"]["name"].replace("_", " ") for m, _ in store.out(o, "measured_by"))
        have = set(re.findall(r"[a-z]+", hay.lower()))
        matched = {w for w in words if w in have or _SYNONYMS.get(w, set()) & have}
        if matched or (quarter and not words):
            scored.append((len(matched), o, words - matched))
    best = max((s for s, _, _ in scored), default=0)
    top = [(o, miss) for s, o, miss in scored if s == best]
    if len(top) != 1:
        options = ", ".join(f"{o} ({store.node(o)['fields']['statement']})" for o, _ in top) \
            or ", ".join(objectives)
        raise CompileError(f"cannot tell which objective is meant. Candidates: {options}")
    o, missing = top[0]
    name = f"{o} ({store.node(o)['fields']['statement']})"
    if missing:  # a partial match may be the wrong objective, so do not guess
        raise CompileError(f"the closest objective is {name}, but it does not match "
                           f"{', '.join(sorted(missing))}. Use its id if that is the one you mean")
    return o, [f"read as {name}"]


def compile_nl(store: Store, text: str) -> Change:
    """A small rule-based grammar for target and deadline edits and removals. Every clause has
    to be understood, otherwise the whole request is rejected."""
    if m := re.fullmatch(r"\s*(?:remove|drop|delete|cancel) (?:the )?(?:action |task )?(A\d+)\.?\s*", text, re.I):
        return compile_retire(store, m[1], "Action")
    objective, notes = _find_objective(store, text)
    f = store.node(objective)["fields"]
    changes: dict[str, Any] = {}

    def put(name: str, value: Any) -> None:
        if name in changes:
            raise CompileError(f"the request sets {name} twice")
        changes[name] = value

    for clause in re.split(r"\s*(?:\band\b|;|,(?!\d)|\bthen\b)\s*", text.strip().rstrip(".").lower()):
        if not clause:
            continue
        understood = False
        if m := re.search(r"\b(double|triple|halve)\b", clause):
            put("target_value", {"double": "2x", "triple": "3x", "halve": "0.5x"}[m[1]])
            understood = True
        elif m := re.search(rf"\b(increase|raise|grow|lower|reduce|cut|decrease)\b.*\bby ({_AMOUNT})\s*$", clause):
            sign = 1 if m[1] in ("increase", "raise", "grow") else -1
            amount = m[2].strip()
            put("target_value", f"{'+' if sign > 0 else '-'}{amount}" if amount.endswith("%")
                else f["target_value"] + sign * parse_number(amount))
            understood = True
        elif m := re.search(rf"\b(?:target|increase|raise|grow|lower|reduce|cut|set|change)\b.*\bto ({_AMOUNT})(?=$| by )", clause):
            put("target_value", m[1].strip())
            understood = True
        if m := re.search(rf"\b(move|pull|push|bring|deadline|due|set|change|by)\b(.*?)\b(?:to |by )?({_DATE})\s*$", clause):
            date = parse_date(m[3], int(f["deadline"][:4]))
            if re.search(r"\b(up|forward|earlier|in)\b", m[2]) and date > f["deadline"]:
                raise CompileError(f"{date} is later than the current deadline {f['deadline']}, "
                                   "but the request says to move it earlier")
            put("deadline", date)
            understood = True
        if not understood:
            raise CompileError(f"did not understand {clause!r}. Try 'double', 'raise ... to 5M', "
                               "'move it to June', or use --set field=value")
    change = compile_edit(store, objective, changes, "Objective")
    change.notes = notes
    return change
