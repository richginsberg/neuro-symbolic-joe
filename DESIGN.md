# Design note: Heuristic Processing Unit (HPU)

## Framing
| Idea | Where it lives |
|---|---|
| **Compression**: one node per commitment, consequences computed rather than re-read | `ontology.py`, `store.py` |
| **Compiler**: UI / NL / LLM text becomes a typed, validated `Change` | `compiler.py` |
| **Target machine**: deterministic execution of a `Change` | `rules.py`, `impact.py` |
| **Heuristic layer**: proposes typed changes, never commits | `heuristics.py` |

## Ontology
The nine requested node types plus `Assumption` (`statement`, `holds`), because the
`assumes` edge needs a typed target. Choices that keep each fact in one place:

- An objective's target metric is the `measured_by` edge. `target_metric` is accepted as
  input and compiled to that edge; it is not stored a second time.
- A `Dependency` node holds the *kind* and lag; the `depends_on` edge holds the endpoints
  and points to it with `via`.
- Authored `status` (what people say) is separate from derived findings (what the rules say).
- Removing something *retires* it (tombstone). Its dependents can then report that their
  upstream was removed, and the edit touches one node.

## Chunking
`obj:<id>` holds an objective and the plans, actions, metrics, resources, constraints and
assumptions used only by it. `shared:core` holds intent and strategy; `shared:cross` holds
anything used by several objectives. An edge lives with its source node. Placement is
decided on insertion and then stays put. A chunk has a content hash and a version, and
includes its nodes' derived findings.

## Rules
A table of `Rule(id, node_type, horn, fn)`. `horn` is a readable statement of the rule,
`fn` the executable predicate. Business constraints are data: expressions such as
`usage(R1) <= 1200000` or `finish(A3) < start(A9)`, parsed by a small grammar (no `eval`).

Derived facts flow one way: constraints and resources -> actions (along acyclic
`depends_on`) -> plans -> objectives. Constraint and resource rules read authored data only,
so an invalid action does not free its budget. Without that, results could oscillate.

## Impact algorithm
1. Apply the change atomically; collect the fact keys that changed, e.g. `(f, O3, deadline)`.
2. Look up who read those keys on their last evaluation (the reverse dependency index).
3. Re-evaluate them in `(type rank, id)` order, recording their new reads.
4. If a node's findings changed, its readers are queued too. Repeat until the queue is empty.
5. Rewrite only chunks whose content hash changed; append the change to the log.

The derived-read graph is acyclic (cycles are rejected on write), so there is one fixpoint
and incremental results must equal a full recompute. The tests check this with random edits.

## Interface
`HPU` (Python) and `hpu` (CLI) both return an `ImpactReport` (text or JSON). User edits
commit even when they break things: the report is the point. Proposals are held to a higher
bar: one that introduces a new hard problem is refused, with reasons.

## Modules
`ontology` schema · `expr` constraint language · `store` graph, chunks, SQLite, log ·
`rules` rule table · `impact` engine and report · `compiler` front-end · `heuristics`
proposers · `api` the `HPU` facade · `cli` · `scale` synthetic large plans
