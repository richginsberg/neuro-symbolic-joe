# Heuristic Processing Unit (HPU)

A business plan stored as a typed graph, and a deterministic engine that works out what breaks
when you edit it. A working prototype; the core needs no LLM and no network.

```
 NL / UI change ──► [Compiler]  ──typed Change──►  [HPU core: deterministic]
                    compiler.py                     store.py   chunked graph, delta log
                    schema checks,                  rules.py   rule table, constraints
                    entity resolution               impact.py  propagation, report
                          ▲                                 │
                          │ verifier reasons                │ ImpactReport
                    [Heuristic layer: templates or LLM] ◄───┘
                    heuristics.py   proposes typed changes, never commits
```

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python demo.py
.venv/bin/python -m pytest
```

```bash
.venv/bin/hpu init
.venv/bin/hpu change --objective O3 --set target_value=2x --set deadline=2027-06-30
.venv/bin/hpu add-objective --statement "Launch in EU" --metric arr --target 1.5M --deadline 2027-12-31
.venv/bin/hpu remove-action A12
.venv/bin/hpu propose                       # numbered repairs, each already checked
.venv/bin/hpu propose --apply-proposal 1
.venv/bin/hpu rollback CH0003
```

`change --nl "Double the Q3 enterprise revenue target and move it up to June"` does the same edit
in words. `change --element` edits anything else (`H1 --set holds=false`). Other commands: `summary`,
`status`, `add-plan`, `add-action`, `remove`, `link`, `unlink`, `set-date`, `apply`, `history`, `rules`,
`verify`, `export`. Every command takes `--json` and `--db`. State is in `.hpu/plan.db`.

```python
from hpu import HPU
hpu = HPU.load("data/seed_plan.json")
report = hpu.edit_objective("O3", target_value="2x", deadline="2027-06-30")
print(report.to_text())          # or report.to_dict()
hpu.rollback(report.change_id)
```

## Compression, compiler, target machine

- **Compression.** In prose, one commitment is restated in many places. Here it is one node with explicit
  edges, so an edit touches one place and its consequences are computed.
- **Compiler.** Flags, sentences and LLM output all become the same thing: a `Change`, a list of
  primitive ops (`set`, `add_node`, `add_edge`, ...). It is validated before anything commits. Unclear
  input is rejected, not guessed at.
- **Target machine.** The core executes a `Change`: it applies the ops, runs the rules, and reports. The
  same plan and change always give the same report.
- **Heuristic layer.** Works from the report and a detached copy of the affected subgraph. Its proposals go
  back through the compiler and the core, which refuses any that introduce a new hard problem and says why.

## Ontology

Node types: Intent, Strategy, Objective, Plan, Action, Constraint, Resource, Metric, Dependency, and
Assumption (added so that `assumes` has a typed target). Fields are in `hpu/ontology.py`, along with the
allowed endpoints and attributes of each edge type. Bad edits are rejected whole. When loading a file,
`--quarantine` sets bad elements aside instead.

Modelling choices worth knowing:

- An objective's metric is its `measured_by` edge. `--set target_metric=arr` rewires that edge.
- `supports` carries the action's planned `contribution` in metric units. Mark it `realized` once the
  metric's `current_value` includes it, or it is counted twice.
- `target_basis` is `absolute` (the metric reaches X) or `delta` (add X). If a new objective's target is
  already met by the current value, it is read as `delta`, and the report says so.
- Removing something leaves a tombstone, so dependents can say what they lost.

`data/seed_plan.json` is an FY27 B2B SaaS plan: 56 elements plus 13 dependency records.

## Rules

`hpu rules` prints the table with each rule in Horn style. Constraints are data:

```
usage(R1) <= 1200000        finish(A3) < start(A9)        target(O1) >= 100        holds(H2)
```

| Result | Cause |
|---|---|
| **invalid** | hard constraint broken, resource over-allocated or unavailable, precondition failed, upstream removed or invalid |
| **stale** | upstream stale or late, overdue, finishes after its objective's deadline, supports no active objective, plan's basis changed |
| **uncovered** | objective has no plan, no valid action in time, or too little planned contribution |

Every finding has a trace from the symptom to the root cause. When a budget or team is over its limit,
capacity goes to finished work first, then by objective priority, start date and id; only what does not
fit is flagged. An invalid action still holds its budget until someone removes it. Finished work is
never invalidated.

To add a rule, write a function with `@rule(...)` in `hpu/rules.py`. It becomes incremental automatically,
because its reads are recorded. It must respect the order: constraints and resources, actions, plans,
objectives.

## Locality

There is one chunk per objective subtree, plus `shared:core` and `shared:cross`. Each rule evaluation
records the facts it read; that record is the reverse dependency index. An edit re-evaluates the readers
of what changed, then their readers, until nothing changes. Only chunks with new content are written.

Measured by `demo.py` (double O3's target and move it to June; medians on one machine):

| Plan | Mode | Nodes evaluated | Chunks rewritten | Time |
|---|---|---|---|---|
| 69 nodes | incremental | 7 | 1 of 9 | 1.1 ms |
| | full | 69 | 1 of 9 | 4.5 ms |
| 681 nodes | incremental | 7 | 1 of 72 | 1.2 ms |
| | full | 681 | 1 of 72 | 47 ms |
| 2,721 nodes | incremental | 7 | 1 of 282 | 1.2 ms |
| | full | 2,721 | 1 of 282 | 258 ms |

The larger plans are independent copies of the seed, which suits locality. A densely connected plan, or a
widely shared resource, has a larger affected set. `tests/test_equivalence.py` applies random edit
sequences in both modes and requires identical reports, chunk hashes and versions after every step.

## Optional LLM

Set `HPU_LLM_MODEL`, and `HPU_LLM_BASE_URL` for anything other than a local Ollama
(`HPU_LLM_API_KEY` if needed). Then use `hpu propose --llm` or `hpu change --nl "..." --llm`. This sends
plan content to that endpoint. Verifier errors are fed back for up to three rounds. Tests use scripted
replies and a local stub server; no real model has been tried.

## Limits

- Each CLI call loads the plan and rebuilds the index in memory, so it costs a full pass. The locality
  figures cover the edit itself; a long-lived `HPU` object gets the full benefit.
- The built-in language grammar covers target edits, deadline edits and removing an action, in English.
- Contributions add up linearly and are only as good as the estimates entered.
- Template repairs are simple. "Accepted" means valid and not harmful, not that it is a good decision.
- One writer at a time: a second process that saves over newer work is refused.

## Research grounding

Design references, not reimplementations.

| Idea used here | Source |
|---|---|
| Generator plus external verifiers | [LLM-Modulo, 2024](https://arxiv.org/abs/2402.01817); [travel planning case study, 2024](https://arxiv.org/abs/2405.20625) |
| Translate language into a formal plan, solve symbolically | [LLM+P, 2023](https://arxiv.org/abs/2304.11477) |
| Ontology-constrained graph construction | [Text2KGBench, ISWC 2023](https://arxiv.org/abs/2308.02357) |
| Compression into named, reusable structure | [LILO, ICLR 2024](https://arxiv.org/abs/2310.19791) |
| Hierarchical plans with LLM heuristics | [HTN planning, 2026](https://arxiv.org/abs/2605.07707) |
| Symbolic consistency over beliefs | [BeliefBank, EMNLP 2021](https://arxiv.org/abs/2109.14723) |
| Knowledge edits with rollback | [OneEdit, 2024](https://arxiv.org/abs/2409.07497) |
| Change history over a graph | [Zep, 2025](https://arxiv.org/abs/2501.13956) |
| Independent validation, dependency tracking, transactions | [SagaLLM, 2025](https://arxiv.org/abs/2503.11951) |
| Formal verification of LLM-assisted plans | [VeriPlan, 2025](https://arxiv.org/abs/2502.17898); [plan verification case study, 2025](https://arxiv.org/abs/2510.03469) |

See `DESIGN.md` for the design note.
