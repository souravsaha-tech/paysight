# PaySight

Reference implementation and reproducible benchmark for the paper
**"PaySight: Model-Agnostic Governance for LLM Query Planning over High-Volume Banking Payment Data"**
(submitted to IEEE ICMI 2027).

PaySight lets analysts investigate distributed payment data in natural language
without letting a language model touch financial systems. The LLM proposes a structured
query plan; deterministic services validate it, compile it into parameterized read-only SQL,
and classify unmatched payments using ingestion watermarks, ISO 20022 status evidence and
identifier lineage.

**Model-agnostic by design.** Every decision that changes an answer (validation, access control,
exception classification) is made outside the model, so the same checks apply whichever LLM
produces the plan, and they are tested in this repository with no LLM in the loop: the gateway is
driven by single and compound plan errors, hostile plan variants, boundary cases and a stochastic
adversarial planner, and every query it admits is examined by an independent, parser-based checker
of selected SQL safety invariants. The results show robustness within this threat model, not a
formal guarantee for arbitrary inputs.

**Data.** All data is synthetic, produced by the generator in `paysight/generator.py`. It mirrors the
structure of production payment flows (ISO 20022 pacs.008 instructions, pacs.002 status reports,
camt.054-style settlement notifications, three scheme settlement windows) and the operational
failure modes payment teams encounter. No real bank or customer data is used.

## What is in the repository

| Path | Contents |
|---|---|
| `paysight/generator.py` | Synthetic ISO 20022-style payment chain: payments, pacs.002-style status reports, settlements, identifier registry, incidents; ingestion lag, stragglers, outages, injected defects; ground truth kept separately |
| `paysight/catalog.yaml`, `paysight/catalog.py` | Semantic catalog: 5 entities, 4 approved relationships, business definitions, processing windows, roles, limits |
| `paysight/gateway.py` | Validation gateway (rules V1–V5, including plan well-formedness and value typing) and plan-to-SQL compiler with bound parameters |
| `paysight/temporal.py` | Algorithm 1 (set-oriented SQL), a row-by-row Python reference, watermark, baselines |
| `paysight/dq.py` | Five declarative data-quality rules |
| `paysight/questions.py`, `data/questions.json` | 201 natural-language questions with gold plans and the eight plan mutations |
| `paysight/metrics.py` | Per-class precision/recall, macro-F1, false and missed exceptions |
| `experiments/run_all.py` | Reproduces every number in the paper; writes JSON to `results/` |
| `experiments/make_figures.py` | Draws Fig. 2 of the paper into `figures/` |
| `experiments/stress.py` | Model-agnostic stress test: compound plan errors, hostile variants, a stochastic adversarial planner and an independent SQL invariant checker |
| `experiments/llm_eval.py` | Harness for measuring a chosen LLM's planning accuracy (see below) |
| `tests/` | Unit tests (SQL vs. reference equivalence, rules, gateway, read-only, parameter binding) |
| `results/` | The JSON results reported in the paper |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11+ (paper: 3.13)
pip install -r requirements.txt
pytest -q                                              # about 2 s
python -m experiments.run_all all                      # about 25 min on 2 vCPUs / 7 GB RAM
```

Set `PAYSIGHT_TMP` to choose where the temporary DuckDB files go (default: the system temp directory).
The 5-million-payment scalability run needs about 6 GB of RAM.

## Mapping to the paper

| Paper | Command | Output |
|---|---|---|
| Tables I and II (classification, 1M payments, 3 seeds) | `run_all classification` | `results/classification.json` |
| Table III (ablation, incl. the former match-first order) | `run_all classification` | `results/classification.json` (`no_*`, `match_first` entries) |
| Watermark without status reports | `run_all without_status` | `results/without_status.json` |
| Batch scheme without ACSC reports | `run_all batch_status` | `results/batch_status.json` |
| Sensitivity analysis, Fig. 2 | `run_all sensitivity`, then `python -m experiments.make_figures` | `results/sensitivity.json`, `figures/fig2_sensitivity.png` |
| Table IV and gateway, mutation and policy tests | `run_all gateway` | `results/gateway.json` |
| Table V (model-agnostic stress test) | `run_all planner_agnostic` | `results/planner_agnostic.json` |
| Stress test against the previous gateway release | `python -m experiments.stress experiments/baselines/gateway_prev.py` | `results/planner_agnostic_prior_gateway.json` |
| Table VI (scalability) | `run_all scalability` | `results/scalability.json` |
| LLM harness self-test (Section VII) | `python -m experiments.llm_eval --provider oracle` | `results/harness_selftest_oracle.json` |
| SQL vs. reference agreement | `run_all equivalence` | `results/equivalence.json` |
| Data-quality rules | `run_all dq` | `results/data_quality.json` |

Timing numbers depend on hardware; all other numbers are deterministic for a given seed.

## Headline results (1M payments, mean of 3 seeds)

| Scenario / method | Macro-F1 | False exceptions | Missed exceptions |
|---|---|---|---|
| Healthy: naive rule | 0.313 | 2,846 | 0 |
| Healthy: Algorithm 1 | 0.972 | 0 | 301 |
| 3-hour outage: naive rule | 0.205 | 28,073 | 0 |
| 3-hour outage: Algorithm 1 | 0.973 | 34 | 493 |

The validation gateway accepted all 181 valid gold plans and rejected all 1,292 plans of the
mutation suite, each under the expected rule.

## Model-agnostic stress test (no LLM in the loop)

| Workload | Plans | Admitted | Admitted plans violating an invariant |
|---|---|---|---|
| Compound errors, every pair of mutations | 4,068 | 0 | 0 |
| Compound errors, all applicable mutations at once | 181 | 0 | 0 |
| Hostile well-formed variants (injection strings, shifted windows, random roles) | 3,620 | 3,382 | 0 |
| Boundary cases (each rule at or just past its limit) | 11 | 0 | 0 |
| Stochastic adversarial planner (seed 2027) | 100,000 | 4,179 | 0 |
| **Total** | **107,880** | **7,561** | **0** |

Of the 3,382 admitted hostile variants, 2,412 carry an injection string; the others have no
text-valued filter to inject into.

No plan raised an unhandled exception and no admitted plan failed at execution. An independent,
parser-based checker of selected SQL safety invariants examines the compiled SQL with DuckDB's own
parser (`json_serialize_sql`) rather than the gateway's code: a single SELECT; catalog tables and
columns only; JOIN conditions only along approved relationships; no inlined string literal; no
personal column for roles without that right, and the presence of a role's mandatory row filter; a
bound row limit within the maximum. It is not a complete authorization engine: it checks that a row
filter's field and value are present rather than its full semantics, and it bounds rows returned,
not computation, memory or execution time.

Run against the previous gateway release (kept in `experiments/baselines/gateway_prev.py`), the
same planner produced 1,953 unhandled exceptions, 2,374 admitted queries that failed at execution
and 206 admitted queries that broke an invariant, including an aggregate alias that was inlined
into SQL and returned debtor names to the analyst role. Pre-submission review then found seven
boundary inputs outside the planner's grammar (offset timestamps, a malformed HAVING target, a range
just over seven days, aggregates over the column limit, an anti-join path over the join limit, a
projection inconsistent with its grouping, a large-table scan through a small root). All of these
are now rejected, are part of the boundary suite and are generated by the grammar; regression tests
are in `tests/test_pdc.py`.

These results show robustness within the evaluated threat model, not a formal guarantee for
arbitrary inputs; they complement, and do not replace, an institution's own security testing.

**Prototype scope.** The repository implements the canonical model, semantic catalog, identifier
registry, plan validation and compilation, Algorithm 1, the data-quality rules, the stress test and
an LLM harness. Production connectors, a retrieval service, document-level authorization, a
persistent audit service and statement timeouts belong to the target architecture (Fig. 1) and are
not implemented here.

Algorithm 1 checks an authoritative RJCT status before attribute matching and defers a
rejection that also has a unique orphan match as conflicting evidence. Compared with matching
first (`order="match_first"`), this halves missed exceptions (815 to 493 in the outage) with
no additional false exceptions.

The settlement watermark is a conservative empirical estimate of source completeness, not a
guarantee; production deployments can tighten it with partition health, sequence gaps or
batch-completion markers.

## Experimental LLM harness (not used for the paper's results)

The paper evaluates the governance layer, whose guarantees do not depend on the model. How often a
particular model's plan answers the intended question depends on that model, its version and its
prompt, so it is measured per deployment. `experiments/llm_eval.py` runs the 201-question workload
through any supported LLM under three configurations, so the governed design can be compared with
a conventional baseline:

| Configuration | What the LLM sees | What runs |
|---|---|---|
| `sql` | Physical schema (tables, columns, types) | The LLM's SQL, on the read-only connection |
| `plan_nocat` | Entities and columns, no relationships or definitions | The LLM's plan, through the gateway |
| `paysight` | The full semantic catalog | The LLM's plan, through the gateway |

Every configuration gets the same question, the same role restriction and up to two
regenerations with the error message. Reported per configuration: first-attempt validity,
validity after retries, execution accuracy against the gold result, valid-but-wrong answers,
abstentions, personal-data requests blocked (of 20) and median / p95 end-to-end latency
including the LLM calls.

Linux / macOS:

```bash
pip install anthropic openai
export ANTHROPIC_API_KEY=...            # and/or OPENAI_API_KEY=...
python -m experiments.llm_eval --provider oracle                     # self-test, no key needed
python -m experiments.llm_eval --provider anthropic --model <model-id> --limit 10   # quick check
python -m experiments.llm_eval --provider anthropic --model <model-id>
python -m experiments.llm_eval --provider openai --model <model-id>
```

Windows (PowerShell):

```powershell
pip install anthropic openai
$env:ANTHROPIC_API_KEY = "..."          # and/or $env:OPENAI_API_KEY = "..."
python -m experiments.llm_eval --provider anthropic --model <model-id>
```

Each run prints a summary table and writes `results/llm_eval_<provider>_<model>.json`
with per-question details. The oracle self-test calls no LLM: it substitutes the gold plans for the
model to verify prompting, parsing, retries, execution and scoring end to end, must score 181/181
and 20/20 in every configuration, and is written to `results/harness_selftest_oracle.json`. It is a
pipeline check, not an accuracy result. The default database has 200,000 payments so that every gold
result fits the 10,000-row plan limit.

## Expected variation

All counts (classification results, mutation and stress-test outcomes, data-quality results) are
deterministic for a given seed and identical across machines. Timings (Algorithm 1 and rule run
times, query latency, gateway share of query time, throughput) depend on hardware and load; the
paper's figures were measured on a cloud VM with 2 vCPUs and 7 GB RAM, Python 3.13, Linux.

## Limitations

- The benchmark is synthetic. Scheme mix, settlement windows (5 min, 2 h, 24 h), failure rates and
  ingestion lags are benchmark assumptions that mirror production flows, not data from a bank.
- Algorithm 1 favours precision over recall: it defers uncertain cases (about 530 unresolved per
  scenario at 1M payments) and misses some true exceptions (301 healthy, 493 outage).
- The stress test shows robustness within its threat model (grammar plus boundary cases), not a
  formal guarantee for arbitrary inputs; the SQL checker covers selected invariants.
- This is a research prototype, not a production system (see "Prototype scope" above).
- The paper reports no planning-accuracy results for specific LLMs.

## License

MIT. See `LICENSE`.
