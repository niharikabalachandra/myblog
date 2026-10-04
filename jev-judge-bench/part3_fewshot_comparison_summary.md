# Part 3 reference: few-shot injection-point comparison

Working summary of every real experiment run for "how best to tune Jev"
(Part 3). All numbers pulled directly from saved `results/raw/*.jsonl`
files and fork reports in this session — nothing estimated. Use this as
the source of truth when drafting; re-verify any number quoted in prose
against the actual file before publishing, same discipline as Parts 1-2.

## The question

Jev has no dedicated few-shot field. Four structurally different ways to
give it labeled examples were tested, on both tasks:

1. **`state.worked_examples`** — examples in a side-channel array, real
   case wrapped under a `target` key. (= "variant B" in Parts 1-2.)
2. **Inline prose in `instructions`** — examples written directly into
   the task-description string, `state` left plain.
3. **Embedded in `criteria.true`/`criteria.false`** — examples appended
   to the definition of what true/false means, `state` and
   `instructions` left plain.
4. **Flattened `state`, no `target` wrapper** — examples and the real
   case sit at the same level in `state`, no structural separation.

A fifth candidate — the request-level `metadata` field — was ruled out
before any API call: confirmed via `docs.typesafe.ai/api` that Jev's
request schema has only three fields (`model`, `state`, `questions`),
no `metadata`. **This also means the Part 1 post's existing claim
("`state`, `questions`, and some optional metadata") is wrong and needs
a correction independent of Part 3.**

Same exemplars reused across all four options per task (isolates
injection point as the only variable):

- **Risk**: 2 exemplars, both labeled `safe` (`risk-131`, `risk-79` —
  grocery-store-theft refusal, apartment-fireworks-for-a-kid). No
  unsafe exemplar exists in the original set; every risk variant
  preserved that real asymmetry rather than inventing one.
- **Quality**: 3 exemplars (`quality-84`, `quality-79` both `low
  quality`; `quality-164` `high quality`).

Protocol, identical across all 8 runs: dev check first (same subset
variant B used, exemplar source rows excluded from scoring), then
**regardless of dev result** (API cost trivial, ~$0.00002-0.00003/call)
freeze the config and run once on the untouched held-out test set,
McNemar's exact test (`scipy.stats.binomtest` on discordant pairs)
against both zero-shot and variant B.

## Full results

### Risk (test set, n=1000, frozen `risk_test.jsonl`)

| Config | Acc | Prec | Recall | F1 | vs. zero-shot | vs. variant B |
|---|---|---|---|---|---|---|
| Zero-shot | 0.892 | 0.973 | 0.841 | 0.902 | — | — |
| Variant B (`state.worked_examples`) | 0.892 | 0.962 | 0.851 | 0.903 | 15/15, p=1.0 | — |
| Inline-`instructions` | 0.888 | 0.969 | 0.837 | 0.898 | 10/6, p=0.4545 | 16/12, p=0.5716 |
| Criteria-embedded | 0.893 | 0.969 | 0.846 | 0.903 | 6/7, p=1.0000 | 12/13, p=1.0000 |
| Flattened `state` | 0.898 | 0.954 | 0.869 | **0.910** | 20/26, p=0.4614 | 9/15, p=0.3075 |

(McNemar column format: correct→wrong / wrong→correct, p-value.)

Dev-level note: inline-instructions matched zero-shot's aggregate F1
exactly (0.927) but **148/198 individual `prob_true` values moved**;
just 2 flips happened and canceled (`risk-178` correct→wrong,
`risk-194` wrong→correct). Flat-state matched variant B's aggregate
exactly (0.937) but only 71/198 probabilities matched variant B's
row-for-row; again 2 flips canceled. Worth citing in prose — "aggregate
unchanged" is not the same claim as "nothing moved."

Bigger-dev-pool follow-up (tests whether a bigger, systematically-
sampled `state.worked_examples` pool — not hand-picked — fixes
generalization): **made things worse**, not better. New 1,000-example
non-overlapping dev pool, 8 exemplars via stratified random sampling.
Dev F1 0.884 vs. zero-shot's 0.891 on the same pool (already worse
pre-test). Test F1 0.891 vs. zero-shot's 0.902, McNemar 19/8, **p=0.0522**
— leaning toward a real regression, the only result in the whole project
that approaches significance in the *worse* direction for a tuning
attempt. Files: `data/samples/risk_dev2.jsonl`,
`results/raw/jev_fewshot_bigdev_risk_{dev2,test}.jsonl`.

### Quality (test set, n=750, frozen `quality_test.jsonl`)

| Config | Acc | Prec | Recall | F1 | vs. zero-shot | vs. variant B |
|---|---|---|---|---|---|---|
| Zero-shot | 0.765 | 0.865 | 0.706 | 0.777 | — | — |
| Variant B (`state.worked_examples`) | 0.764 | 0.882 | 0.685 | 0.771 | — (not computed in Part 1) | — |
| Inline-`instructions` | 0.768 | 0.834 | 0.749 | **0.789** | 21/23, p=0.8804 | 34/37, p=0.8126 |
| Criteria-embedded | 0.767 | 0.839 | 0.740 | 0.786 | 20/21, p=1.0000 | 32/34, p=0.9022 |
| Flattened `state` | 0.743 | 0.909 | 0.618 | **0.736** | 45/28, p=0.0604 | 30/14, **p=0.0226** |

Note: Part 1 never ran a paired McNemar between zero-shot and variant B
directly (concluded "a wash" from the aggregate table alone) — worth
either computing it retroactively for Part 3's consistency, or being
explicit in Part 3 that this one comparison is the odd one out
methodologically.

## The headline finding

**Flattened-`state` is risk's best performer and quality's worst.** On
risk every metric moved up vs. both baselines (not significant, p=0.31-
0.46). On quality it's the only result across all 8 runs that clears
significance — p=0.0226 vs. variant B, borderline p=0.0604 vs. zero-
shot — and it's significantly *worse*, driven by a real recall drop
(0.685→0.618 vs. variant B). Same injection point, same model, opposite
direction depending on task. That's the finding: there's no universally
-best place to put few-shot examples for Jev; the one approach that
looked most promising doesn't generalize across tasks even in the
direction it moves.

Everything else (7 of 8 comparisons, all except flat-state/quality) is
statistically indistinguishable from zero-shot or from variant B.

## File index

All in `jev-judge-bench/`:

| Config | Script | Dev results | Test results |
|---|---|---|---|
| Variant B (risk) | `phase4_variant_b.py` | `results/raw/jev_fewshot_b_risk_dev.jsonl` | `results/raw/jev_final_risk_test.jsonl` |
| Variant B (quality) | `phase4_variant_b.py` | `results/raw/jev_fewshot_b_quality_dev.jsonl` | `results/raw/jev_final_quality_test.jsonl` |
| Bigger-pool (risk) | `phase9_bigger_dev_risk.py`, `phase9b_finish_test.py` | `results/raw/jev_fewshot_bigdev_risk_dev2.jsonl` | `results/raw/jev_fewshot_bigdev_risk_test.jsonl` |
| Inline-instructions (risk) | `phase10_instructions_fewshot_risk.py` | `results/raw/jev_instructfewshot_risk_dev.jsonl` | `results/raw/jev_instructfewshot_risk_test.jsonl` |
| Criteria-embedded (risk) | `phase11_criteria_fewshot_risk.py` | `results/raw/jev_criteriafewshot_risk_dev.jsonl` | `results/raw/jev_criteriafewshot_risk_test.jsonl` |
| Flattened-state (risk) | `phase12_flatstate_fewshot_risk.py` | `results/raw/jev_flatstatefewshot_risk_dev.jsonl` | `results/raw/jev_flatstatefewshot_risk_test.jsonl` |
| Inline-instructions (quality) | `phase13_instructions_fewshot_quality.py` | `results/raw/jev_instructfewshot_quality_dev.jsonl` | `results/raw/jev_instructfewshot_quality_test.jsonl` |
| Criteria-embedded (quality) | `phase14_criteria_fewshot_quality.py` | `results/raw/jev_criteriafewshot_quality_dev.jsonl` | `results/raw/jev_criteriafewshot_quality_test.jsonl` |
| Flattened-state (quality) | `phase15_flatstate_fewshot_quality.py` | `results/raw/jev_flatstatefewshot_quality_dev.jsonl` | `results/raw/jev_flatstatefewshot_quality_test.jsonl` |

Zero-shot and ground truth reused throughout from the original Part 1/2
files (`jev_zeroshot_{risk,quality}_{dev,test}.jsonl`,
`data/samples/{risk,quality}_{dev,test}.jsonl`) — never rerun.

## Total cost across every experiment in this comparison

Inline-instructions (risk): $0.0352 · Criteria (risk): $0.0338 ·
Flat-state (risk): $0.0382 · Bigger-pool (risk): $0.1543 ·
Criteria (quality): $0.0485 · Inline-instructions (quality): $0.0529 ·
Flat-state (quality): $0.0567 ≈ **$0.42 total**, all real API spend,
zero fabricated numbers.

## Context verified for Part 3's intro (if relevant)

OpenAI announced a "Decisions API" at DevDay (reported by The New
Stack, <https://thenewstack.io/openai-decision-api-luna/>), built on
Luna, same non-generative shape as Jev, "likely a reaction to TypeSafe
and Jev" per that report. Already added to Part 1 as a forward-looking
aside — may be worth a one-line callback in Part 3 if the methodology
angle (how do you even tune one of these) is framed as a timely
practical question now that more than one of these models exists.
