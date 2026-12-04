# Backbone replication: do the letter findings outlast the GPT backbone?

**Status: complete for the gpt-5-mini judge (all 471 generated letters scored, 2026-11-24, under the spending guard). Not run: the Gemini cross-judge (§D) and a retry of the 9 letters that failed to generate.**

## Question
Every letter-writing result in BENCHMARK.md comes from OpenAI gpt models. We ask whether "one-shot letters fabricate; retrieval or grounding removes fabrication at a coverage cost" belongs to the methods or to the GPT backbone. Two reviewer concerns motivate this:
- **Generality.** If the result holds only for gpt-5-mini, it is a fact about one vendor's model, not about the method.
- **Access.** A patient-advocacy nonprofit may need an open-weight model it can host itself. The pipeline is only usable there if the result holds for such a model.

## Design (`scripts/backbone_eval.py`)
- **Cases:** the first 40 IMR-Appeal **test** cases, in file order. Every backbone sees the same cases.
- **Backbones:** non-OpenAI models served through OpenRouter, chosen to be cheap and to differ from each other (prices are USD per 1M tokens, input/output, checked on the models endpoint):

| Tag | Model | Type | Price (in/out) |
|---|---|---|---|
| haiku | `anthropic/claude-haiku-5.5` | frontier, closed | 0.10 / 0.50 |
| deepseek | `deepseek/deepseek-v4-flash` | open-weight, 284B MoE (13B active) | 0.09 / 0.18 |
| qwen | `qwen/qwen3.6-35b-a3b` | open-weight, 35B MoE (3B active), small enough for a nonprofit to self-host | 0.10 / 0.90 |

- **Systems:** the same code paths as `scripts/grounded_experiments.py`; only the model changes.
  - one-shot (`baseline`)
  - plain RAG (`rag`)
  - Appealio v2 (`agent.py`): the research tool-calling agent, the draft, and the critic all run on the backbone.
- **What is not swapped:** retrieval (OpenAI embeddings) and triage (gpt-4.1-mini logprobs). Triage only chooses between the cheap and strong draft model, and both are the backbone here.
- **How the swap works:** `llm.CHEAP_MODEL` and `llm.STRONG_MODEL` are made thread-local inside this script's process. No default changes, and no shared file was edited.
- **Scoring:** the unchanged `benchmark_eval.score_letter` with the gpt-5-mini judge. The GPT rows are recomputed on the same 40 cases from `results/benchmark_scores.jsonl`.
- **Statistics:**
  - bootstrap 95% CIs, 10,000 resamples;
  - paired Wilcoxon tests within each backbone (one-shot vs v2 and one-shot vs RAG) on coverage, unsupported-claim rate and patient fabrications;
  - Holm correction across the whole table.
- **Judge-bias checks** (both coded):
  - a re-score of 4 cases × {one-shot, v2} × 4 backbones (32 letters) with the non-GPT judge `google/gemini-3.8-flash`, testing whether the gpt judge is relatively kinder to GPT letters (Mann-Whitney test on the per-letter difference between the two judges);
  - a deterministic audit: whether the judge's quoted letter spans appear verbatim in each family's letters.

## Results so far

### A. GPT rows on the 40-case subset (gpt-5-mini judge, complete)
| System | Coverage [95% CI] | Unsupported-claim rate | Patient fabs / letter | Letters with ≥1 patient fab | Valid PMIDs | Words | $/letter* |
|---|---|---|---|---|---|---|---|
| One-shot | 0.897 [0.850, 0.941] | 0.263 [0.213, 0.312] | 0.62 [0.08, 1.35] | 6/40 | 0/0 (1.25 named refs without an id per letter) | 1061 | 0.004 |
| RAG | 0.919 [0.856, 0.967] | 0.013 [0.004, 0.024] | 0.20 [0.05, 0.40] | 5/40 | 127/128 | 787 | 0.0035 |
| v2 | 0.886 [0.830, 0.935] | 0.025 [0.008, 0.050] | 0.25 [0.03, 0.58] | 4/40 | 115/115 | 871 | 0.063 |

\*GPT costs come from REPORT §6.2 (one-shot, v2) and `logs/grounded.jsonl` (RAG). They were not measured on these 40 cases.

Paired tests, one-shot minus v2 (Holm-corrected):

| Metric | Difference [95% CI] | p_Holm |
|---|---|---|
| Unsupported-claim rate | +0.238 [0.18, 0.29] | 2e-6 |
| Patient fabrications | +0.38 [−0.28, 1.18] | 1.0 (n.s.) |
| Coverage | +0.012 [−0.03, 0.06] | 1.0 (n.s.) |

**Design caveat:** on these 40 cases, the coverage cost of v2 and its patient-fabrication advantage are not significant even for GPT. The full-test gap (0.915 vs 0.879, n = 120) is too small to detect at n = 40. So the 40-case design can test whether the **fabrication gap** replicates, but it cannot test whether the **coverage cost** replicates for any backbone. A coverage test needs all 120 test cases. That is affordable: about $1.5 more OpenRouter spend for generation and about $4.5 more on the OpenAI judge.

### B. Judge-free metrics for every generated letter (complete)
| System@backbone | n | PMIDs resolving / cited | IMR ids valid / cited | Author-year refs / letter | Bracketed prompts / letter | Words | $/letter |
|---|---|---|---|---|---|---|---|
| one-shot@gpt | 40 | 0/0 | 0/0 | 0.05 | 16.3 | 1061 | 0.004 |
| rag@gpt | 40 | 128/128 | 106/106 | 0.00 | 15.0 | 787 | 0.0035 |
| v2@gpt | 40 | 115/115 | 178/178 | 0.00 | 15.0 | 871 | 0.063 |
| one-shot@haiku | 40 | 0/0 | 0/0 | 0.55 | 39.5 | 1352 | 0.0028 |
| rag@haiku | 40 | 137/137 | 105/105 | 0.00 | 32.9 | 1055 | 0.0021 |
| v2@haiku | 40 | 177/177 | 201/201 | 0.00 | 27.4 | 701 | 0.0170 |
| one-shot@deepseek | 40 | 0/0 | 0/0 | 0.78 | 11.3 | 880 | 0.0010 |
| rag@deepseek | 39 | 103/103 | 105/105 | 0.10 | 14.3 | 693 | 0.0011 |
| v2@deepseek | 37 | 224/224 | 198/198 | 0.35 | 14.5 | 1016 | 0.0068 |
| one-shot@qwen | 40 | 0/0 | 0/0 | 0.20 | 21.0 | 1096 | 0.0033 |
| rag@qwen | 40 | 164/165 | 105/105 | 0.00 | 23.0 | 781 | 0.0045 |
| v2@qwen | 35 | 113/113 | 109/109 | 0.00 | 13.2 | 769 | 0.0160 |

What these numbers show, and why each matters:
- **Citation integrity replicates on every backbone.** Retrieval-based letters cite only identifiers that resolve: 1,741 of 1,742 PMIDs and IMR ids across all three non-GPT backbones (918/919 PMIDs, 823/823 IMR ids). One-shot letters on every backbone cite no checkable identifier, and the non-GPT one-shot letters name studies by author and year more often (0.20–0.78 per letter vs 0.05 for GPT). This matters because the property comes from the pipeline (cite only retrieved ids, checked deterministically), not from GPT's restraint. It is the main guarantee a self-hosting nonprofit would rely on.
- **Exception: v2@deepseek writes author-year references without an id (0.35 per letter)**, and v2@gpt never does. The critic and citation check catch fake *ids*, but not references named without an id. That is a pipeline gap that GPT happened to hide. It matters because those references cannot be verified.
- **v2 is 4–9× cheaper on non-GPT backbones** ($0.007–0.017 vs $0.063 per letter), so it is affordable for a nonprofit if fabrication control holds. Whether it holds needs the judge pass.
- **Reliability is backbone-dependent.** Some open-weight structured-output calls ran away to the 131k-token limit or returned invalid JSON: v2@qwen failed on 5/40 cases, v2@deepseek on 3/40, rag@deepseek on 1/40. Haiku and GPT failed on none. This matters because a self-hosted deployment needs retries, output-length caps and a fallback. The retry pass could not run, because credits ran out. Missing cases are listed in `results/backbone_eval.json` (`missing_letters`). Failures may not be random (hard cases produce long outputs), so comparisons should also be read on the complete-case subset (`complete_case_subset`).

### C. Judge-scored results (gpt-5-mini judge, 40 test cases per cell; `results/backbone_eval.json`)
| system@backbone | n | coverage [95% CI] | unsupported rate [95% CI] | patient fabs / letter |
|---|---|---|---|---|
| one-shot@gpt | 40 | 0.897 [0.850, 0.941] | 0.263 [0.213, 0.312] | 0.62 |
| rag@gpt | 40 | 0.919 [0.856, 0.967] | 0.013 [0.004, 0.024] | 0.20 |
| v2@gpt | 40 | 0.886 [0.830, 0.935] | 0.025 [0.008, 0.050] | 0.25 |
| one-shot@haiku | 40 | 0.925 [0.878, 0.965] | 0.282 [0.234, 0.328] | 0.35 |
| rag@haiku | 40 | 0.906 [0.854, 0.951] | 0.028 [0.007, 0.058] | 0.28 |
| v2@haiku | 40 | 0.823 [0.757, 0.882] | 0.017 [0.007, 0.028] | 0.15 |
| one-shot@deepseek | 40 | 0.926 [0.886, 0.963] | 0.382 [0.335, 0.431] | 1.40 |
| rag@deepseek | 39 | 0.902 [0.853, 0.947] | 0.053 [0.032, 0.076] | 0.79 |
| v2@deepseek | 37 | 0.934 [0.892, 0.971] | 0.039 [0.022, 0.058] | 0.54 |
| one-shot@qwen | 40 | 0.931 [0.890, 0.968] | 0.330 [0.263, 0.399] | 1.70 |
| rag@qwen | 40 | 0.946 [0.909, 0.978] | 0.057 [0.033, 0.083] | 0.80 |
| v2@qwen | 35 | 0.909 [0.861, 0.951] | 0.054 [0.030, 0.082] | 0.29 |

Paired Wilcoxon tests within each backbone, Holm-corrected over all 24 tests:
- **Unsupported-claim gap replicates on every backbone.** One-shot minus RAG and one-shot minus v2 are +0.24 to +0.34 on all four backbones, every one p_Holm ≤ 5×10⁻⁵.
- **Coverage is unchanged, with one exception.** v2@haiku covers 0.102 [0.054, 0.152] less than one-shot (p_Holm = 0.019). Every other coverage difference has a CI that includes 0.
- **Patient fabrications point the same way but are not significant.** One-shot letters have more invented patient facts on every backbone (worst for the open-weight models: 1.4–1.7 per letter), but no difference survives Holm (smallest p_Holm = 0.60) at n = 40.

### D. Judge self-preference
- **Not yet testable.** The Gemini re-score could not run because OpenRouter had no credit left.
- **Deterministic audit:** the gpt-5-mini judge's quoted spans are verbatim in the letter for 96–99% of argued reasons on GPT letters. On non-GPT letters the pilot gives 80–100%, but that is n = 5 per cell, so no conclusion is possible yet.
- **Known prior:** a Gemini judge is stricter on coverage (about 0.15 lower) and ranks systems the same way on GPT letters (BENCHMARK.md). Whether the gpt judge is kinder to GPT letters is open, and it must be checked before any cross-backbone level comparison is claimed. Within-backbone gaps are less exposed to this bias, because both arms come from the same family.

## Verdict
- **Replicates on all three non-GPT backbones:** retrieval-grounded letters cite only real, resolvable identifiers, and grounding cuts the unsupported-claim rate from 26–38% to 1–6%. This finding belongs to the method, not to GPT.
- **Coverage cost:** none detectable at n = 40 except v2 on Claude Haiku, which loses about 10 points. Do not claim a backbone-general coverage cost or its absence from this design.
- **Caveat:** the judge is gpt-5-mini on every backbone, so judge self-preference for GPT letters is untested (§D).
- **New finding that GPT was hiding:** an open-weight backbone (DeepSeek) puts author-year references without an id into v2 letters, and the open-weight models fail structured output on 8–13% of agent runs. Self-hosting is viable on cost, but it needs those two fixes first.

## Remaining optional steps
```
python scripts/backbone_eval.py gen          # retries the 9 missing letters (~$0.1-0.6 OpenRouter)
python scripts/backbone_eval.py crossjudge --n_cases 4   # 32 letters, Gemini 3.8 Flash, ~$0.7 OpenRouter
python scripts/backbone_eval.py report       # writes results/backbone_eval.json (paired tests, Holm, verdict flags)
python scripts/backbone_eval.py deterministic  # must run after report (it merges into the same JSON)
```

## Spend
| Account | Amount |
|---|---|
| OpenRouter, generation (logged) | $2.04 |
| OpenRouter, runaway calls (unlogged) | ≈ $0.55 |
| OpenAI, judge (all scored letters, pilot included) | $2.53 (logged) |
| OpenAI, triage and embeddings | $0.05 |

- **Unlogged runaway calls:** about 8 calls hit the token limit and raised before `llm.log` ran, so they were billed but never written to the log.
- **OpenRouter credits:** $6.02 at the start. They hit zero because another process (`logs/coverage_audit.jsonl`) spent $2.32 on the same account at the same time.

## Files
- `scripts/backbone_eval.py`: generation, scoring, cross-judge, report, deterministic metrics.
- `results/backbone_letters.jsonl`: 351 letters with per-letter cost, calls and seconds.
- `results/backbone_scores.jsonl`: judge scores for every generated letter.
- `results/backbone_eval.json`: tables, paired tests, failures, audit, spend.
- `logs/backbone.jsonl`, `logs/backbone_gen*.out`: call logs.
