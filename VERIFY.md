# Generation you can verify: a formal spec and repair loop for appeal letters (Lecture 8)

**Code:** `appealio/verify.py` (spec, checker, repair loop) and `scripts/verify_eval.py` (`run | score | confirm | stability | gaps | report`).
**Results:** `results/verify_eval.json`. Per-letter rounds are in `results/verify_runs.jsonl`, judge scores of repaired letters in `results/verify_scores.jsonl`, and the spec-gap letters in `results/verify_gaps.json`.

## Method
Lecture 8's loop is: write a spec, generate, run a verifier, feed its counterexamples back to the LLM, repair, and verify again. Here the generated program is an appeal letter. The verifier never reads free text directly; it checks a formal spec over typed data.

1. **Formalize the case (once per case).** gpt-5-mini turns the case file into typed facts: diagnosis, treatment tried, finding, demographic or plan. Each fact carries a verbatim case-file span, numeric or temporal *quantities* (`bmi = 37.7 kg/m2`, `conservative_mgmt_start_date = 2022`, `duration > 6 months`) and *orderings*. The age bucket comes from the case metadata.
2. **Formalize the letter.** gpt-5-mini lists every claim about the patient. Each claim gets: a conditional flag, the case-file span it says supports it, and typed quantities and orderings that reuse the case's variable names. It also returns the requested service, the denial type addressed, and verbatim spans for the required sections.
3. **Check (deterministic Python plus z3).** Each span the LLM supplies is checked again against the source text. The LLM proposes witnesses and the checker verifies them.
4. **Repair.** Violations are written out as counterexamples, for example: *"asserts age_years = 62, which the case file does not entail (z3 counterexample consistent with every case fact: age_years = 51)"*. The LLM returns **find/replace edits**, and the edits are applied deterministically. The loop then verifies again, for at most k = 3 repair rounds.

## Spec (requires / ensures)
```
spec FaithfulAppeal(case, letter)
  requires R1  each typed case fact is witnessed by a verbatim case-file span (unwitnessed facts are dropped)
  requires R2  the case names a requested service
  ensures  E1  every asserted patient claim is entailed by the case:
               a) its support span is in the case file;  b) every number in it is a case-file number;
               c) no intensity qualifier (severe, refractory, failed, multiple, persistent...) absent from the case;
               d) z3: UNSAT(case_constraints AND NOT claim) for each quantity/ordering it asserts
                  (durations normalised to months; X_duration = 12*(X_end - X_start); dated events ordered by date)
  ensures  E2  every PMID resolves (pubmed_cache / esummary), no PMID listed twice in a reference list;
               every IMR id is a real 2001-23 decision and not the case under appeal
  ensures  E3  requested service named in the letter matches the case's
  ensures  E4  the letter addresses the case's actual denial type (MN / experimental / urgent care)
  ensures  E5  no PHI patterns (email, SSN, phone, calendar date, labelled member/claim id, "Patient: First Last")
  ensures  E6  sections present: opening request, clinical facts, standard/evidence argument, denial rebuttal, closing request
  frame    E7  a repair may remove only citations E2 flagged (Dafny's `modifies`; proven in real Dafny, see below)
```
**Why z3:** a claim that follows from the case only through arithmetic is checked as entailment, not string match. "6 months of therapy" follows from "more than two years"; "62-year-old" does not follow from the age bucket 51–64. When a claim fails, z3 returns a case-consistent model, and that model is the counterexample the repair prompt receives.

**Why E7 and the edit format exist:** the first repair design asked the LLM to return the whole letter, and it silently dropped valid citations. On 39 v2 letters, valid PMIDs fell from 2.9 to 1.7 per letter, and the judge's unsupported-claim rate rose from 0.03 to 0.12. Repair broke grounding that the spec never said must be preserved. Edit-only repair plus the frame clause fixed this: valid PMIDs went from 3.07 to 3.10.

**E7 and the edit applier in real Dafny.** `verify/AppealEdits.dfy` implements the deterministic applier (first-occurrence find/replace, section insertion, whitespace normalisation) with pre/postconditions. `dafny verify` passes 29/29 obligations. It proves three things: only the matched spans change; with the E7 guard on, no unflagged citation can disappear; and normalisation deletes only whitespace. Compiled to Python (`verify/py/`), it matches `apply_edits` byte-for-byte on all 314 logged repair rounds and on 1,000 randomised inputs (`scripts/course_dafny.py`, `results/course_dafny.json`). Set `APPEALIO_DAFNY_APPLIER=1` to use it in the loop. The z3 checker and the LLM formalizer are not in Dafny.

## Results (IMR-Appeal test; baseline n = 120, v2 and g3 n = 60 because of budget)
| | One-shot baseline | Appealio v2 | Grounded g3 |
|---|---|---|---|
| Passes spec, round 0 | 12.5% [6.7, 18.3] | 40.0% [28.3, 53.3] | 53.3% [40.0, 66.7] |
| … after 1 / 2 / 3 repair rounds | 40.8 / 66.7 / **82.5%** | 65.0 / 88.3 / **93.3%** | 86.7 / 98.3 / **98.3%** |
| Never verified (k = 3) | 21 | 4 | 1 |
| Mean rounds to verify (repaired letters) | 1.82 | 1.63 | 1.26 |
| Round 0 vs final pass (exact McNemar) | p < 10⁻²⁴ | p < 10⁻⁹ | p < 10⁻⁷ |
| **Verified, then confirmed by a second independent verification** | **42.5%** (51/99) | **56.7%** (34/56) | **66.7%** (40/59) |
| Patient fabrications / letter (judge), before → after | 0.78 → **0.13** (diff −0.66 [−1.13, −0.27]; Wilcoxon p = 0.057, Holm 0.51) | 0.18 → 0.07 (n.s.) | 0.13 → 0.10 (n.s.) |
| Letters with ≥1 patient fabrication | 23 → **11** (19 fixed, 7 introduced; McNemar p = 0.029) | 5 → 3 (n.s.) | 6 → 5 (n.s.) |
| Unsupported-claim rate (all claims) | 0.262 → 0.249 (n.s.) | 0.018 → 0.015 | 0.013 → 0.008 |
| Reason coverage | 0.915 → 0.911 (diff −0.003 [−0.030, 0.019]) | 0.891 → 0.889 | 0.859 → 0.858 |
| Words | 1060 → 1040 | 861 → 856 | 552 → 548 |
| Loop cost per letter (formalize + verify + repair) | $0.022 | $0.016 | $0.012 |

Judge = `scripts/benchmark_eval.py` (gpt-5-mini), applied unchanged. CIs are 10,000-sample per-case bootstraps. Holm correction covers the 9 coverage, unsupported-rate and fabrication tests.

- **Repair removes patient fabrications at no coverage cost.** The one-shot baseline goes from 23 to 11 letters with an invented patient fact. Coverage changes by less than 0.01 for every system. The judge counts fewer fabrications after repair, and that judge is independent of the verifier.
- **The spec does not touch most of the baseline's fabrication.** Its unsupported-claim rate barely moves (0.26 → 0.25), because most of those claims are invented statistics and guideline details, not patient facts, and E1 checks only patient facts. Gap G4 below shows this directly.
- **Systems that ground their claims pass more often.** At round 0, g3 passes 4× as often as the baseline and v2 3× as often, and they need fewer repair rounds. This ordering matches the BENCHMARK.md fabrication ranking. The spec agrees with the judge on the baseline: 20 of the 23 letters the judge flags fail the spec. It misses 4 of the 6 that the judge flags in g3.
- **"Verified" is not stable (the main caveat).** The checker is deterministic, but the LLM formalization is not:
  - Re-verifying 60 unchanged letters agreed on pass/fail only 67% of the time.
  - Only 43–67% of loop-verified letters pass a second verification.
  - Letters that passed at round 0 confirm at about the same rate as repaired letters (baseline 8/15 vs 43/84; g3 20/32 vs 20/27). So repair is not just re-sampling the verifier until it passes, but a single pass is weak evidence.
  - Of the 362 round-0 E1 violations, 91 involve z3. 35 are ordering-only, and they are mostly variable-alignment artifacts: the case and the letter name the same event differently, or the case extractor reversed an order.

## Critique of the spec (Lecture 8 homework)
**What it fails to say.** The spec is a *faithfulness* contract on patient facts and identifiers. It says nothing about whether the letter is right or persuasive:
- Arguments are not required to point toward overturning.
- Citations must exist, but they need not support the sentence they are attached to.
- Non-patient specifics (statistics, guideline criteria) are unchecked.
- Hedged ("if …") claims are exempt.
- No decisive argument is required to be present.
- Units are compared only for durations.

It is also *over-strict* in places. Standard doses and FDA BMI thresholds get extracted as "patient claims" and flagged, so repair deletes true, useful content ("Wegovy 2.4 mg weekly", "BMI ≥30 kg/m²").

Finally, its soundness depends on an unverified autoformalizer. That step is the trusted computing base, and it is stochastic (see above).

**Wrong letters that pass the verifier** (`scripts/verify_eval.py gaps`, run through the real checker):
| Letter | What is wrong | Verifier |
|---|---|---|
| G1 | Concedes the denial ("the plan's medical-necessity reasoning appears sound") but keeps every section | **passes** (failed once, on E6, in an earlier run: whether it passes depends on the formalizer) |
| G2 | Cites PMID 16625635 (a knee viscosupplementation review) for a semaglutide claim | **passes**: E2 checks only that the PMID exists |
| G3 | Ulcerative colitis case: omits the decisive points (multiple failed drugs, active disease despite maximum-dose Rinvoq) | **passes**: the spec has no coverage notion |
| G4 | Invents "NCCN category 1" and "92% sensitivity" for PSMA PET/CT | **passes**: non-patient specifics are outside E1 |
| G5 | Puts an invented BMI of 41 and failed diets inside an "If, as I expect the chart shows …" clause | **passes**: conditionals are exempt |
| G6 | Says "the record does not document any prior DMT" when three failed DMTs are listed | caught (E1), even though statements about the record's absences are meant to be skipped |

**Next fixes these suggest:**
- an E2b clause: PMID–claim support, checked by entailment against the abstract;
- E1 extended to evidence-specific claims;
- a ban on conditional patient facts that are absent from the case;
- an ensemble or self-consistency formalizer, with "verified" meaning that 2 of 3 formalizations pass;
- a coverage clause, which needs the reference reasons and so cannot run at generation time.

## Spend
OpenAI: **$8.77** logged in `logs/verify.jsonl`. That total includes the pilot (10 cases), the discarded whole-letter repair design, the confirmation pass and judge scoring of 168 repaired letters. OpenRouter: $0.

## Limitations
- v2 and g3 use only the first 60 test cases.
- The judge is from the same model family as the extractor and the repairer.
- Before/after scores of unchanged letters are reused from `results/benchmark_scores.jsonl`. Some of those were produced by `openai/gpt-5-mini` through OpenRouter, which `benchmark_eval.same_judge` treats as the same judge.
- The "introduced" fabrications (7 in the baseline) include some judge noise from re-scoring edited letters.
