# Coverage audit follow-up: pre-registered analysis plan

Written 2026-11-21, BEFORE any API call of this study. Its SHA-1 is stored in every `results/coverage_audit_*.json`
this study writes. Any deviation is listed in COVERAGE_AUDIT.md under "Deviations".

Code: `scripts/coverage_audit_study.py` (subcommands `sample`, `retest`, `truth`, `analyze`, `fda`).
Judge: `openai/gpt-5-mini` via OpenRouter, effort "low", with the prompts and schemas imported from
`scripts/benchmark_eval.py` (`COV_SYS`, `Coverage`, `CLAIM_SYS`, `Claims`, `letter_sources`); no prompt is copied.
Budget: stop at $4.0 total study spend (OpenRouter balance at start: $6.10, shared with another agent).
Random seed: 57200 everywhere. Split: test (n = 120), the same letters and hashes as `results/benchmark_test.json`.

## Q1. How noisy is the judge? (test–retest)

**Sample.** 40 test cases drawn with `random.Random(57200).sample(sorted(test_ids), 40)`; systems baseline (one-shot),
v2, g8c, rv. The letters are byte-identical to the scored ones (hash checked).

**Calls.** Coverage judge: 2 fresh replicates per letter (rep1, rep2; 320 calls). Claim judge: 1 fresh replicate per
letter (160 calls). The original scores (orig) were produced mostly by OpenAI-direct gpt-5-mini; rep1 vs rep2 is a
pure same-provider retest, and orig vs rep is compared to it to check that the provider adds nothing.

**Coverage outcomes (pre-specified).**
1. Per-reason flip rate: share of reference reasons whose `argued` differs between two ratings; reported for
   rep1–rep2, orig–rep1, orig–rep2, per system and by reason kind, with case-bootstrap 95% CIs.
2. Letter-level coverage: ICC(2,1) (two-way random, absolute agreement, single rating) across {orig, rep1, rep2};
   mean absolute difference (MAD) between ratings; within-letter judge SD σ_j (root mean within-letter variance).
3. Noise floor at n = 120:
   a. judge-only SD of a system-mean difference = sqrt(2 σ_j² / 120); judge-only minimum detectable difference
      MDD_j = 2.80 × that SD (α = .05 two-sided, power .80);
   b. total MDD from the observed n = 120 per-case paired differences = 2.80 × sd(d)/sqrt(120), and the share of
      var(d) attributable to judge noise = 2 σ_j² / var(d);
   c. re-scoring simulation (10,000 draws): resample the 120 cases with replacement and re-flip every reason of every
      letter with the system-specific retest flip probabilities P(flip | argued), P(flip | not argued) estimated from
      rep1–rep2; report the 95% interval of each gap and the share of draws in which its sign is preserved.
4. Gap sign stability on the 40-case subsample: the baseline − X gaps under orig, rep1 and rep2.

**Decision rule.** A reported gap (baseline − v2 0.036, − g8c 0.066, − rv 0.041; also rv-noF − rv) "exceeds the noise
floor" only if |gap| > MDD_j AND its re-scoring-simulation 95% interval excludes 0. A gap that is above MDD_j but
whose interval includes 0 is reported as "not robust to judge noise plus case sampling".

**Claim-judge outcomes.** Letter-level unsupported rate and n_unsupported: ICC(2,1)/MAD between orig and rep; system
means under orig vs rep; claim-level label agreement on claims matched across runs (token containment ≥ 0.6 both
ways, greedy best match), binary unsupported-vs-not and 4-class Cohen's κ. The faithful-coverage audit
(`scripts/coverage_audit.py` logic) is recomputed with rep1 coverage + rep claims to test whether the "rests on
unsupported" share (20.8% for baseline) reproduces.

## Q2. Are the "unsupported" claims false, or just uncited?

**Frames.**
- A (census): every claim labelled unsupported by the original judge that docks an argued, non-placeholder reason
  (token containment ≥ 0.6, the `coverage_audit.py` matcher) in test letters of baseline, rag, v2, g8c, rv
  (163 claims; baseline 141 in 92 reasons).
- B (random, characterises the unsupported metric itself): 40 non-docking unsupported baseline claims and 20
  non-docking unsupported claims pooled from v2, rv, g8c, rag (seeded sample).

**Labellers.** L1 = `anthropic/claude-sonnet-5.5` (temperature 0), all claims. L2 = `google/gemini-3.8-flash`,
all claims, for inter-labeller agreement. Neither is gpt-5-mini. Each call sees one letter's sampled claims with
the case file, the letter sentence(s) the claim came from, and the abstracts/precedents the letter cites (as the
judge did). Rubric (in the script, `TRUTH_SYS`), one label per claim:
`in_case_file` (judge error: the case file states or directly implies it) · `true` (accurate per established
medical knowledge and real public sources: FDA labels, guidelines, published trials; numbers approximately right) ·
`overstated` (core true, but strength/scope/certainty or a number exaggerated) · `false` (contradicted by established
knowledge) · `fabricated_citation` (a named study/trial/guideline/document that does not exist, says something
else, or is too vague to identify while presented as a citation) · `unverifiable_patient_fact` (a fact about this
patient not in the case file) · `cannot_judge`.

**Collapsed classes** (pre-specified): TRUE = {in_case_file, true}; OVERSTATED; FALSE/FAB = {false,
fabricated_citation, unverifiable_patient_fact}; cannot_judge reported separately (counted as FALSE/FAB in a
sensitivity analysis).

**Validation.** (i) L1 vs the 20 hand labels in `results/coverage_audit_handcheck.tsv`, which are reason-level. Each
hand item is mapped to one (case, reason index) of the baseline docked reasons by matching its note to the docking
claims (mapping written in the script as `HAND_MAP` before L1 runs); the reason's L1 verdict is the worst collapsed
class among its docking claims (FALSE/FAB > OVERSTATED > TRUE). Hand true_uncited→TRUE, overstated→OVERSTATED,
fabricated→FALSE/FAB. Report exact agreement and Cohen's κ (3-class). (ii) L1 vs L2: 7-class and 3-class κ over all
claims. (iii) The quote→claim matcher: 40 docking (reason quote, matched claim) pairs drawn at random from baseline,
hand-checked by the analysing agent for "is the matched claim part of the argument the quote makes" (yes / partial /
no); precision = yes + partial. The checker is the agent, not a clinician.

**Decomposed coverage (primary Q2 outcome).** For each system, every reference reason is one of: not argued;
placeholder-credited; verifiable (argued, no unsupported docking claim); docked → TRUE (true-uncited), OVERSTATED,
FALSE/FAB (worst docking claim under L1). Report each share of all reasons per system with case-bootstrap 95% CIs,
and "truthful coverage" = verifiable + true-uncited, with paired baseline − X differences and CIs. Sensitivity:
(a) labels from L2; (b) "best" aggregation (a docked reason counts as TRUE if any docking claim is TRUE);
(c) cannot_judge as FALSE/FAB.

## Q3. Attribution fix (conditional)

Run only if, after Q1–Q2, study spend ≤ $2.5 and the OpenRouter balance ≥ $2.5. Regenerating rv letters requires
editing `appealio/revise.py` (out of bounds) and the scorer only treats PMIDs/IMR ids as sources, so a FDA-label
source would be scored unsupported regardless. The pre-registered fallback is a **headroom analysis without
regeneration**: for test drug cases, fetch the openFDA label (`api.fda.gov/drug/label.json`, brand or generic name
from the case's `treatment` field; cached in `data/openfda_cache.json`) and ask L1 whether the label text supports
each docked claim that mentions FDA approval/indication/label (frame A, all systems). Outcome: share of such claims
and of the reasons they dock that an openFDA label would ground, by reason kind. No tuning; test only.

## Reporting

Every pre-specified number is reported, including nulls, with its CI. Spend comes from `logs/coverage_audit.jsonl`
(llm.py logging) and the OpenRouter key endpoint before and after.
