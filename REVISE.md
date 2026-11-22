# Attribute-and-revise: grounding the one-shot letter instead of planning a new one

**Code:** `appealio/revise.py` (pipeline), `scripts/revise_experiments.py` (`gen | report | final`), `scripts/_rv_round.py` (round logger).
**Results:** `results/revise_rounds.json` (rounds 13–18), `results/revise_test.json` (held-out tables and ablations), `results/revise_stages.jsonl` (each letter's attribution, evidence, edits and check log). Letters are in `results/grounded_letters.jsonl` under the systems `r1`–`r4g5` (development), `rv` (frozen) and `rv-*` (ablations). Every letter is scored by `scripts/benchmark_eval.py` with the same gpt-5-mini judge used for every other row.

## Why this method
Planning-first systems (g3, g8c) lose coverage because they narrow the argument before any text exists. The plan keeps only what can be bound to evidence. Precedent-conditioned planning keeps only what past reviewers said, which is why the no-precedents ablation *raised* coverage. The one-shot draft has the opposite problem: it makes nearly every argument, but it invents the support. So this method starts from the one-shot draft and changes only the claims that are not grounded. An argument is lost only when no grounded form of it exists.

## Method (frozen configuration `rv`)
1. **Segment** the one-shot gpt-5-mini letter into numbered sentences and bullet lines (deterministic).
2. **Attribute** (gpt-5-mini): every factual claim gets its segment, a kind (patient fact, clinical literature, guideline, regulatory, precedent, general), a flag for whether it states a specific detail, a case-file quote, and a PubMed query. Each argument-bearing segment is tagged with the IMR reason types it serves.
3. **Retrieve** (deterministic): case quotes are matched against the case file. Up to 12 PubMed queries are run, and only PMIDs that resolve with an abstract count as evidence. Three similar overturned 2001–23 precedents are added as evidence for statements of the standard, never as a plan.
4. **Revise** (gpt-5-mini, edit-only) each segment that holds an ungrounded claim, using one of three actions:
   - *rewrite*: replace the claim with what the abstract actually says, plus its PMID, or with the case file's own words;
   - *generalize*: keep the well-established core without the specifics;
   - *delete*: allowed only if the segment's reason types survive in another segment.

   The prompt names the auditor's failure modes found on dev: named sources without an id, attributions to "guidelines", FDA-label minutiae, claims that records are enclosed, and patient characterizations. Standard-of-care statements cite a precedent that states them. Edits are applied mechanically, so untouched text stays byte-identical. This is the lesson from VERIFY.md: full rewrites strip content.
5. **Citation frame** (deterministic): any PMID or IMR id that was not retrieved is stripped.
6. **Final check** (gpt-5, segment level) removes or rewrites four kinds of content:
   - patient facts that are not in the file;
   - specifics that neither the file nor a cited abstract states;
   - named sources without an id;
   - enclosure claims, which become `[Attach: …]` requests.

Cost is $0.041 per letter for the revision pipeline, or $0.046 including the one-shot draft.

## Development (dev 30 + extra[0:60] = 90 cases; `results/revise_rounds.json`)
| Round | Change | Coverage | Unsupported | Patient fab./letter | Verdict |
|---|---|---|---|---|---|
| — | one-shot (reference) | 0.943 | 0.291 | 0.41 | |
| — | g8c (reference) | 0.900 | 0.003 | 0.04 | |
| 13 r1 | attribute → retrieve → revise → gpt-5-mini check | 0.945 | 0.028 | 0.20 | kept: coverage preserved |
| 14 r2 | check also targets named sources, enclosures, label details | 0.939 | 0.021 | 0.08 | kept |
| 15 r3 | revision prompt carries the same failure list; 12 queries | 0.936 | 0.017 | 0.15 | kept |
| 16 r4 | precedent citations for standards + coverage guard | 0.924 | 0.0096 | 0.04 | guard **rejected**: never fired (it trusts the reviser's self-reported "keeps") |
| 17 r4g5 | same as r4, gpt-5 check | **0.942** | **0.0063** | 0.06 | **frozen** (guard dropped; output-equivalent) |

Variant (c), using the g8c ledger as evidence, was not run. Retrieval already supplied about 6 valid PMIDs per letter, and the budget went to the held-out sets.

## Held-out results (frozen `rv`, run once)
"extra55" is extra[60:115]. Before this task, none of these 55 cases had a letter or a score in any development round. Two other kinds of earlier use touch these cases, and neither tuned a letter method:
- All 55 appear in the outcome-triage and leakage experiments on the 400-case pool. Those experiments predict outcomes and write no letters.
- Up to six per file appear in older v2-agent robustness, multimodal, fairness and error-analysis runs. Those were evaluation runs. Holm correction covers the 9 tests in each block, and the coverage non-inferiority margin is −0.02.

| Set | System | Coverage [95% CI] | Unsupported [95% CI] | Patient fab./letter | Valid PMIDs | Words |
|---|---|---|---|---|---|---|
| **Test (120)** | one-shot | **0.915** [0.887, 0.940] | 0.262 [0.231, 0.293] | 0.78 | 0/1 | 1060 |
| | v2 | 0.879 [0.845, 0.912] | 0.0094 [0.003, 0.018] | 0.09 | 382/386 | 856 |
| | g8c | 0.849 [0.807, 0.887] | **0.0038** [0.002, 0.006] | **0.03** | 171/173 | 715 |
| | **rv** | 0.874 [0.840, 0.907] | 0.0087 [0.004, 0.014] | 0.05 | 723/730 | 1060 |
| **Extra55** | one-shot | 0.924 | 0.295 | 0.62 | 0/0 | 1039 |
| | v2 | 0.874 | 0.0106 | 0.11 | 190/190 | 860 |
| | g8c | 0.875 | 0.0111 | 0.13 | 90/90 | 707 |
| | **rv** | 0.905 [0.857, 0.948] | **0.0056** [0.002, 0.010] | 0.07 | 329/332 | 1050 |
| **Pooled (175)** | one-shot | 0.918 | 0.272 | 0.73 | | |
| | v2 | 0.877 | 0.0098 | 0.10 | | |
| | g8c | 0.857 | 0.0061 | 0.06 | | |
| | **rv** | 0.884 [0.856, 0.911] | 0.0077 [0.004, 0.012] | 0.06 | 1052/1062 | 1057 |

**Paired comparisons, rv minus comparator** (diff [95% CI], p_Holm):
| | vs one-shot | vs v2 | vs g8c |
|---|---|---|---|
| Test coverage | −0.041 [−0.069, −0.013], 0.33 (raw 0.048; sign 9:22) | −0.005 [−0.041, 0.029], 1 | +0.025 [−0.014, 0.065], 1 |
| Test unsupported | −0.253, <10⁻¹⁷ | −0.001 [−0.011, 0.008], 1 | +0.005 [−0.000, 0.010], 1 |
| Test patient fab. | −0.73, 0.032 | −0.04, 1 | +0.025, 1 |
| Extra55 coverage | −0.019 [−0.050, 0.010], 1 | +0.031 [−0.007, 0.071], 1 | +0.030 [−0.019, 0.082], 1 |
| Pooled coverage | −0.034 [−0.056, −0.013], 0.27 (raw 0.038) | +0.006 [−0.021, 0.033], 1 | +0.027 [−0.005, 0.058], 0.81 |
| Pooled unsupported | −0.264, <10⁻²⁷ | −0.002 [−0.009, 0.004], 1 | +0.002 [−0.003, 0.006], 1 |

**Coverage by reason kind (test):**
| Kind | n | one-shot | v2 | g8c | rv |
|---|---|---|---|---|---|
| patient_meets | 129 | 0.984 | 0.922 | 0.907 | 0.953 |
| standard | 115 | 0.826 | 0.878 | 0.852 | 0.809 |
| evidence | 84 | 0.940 | 0.893 | 0.810 | **0.917** |
| alternatives | 50 | 1.000 | 0.960 | 0.960 | 0.980 |
| risk | 41 | 0.902 | 0.805 | 0.829 | 0.805 |
| rebuttal | 23 | 0.609 | 0.522 | 0.435 | 0.522 |

**Ablations on test** (each reuses the frozen run's upstream stages):
| Variant | n | Coverage | Unsupported | Patient fab. | Reading |
|---|---|---|---|---|---|
| rv | 120 | 0.874 | 0.0087 | 0.05 | |
| −F (no final check) | 120 | 0.894 | 0.020 | 0.13 | The check costs 0.020 coverage and halves the unsupported rate (p_Holm = 0.04) |
| gpt-5-mini check | 120 | 0.889 | 0.011 | 0.08 | A cheaper check sits in between; none of the differences is significant |
| −Ret (no PubMed, no precedents) | 47 | 0.888 (rv: 0.888) | 0.165 (rv: 0.010) | 0.02 | Retrieval makes revision faithful; generalizing alone is not enough |
| −Rev (final check on the raw draft) | 18 | 0.929 (rv: 0.943) | 0.234 (rv: 0.003) | 0.22 | A check without evidence-grounded revision leaves most fabrication |

OpenAI credits ran out while the −Ret and −Rev letters were being scored. Those two rows use the scored subset of the first 60 test cases, and their rv comparison uses the same cases.

## Verdict
**The goal is not met.** On held-out data rv is faithful but not complete:
- **Faithfulness: met.** The test unsupported rate is 0.0087, which is ≤ v2's 0.0094. The PMID validity rate is 99%, and no reference is left without an id.
- **Coverage: not met.** Coverage is not non-inferior to one-shot: −0.041 on test, −0.019 on extra55 and −0.034 pooled, and each lower CI bound is below −0.02.
- **Dev did not hold up.** The dev result (−0.001 over 90 cases) shrank on held-out data. Choosing the gpt-5 check over the gpt-5-mini check on a 0.018 dev difference is a selection effect about as large as the shrinkage.

What the method does establish:
- **On the coverage–faithfulness frontier it is the best faithful system tested.** At equal or lower fabrication, it matches or beats v2 on coverage (pooled +0.006) and beats g8c (pooled +0.027 [−0.005, 0.058]; extra55 +0.030). None of these coverage gains survives Holm correction, but every point estimate is ≥ 0.
- **It closes the planners' evidence gap.** Evidence coverage is 0.917, against 0.810 for g8c.
- **It locates the remaining loss.** Coverage now drops mainly on risk and patient-meets reasoning sentences, which the final check hedges or deletes because they read as patient claims. The −F ablation puts half of the gap (0.020) on the check.

The open problem is narrower than before. The remaining loss sits in conclusions about the patient, not in evidence. A check that tells premise-bound reasoning apart from new patient facts, such as g8c's premise binding applied to the revision's sentences, is the next step to try. It needs fresh held-out data, because test and extra55 have now both been used.

## Spend
OpenAI: **$31.15**, logged in `logs/revise.jsonl`. That total covers development (5 rounds plus a pilot), the frozen run on 175 cases, baseline, v2 and g8c letters for extra55, the ablations, and all judge scoring. OpenRouter: $0. The account's OpenAI credits were exhausted during the last ablation scoring.
