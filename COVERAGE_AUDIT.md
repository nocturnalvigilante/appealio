# Coverage audit: is the faithfulness–coverage tradeoff real?

**Question.** The paper's central claim is a tradeoff: the one-shot letter covers the most reference reasons
(0.915 on test, n = 120), and every grounded system covers fewer (RAG 0.897, v2 0.879, rv 0.874, g8c 0.849). A
no-API audit (`scripts/coverage_audit.py`, `results/coverage_audit_test.json`) raised three doubts:
- About 20% of one-shot reasons get credit only through claims the same judge calls unsupported.
- A 20-item check, labelled by an LLM agent (Claude, the AI coordinator), not a human, and unblinded, found most of those claims true but uncited.
- 13 of the 17 reasons "lost" between rv-noF and rv still had their quote verbatim in the rv letter.

This study asks two things. Are the gaps larger than the judge's own re-scoring noise? And are the one-shot's
"unsupported" claims false, or just uncited?

**Pre-registration.** `results/coverage_audit_prereg.md` was written before any API call (SHA-1
`b41c77ee176eef07e93893b3a9a9e7602ac96353`, stored in every output JSON). Deviations are listed at the end.
**Code:** `scripts/coverage_audit_study.py` (`sample | retest | truth | fda | analyze`).
**Outputs:** `results/coverage_audit_{sample,retest,truth,fda,matcher}.json`, raw calls in
`results/coverage_audit_{retest,truth,fda}.jsonl`, agent (Claude) checks, not human, in `results/coverage_audit_matcher_check.tsv`.
**Spend:** $2.32 on OpenRouter, logged by `llm.py` to `logs/coverage_audit.jsonl`.

## Methods
- **Judge reliability (Q1).** I took 40 test cases (seed 57200) and four systems (baseline, v2, g8c, rv). Each letter is byte-identical to the scored version (hash-checked). Each was re-scored with the benchmark judge (`openai/gpt-5-mini` via OpenRouter, effort low), using the prompts and schemas imported from `scripts/benchmark_eval.py`:
  - coverage judge: 2 fresh replicates (rep1, rep2);
  - claim judge: 1 fresh replicate.

  I measured per-reason flip rates, letter-level ICC(2,1), MAD, and the within-letter judge SD σ_j. Noise floors at n = 120:
  - judge-only minimum detectable difference, MDD_j = 2.80·sqrt(2σ_j²/120);
  - a re-scoring simulation: 10,000 draws that resample cases and re-flip every reason with the system-specific retest flip probabilities.

  Decision rule: a gap "exceeds the noise floor" only if it is larger than MDD_j AND its simulation 95% interval excludes 0.
- **Truth of unsupported claims (Q2).**
  - Frame A is a census: every claim the original judge labelled unsupported that "docks" an argued, non-placeholder reason (token containment ≥ 0.6 against the judge's quote). That is 163 claims: baseline 141, faithful systems 22.
  - Frame B is a random sample of 60 non-docking unsupported claims: 40 baseline, 20 faithful.
  - Two non-gpt-5-mini labellers applied a written 7-class rubric (`TRUTH_SYS`): L1 = `anthropic/claude-sonnet-5.5` and L2 = `google/gemini-3.8-flash`. They saw the case file, the claim's letter context and any sources it cited.
  - Collapsed classes: TRUE = {true, in_case_file}; OVERSTATED; FALSE/FAB = {false, fabricated_citation, unverifiable_patient_fact}.
  - A docked reason takes the worst class among its docking claims.

## Results

### Q1. Judge test–retest (40 cases × 4 systems; `results/coverage_audit_retest.json`)
| System | Flip rate rep1–rep2 [95% CI] | Flip orig–rep1 | ICC(2,1) rep1–rep2 | ICC orig+rep1+rep2 | MAD rep1–rep2 | Mean coverage orig / rep1 / rep2 |
|---|---|---|---|---|---|---|
| baseline | 2.7% [0.6, 6.9] | 4.0% | 0.78 | 0.74 | 0.031 | 0.907 / 0.902 / 0.908 |
| v2 | 4.7% [1.5, 8.8] | 3.3% | 0.63 | 0.78 | 0.048 | 0.883 / 0.905 / 0.908 |
| g8c | 3.3% [0.8, 6.5] | 3.3% | 0.92 | 0.87 | 0.033 | 0.841 / 0.839 / 0.823 |
| rv | 5.3% [1.1, 11.8] | 9.3% | 0.87 | 0.69 | 0.026 | 0.846 / 0.870 / 0.895 |
| pooled | — | — | 0.83 | 0.79 | 0.035 | σ_j = 0.082 |

- **Where the flips happen.** A reason judged "argued" almost never flips: P(flip | argued) is 1.5–3.0%. A reason judged "not argued" flips 9–24% of the time. The coverage gaps live entirely in that small not-argued tail, which is the least stable part of the judgement.
- **By reason kind.** Rebuttal reasons flip most (15%), then alternatives (5%) and standard (4.6%). Evidence and risk flip least (≤ 1.7%).
- **v2 and rv drift.** On re-scoring, v2 and rv rose by 2–5 points while baseline and g8c did not. The originals were scored mostly through the OpenAI API directly, the replicates through OpenRouter. This design cannot tell provider drift apart from chance, but it matters because v2 and rv are exactly the systems whose gaps are in question.

**Noise floor and gaps (n = 120). [SUPERSEDED: the verdict column below uses MDD as a significance threshold and double-counts judge noise; see "Corrected inference (stats2)" at the end.]** Judge-only SD of a system difference = 0.011, so MDD_j = 0.030.
| Gap (macro coverage) | Gap | Case-bootstrap CI | Re-scoring simulation 95% | Sign kept | Judge share of var(d) | Gap on the 40-case retest: orig / rep1 / rep2 | Verdict |
|---|---|---|---|---|---|---|---|
| baseline − v2 | 0.035 | [0.001, 0.071] | [−0.017, 0.071] | 88% | 36% | 0.024 / −0.004 / 0.000 | above MDD_j, **not robust** |
| baseline − rv | 0.041 | [0.013, 0.070] | [−0.002, 0.083] | 97% | 54% | 0.061 / 0.032 / 0.013 | above MDD_j, **not robust** (borderline) |
| baseline − g8c | 0.066 | [0.026, 0.109] | [0.020, 0.116] | 99.7% | 25% | 0.066 / 0.063 / 0.085 | **exceeds noise floor** |
| rv-noF − rv | 0.020 | [−0.004, 0.044] | [−0.030, 0.060] | 75% | 75% | — | **within noise** |

- **Claim judge.**
  - Per letter, the claim judge is unreliable. Test–retest ICC of the letter's unsupported rate is 0.09 for baseline, with MAD 0.18; it is near 0 for the low-rate systems. Only 47–63% of claims re-extract as matches.
  - On matched claims, label agreement is κ = 0.62 (4-class) and κ = 0.51 (unsupported vs not) for baseline.
  - At system level, means are stable: baseline 0.277 → 0.323, v2 0.002 → 0.006, g8c 0.006 → 0.012, rv 0.006 → 0.022. The 25-point fabrication gap is far above this noise.
  - The audit's "rests on unsupported" share reproduces when coverage and claims are both re-scored: baseline 22.7% → 28.0%; faithful systems 0–2%.

### Q2. Are the docking "unsupported" claims false? (`results/coverage_audit_truth.json`)
**Claim labels, frame A (docking claims).** L1 / L2 counts:
| | n | true | in_case_file | overstated | unverifiable patient fact | fabricated citation | false |
|---|---|---|---|---|---|---|---|
| baseline | 141 | 87 / 122 | 4 / 3 | 39 / 2 | 9 / 11 | 2 / 3 | 0 / 0 |
| faithful (rag, v2, g8c, rv) | 22 | 6 / 13 | 2 / 3 | 6 / 1 | 5 / 4 | 3 / 0 | 0 / 0 |

- **By claim kind (baseline, L1).** Evidence-specific claims split 79 TRUE, 36 OVERSTATED, 2 FALSE/FAB. Patient-fact claims are 9/14 FALSE/FAB, which makes them the real fabrications.
- **Frame B (non-docking unsupported, baseline).** TRUE 50% (L1) / 85% (L2); FALSE/FAB 22% / 15%.

**Labeller validation.**
- **L1 vs L2 (223 claims).** 3-class agreement 69% (κ = 0.35); 7-class κ = 0.42.
  - The disagreement is almost all one boundary: 51 claims L1 calls OVERSTATED, L2 calls TRUE. L2 nearly never uses "overstated".
  - FALSE/FAB vs not: 91.5% agreement, κ = 0.66.
- **L1 vs the 20 agent labels (reason level; labelled by an LLM agent, Claude, not a human; unblinded).** 3-class agreement 55% (κ = 0.23). FALSE/FAB vs not: 95%. TRUE vs not: 55%.
  - L1 is stricter than the agent check: 8 of the 16 agent-TRUE items became OVERSTATED, and none became FALSE/FAB.
  - The one FALSE/FAB miss is D12. Its docking claim ("the patient previously responded to Vyvgart") is in the case file, so both labellers say in_case_file. The agent verdict concerned other specifics in the letter, so this is a mapping limitation, not a clear labeller error.
  - L2 matches the agent labels 75% of the time, but κ = −0.06 because it says TRUE almost always.
- **Quote→claim matcher.** In 40 random docking pairs checked by the analysing LLM agent (Claude), not a human and unblinded: 32 yes, 8 partial, 0 no. Precision is 1.00 for yes-or-partial and 0.80 for yes only. The partial cases are claims that sit inside a long quote but are peripheral to the reason, so "docked" slightly over-counts.

**Decomposed coverage (share of all reference reasons, test n = 120, case-bootstrap 95% CI; primary = L1, worst-claim):**
| System | Coverage | Verifiable | True-uncited | Overstated | False/fab-dependent | Placeholder-credited | Truthful (verifiable + true) |
|---|---|---|---|---|---|---|---|
| one-shot | 0.915 | 0.686 [0.635, 0.736] | 0.109 [0.075, 0.148] | 0.068 [0.042, 0.098] | 0.027 [0.010, 0.049] | 0.024 | 0.795 [0.751, 0.837] |
| RAG | 0.897 | 0.881 | 0 | 0.004 | 0.012 | 0 | 0.881 |
| v2 | 0.879 | 0.874 | 0 | 0.002 | 0.003 | 0 | 0.874 [0.840, 0.907] |
| g8c | 0.849 | 0.840 | 0.004 | 0.005 | 0 | 0 | 0.844 |
| rv | 0.874 | 0.787 | 0.013 | 0 | 0.002 | 0.072 [0.042, 0.107] | 0.800 |

- **The finding that holds under every variant.** Reasons that depend on false or fabricated content are a small share of one-shot coverage: 2.7% (L1), 3.1% (L2), 1.9% (L1 best-claim).
- **Truthful coverage, one-shot − v2.** It flips sign depending on how "overstated" is treated:
  - primary (L1, worst-claim): −0.079 [−0.130, −0.031];
  - L1 best-claim: −0.053 [−0.101, −0.006];
  - L2: −0.019 [−0.065, +0.025].
  - One-shot − g8c: −0.049 [−0.103, +0.004] under L1, +0.008 under L2.
  - One-shot − rv: −0.005 under L1, +0.057 [0.016, 0.101] under L2, because rv gets placeholder credit.
- **Exploratory, not pre-registered.** Excluding only the false/fab and placeholder credit gives one-shot 0.864 (L1) / 0.859 (L2), against v2 0.876.
- **Placeholder credit.** rv earns 7.2% of its coverage from unfilled "[Insert …]/[Attach …]" text, and one-shot 2.4%. The placeholder regex misses forms such as "[brief list …]" and "[time period]", so both figures are lower bounds.

### Q3. Attribution fix
Not run as a regeneration. The pre-registered condition (study spend ≤ $2.5 and OpenRouter balance ≥ $2.5) failed: account credit fell to about $1 because of concurrent use. There was also a structural reason. Regenerating rv would need edits to `appealio/revise.py`, which is out of bounds, and the scorer counts only PMIDs and IMR ids as sources, so an FDA-label citation would still be scored unsupported. That means the fix needs a scorer change, not just a retrieval change.

**Free headroom check (no LLM).**
- I looked up openFDA labels (`data/openfda_cache.json`) for the 27 letters whose docking claims mention FDA approval, labels or indications. 21 matched the correct product. The analysing agent (Claude) excluded 6 spurious hits: device cases, and searches that matched non-drug words.
- One-shot docked reasons that an openFDA label could plausibly ground:
  - standard kind: 11 of 25 have a docking claim on a labelled drug; 5 of 25 have every docking claim with ≥ 0.5 token overlap with the label;
  - evidence kind: 3 of 42 and 0 of 42;
  - patient-meets kind: 5 of 15 and 2 of 15.
- Upper bound: openFDA could ground about 11 of 442 one-shot reasons (2.5 points), or about 1 point by the token proxy. FDA labels are a real but minor part of the attribution gap. Most true-uncited content is trial results and guideline statements, which need guideline or full-text retrieval rather than abstracts. This is unvalidated (no entailment check), so it is reported as headroom only.

## Threats to validity
- **Who did the checking.** The labellers are LLMs, not clinicians. L1 (Claude) is from the same family as the analysing agent. The TRUE/OVERSTATED boundary is unreliable (κ = 0.35 between labellers; L1 is stricter than the agent check). Only the FALSE/FAB boundary is reasonably reliable (κ = 0.66; 95% against the agent labels). No human checked any truth label; the 20 reference labels were produced by an LLM agent (Claude), the same family as L1, so L1-vs-agent agreement is not independent validation.
- **Sample size.** Agent validation is 20 reason-level items, mapped to claims post hoc. The mapping (`HAND_MAP`) was fixed before L1 ran; D9 and D19 were ambiguous between two reasons that share a docking claim.
- **Q1 design.** The retest covers only 40 cases. The simulation assumes reason flips are independent and stationary. rv-noF's flip rates are borrowed from rv. The originals were scored by a different provider route, and the provider and time effect cannot be separated from chance.
- **Docking rule.** "Docking" depends on token containment against the judge's own quote. Precision is high (no false matches), but 20% of matches are peripheral, so the worst-claim rule may over-attribute.
- **Settings.** `llm.parse` does not set temperature, so the labellers ran at default temperature rather than the pre-registered 0.

## Deviations from the pre-registration
1. Labeller temperature was the default, not 0, as noted above.
2. OpenRouter 402 (credit) errors interrupted 1 retest job and 48 labelling jobs. All were retried and completed, so no data are missing.
3. Q3: the openFDA lookup took drug names from the claims and the case file, because the case `treatment` field is a category ("Pharmacy"). Six spurious label hits were excluded by the analysing agent (`FDA_SPURIOUS`). The LLM support check was not run because its budget condition failed.
4. Added analyses:
   - binary FALSE/FAB agreements;
   - L1×L2 and agent×L1 confusion matrices;
   - the exploratory "non-false coverage" figure.

## Bottom line for the paper
1. **Do not report "faithful coverage 0.683 vs 0.873".** That number counts uncited but true specifics as unfaithful. Call it *verifiable coverage* (0.686 vs 0.874, a gap of +0.19 [0.13, 0.25]). It measures attribution, not truth.
2. **The one-shot advantage is mostly uncited knowledge, not fabrication.** Of the ≈ 20% of one-shot reasons credited through unsupported text, about half are true but uncited (L1 10.9%; L2 17.1%), a third are overstated under L1, and only 2–3% of all reasons rest on false or fabricated content. Patient-fact embellishments are the genuine fabrications.
3. **[SUPERSEDED by the corrected analysis at the end of this file.]** **Most of the coverage gaps are not robust to judge noise.**
   - One-shot vs g8c (0.066) survives re-scoring.
   - One-shot vs v2 (0.035) and vs rv (0.041) are above the judge-only MDD (0.030), but their re-scoring intervals include 0. On the 40-case retest the v2 gap vanished (0.024 → −0.004 / 0.000) and the rv gap shrank (0.061 → 0.032 / 0.013).
   - rv-noF vs rv (0.020) is within noise, so the "final check costs coverage" story should be dropped.
4. **Suggested wording for the tradeoff claim:** "Grounding removes nearly all unsupported claims (26% → ≤ 1%) at a coverage cost that is small and, except for the planning-first g8c, within the judge's re-scoring noise. What the one-shot letter adds is mostly true but unsourced content (FDA indications, named trials, guideline statements) that the PubMed-abstract and precedent retrieval cannot attribute. The tradeoff is therefore an attribution gap, not a truth gap, and only about 2–3% of one-shot coverage rests on false or fabricated content." Whether one-shot keeps a coverage edge once overstated claims are removed depends on the labeller: v2 leads by 0.08 under L1 and by 0.02 (not significant) under L2. Report that as unresolved.
5. **Additional finding: per-letter unsupported rates are not reliable** (retest ICC ≈ 0.1). Report fabrication only at system level, where the gaps dwarf the noise.

---

## Corrected inference (stats2) — supersedes the Q1 "noise floor" verdicts above

**Why the original verdicts were wrong.** (1) The rule used the judge-only minimum detectable difference (MDD) as a significance threshold. MDD is a power/design quantity (the gap a study of this size would detect 80% of the time); it is not a test. (2) Every original per-case coverage score was already produced by one stochastic judge call, so the ordinary case bootstrap of paired differences already contains judge noise once. The re-scoring simulation re-flipped every reason on top of that, adding judge noise a second time and biasing every verdict toward "not robust". (3) A separate Wilcoxon test with Holm over 9 mixed-metric tests (`results/grounded_g8c_test.json`) gave g8c p_Holm = 0.19, while this audit called the same gap "real": two inference rules gave opposite verdicts in one paper.

**Corrected analysis** (`scripts/coverage_audit_stats2.py` → `results/coverage_audit_stats2.json`; no API calls; existing scores only). Model: y[s,i,r] = μ_s + u_i + v_{s,i} + ρ_{s,route} + e (judge noise). For each case we average all available scores (1 for 80 cases; original + 2 replicates for the 40 re-scored cases), take paired differences, and bootstrap over cases (20,000 resamples): judge noise enters exactly once, through the replicate-averaged case scores. p-values come from a sign-flip permutation test on the paired differences; Holm over the 4 pre-registered gaps. A two-stage bootstrap (cases, then replicates within case) is reported as a conservative check and gives the same CIs to ±0.001. **This is the single inference rule used for coverage gaps in the paper and REPORT from now on.**

| Gap (n = 120) | Gap | 95% CI | p (sign-flip) | p_Holm (4) | Judge share of var(d) | Verdict |
|---|---|---|---|---|---|---|
| one-shot − g8c | 0.068 | [0.030, 0.108] | 0.001 | **0.004** | 22% | **significant** |
| one-shot − rv | 0.032 | [0.008, 0.058] | 0.012 | **0.037** | 52% | significant, **not robust to route adjustment** (below) |
| one-shot − v2 | 0.030 | [−0.002, 0.063] | 0.077 | 0.15 | 32% | not significant |
| rv-noF − rv | 0.012 | [−0.009, 0.033] | 0.29 | 0.29 | 85% | not significant |

**Sensitivity.**
- *S1, original single scores only* (the published Table numbers): one-shot − g8c 0.066 [0.025, 0.108], p_Holm 0.007; − rv 0.041 [0.013, 0.070], p_Holm 0.016; − v2 0.035 [0.001, 0.071], p_Holm 0.10; rv-noF − rv p_Holm 0.11. Holm over all 9 coverage contrasts (adding RAG, g3, v2−g8c, rv−v2, rv−g8c): g8c 0.014, rv 0.038, g3 0.001, v2 0.30, RAG 0.72, and no grounded-vs-grounded gap is significant.
- *S2, OpenRouter replicates only* (route-consistent, n = 40): g8c 0.074 [0.019, 0.134] (p_Holm 0.051); rv 0.022 (n.s.); v2 −0.002 (n.s.).
- *S3, route-adjusted* (per-system shift between OpenAI-route originals and OpenRouter replicates, estimated on the 40 cases, added to the other 80): g8c 0.074 [0.037, 0.114], p_Holm 0.001; rv 0.002 (n.s.); v2 0.010 (n.s.).
- *Route shift.* Replicate mean − original: baseline −0.002, g8c −0.010, v2 **+0.024** [0.007, 0.044], rv +0.036 [−0.005, 0.083]. The system × route interaction (v2 shift − baseline shift 0.026 [−0.013, 0.068]; rv 0.038 [−0.014, 0.100]) is not itself significant, so drift cannot be confirmed or excluded.
- *Variance components.* Within-case judge SD σ_j = 0.082 (all three scores) / 0.074 (two OpenRouter replicates). Judge noise is 22–52% of the variance of a paired system difference; the rest is genuine case-by-system variation, which the original simulation ignored as a source of signal.
- *MDD as design statement only.* Judge-only MDD for single-scored n = 120 is 0.030; total MDD (80% power) of the primary design is 0.036–0.056 depending on the gap.

**Verdict (replaces Bottom line §3).**
1. **one-shot − g8c (0.068) is real**: significant under every analysis and every Holm family. The earlier p_Holm = 0.19 was a low-power Wilcoxon (signed ranks discard the many zero differences) pooled with unsupported-rate and fabrication tests; under the unified rule p_Holm = 0.004. The contradiction is resolved in favour of "real".
2. **one-shot − rv (0.032)** is significant in the primary and original-score analyses (p_Holm 0.016–0.037) but vanishes once the route shift is adjusted for (S2, S3). Report it as *significant but fragile*.
3. **one-shot − v2 (0.030)** is not significant under any analysis.
4. **rv's final check (rv-noF − rv)** has no detectable coverage cost.
5. Headline: grounding has a **measurable coverage cost for the planning-first g8c (≈7 points)**, a fragile ≈3-point cost for rv, and no detectable cost for v2. The earlier statement "only g8c survives" was right about g8c and v2 for the wrong reasons, and too strong about rv.
