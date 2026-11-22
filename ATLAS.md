# Wrongful-Denial Atlas: why California plans deny, and why independent reviewers overturn

An LLM-extracted, validated, structured record of the reasoning in **all 42,749** California DMHC Independent Medical Review (IMR) decisions, 2001–2026 (`data/raw/imr.csv`).

- **Code:** `appealio/atlas.py` (frozen taxonomy and prompt), `appealio/batch.py` (OpenAI Batch API path), `scripts/atlas_build.py` (extraction), `scripts/atlas_analyze.py` (statistics and figures), `scripts/atlas_rq4.py` (letter experiment).
- **Data:** `data/atlas/atlas.parquet` (one row per decision: CSV metadata plus the extracted fields), `data/atlas/extractions.jsonl` (raw extractions), `data/atlas/hand_labels.tsv` (100 blind labels), `data/atlas/cross_google_gemini-3.8-flash.jsonl` (300 second-family extractions), `data/atlas/playbook.json`.
- **Results:** `results/atlas.json` (every number below), `results/atlas_rq4.json`, `results/figures/atlas_{trend,areas,delay,reasons}.png`, and `docs/data/atlas.json` (a compact summary a project page can render).

**Framing: the atlas is descriptive, not predictive.** The Findings are written by the reviewer *after* the decision, to justify it. A reason that appears in overturns is "what reviewers wrote when they overturned", not "what causes an overturn". This is the same leakage that REPORT §3 and §5.2 guard against for the triage model. Nothing here is used as a model input at prediction time. The RQ4 playbook uses only pre-2024 decisions, and its area is classified from the outcome-blind case file.

---

## 1. Questions

| | Question |
|---|---|
| RQ1 | Why do plans deny, and why do reviewers overturn or uphold? |
| RQ2 | How common are clear-cut wrongful denials, how has that changed over 2001–2025, and in which treatment areas? |
| RQ3 | Which arguments go with winning, within strata, and how long do patients with clear-cut errors wait? |
| RQ4 | Does an atlas "winning-argument playbook" in the prompt raise reviewer-reason coverage of appeal letters without raising fabrication? |

## 2. Taxonomy (frozen as `v1-frozen`)

**How it was designed.**
1. Draft v0 from REPORT/DATASHEET and a reading of sample Findings.
2. Pilot on 200 random Findings with gpt-4.1-mini (`data/atlas/pilot_v0_41mini.jsonl`).
3. Fix the failure modes the pilot showed:
   - "not medical/cosmetic" was being used for bare "not medically necessary" verdicts, so it became `cosmetic_or_custodial` and gained a rule.
   - Study authors were being listed as guideline bodies.
   - Brand names were not normalized (Zepbound vs tirzepatide).
   - Prior success with the requested drug was being counted as "failed step therapy".
4. Re-pilot v1 with gpt-4.1-mini and gpt-5-mini on the same 200 (`pilot_v1_*.jsonl`). The two models agreed with κ 0.54 on the decisive reason, so a rule was added for which sentence counts as "decisive".
5. Freeze. A gpt-5-mini re-run against v1 gave κ 0.69 on decisive reason, 0.88 on area and 0.88–0.98 on the clear-cut flags.

**Why gpt-5-mini (minimal reasoning effort) was chosen as the extractor:** it was cheaper at batch prices ($0.00044 vs $0.00053 per decision). It also spread its decisive reasons more evenly: gpt-4.1-mini labelled 40% of pilot cases `clinical_severity`.

**Fields** (schema: `appealio/atlas.py:AtlasRecord`)

| Field | Values |
|---|---|
| `reasoning_present` | whether the reviewer gives any reasoning beyond the verdict |
| `verdict` | overturned / upheld / partial / unclear, read from the text. Used only as a consistency check; the analysis uses the official `Determination`. |
| `treatment`, `indication` | normalized: generic drug name, or a short service name |
| `area` | 29 treatment areas, e.g. `glp1_weight_loss`, `glp1_diabetes`, `mh_level_of_care` (residential/inpatient/PHP/IOP), `autism_aba`, `gender_affirming`, `oncology_drug`, `oncology_radiation`, `genetic_testing`, `immunology_biologic`, `post_acute_care`, `other` |
| `plan_rationale` (+ `plan_rationale_explicit`) | not_medically_necessary, experimental_investigational, step_therapy_not_met, wrong_level_of_care, insufficient_documentation, plan_criteria_not_met, cosmetic, out_of_network_or_provider, quantity_dose_frequency, not_stated, other |
| `decisive_reason`, `other_reasons` | Pro-patient: standard_of_care, fda_approved_for_indication, guideline_supports (named body), literature_supports, failed_prior_treatments, clinical_severity, safety_risk_of_delay, no_alternative. Pro-plan: insufficient_evidence, guideline_does_not_support, documentation_missing, alternatives_not_tried, lower_level_appropriate, not_indicated_for_patient, treatment_risk, cosmetic_or_custodial. Neither: other, none_stated. |
| `guideline_bodies` | acronyms of the guideline bodies or criteria sets cited (NCCN, ASAM, LOCUS, WPATH, …) |
| `fda_status` | approved_for_indication / off_label / not_approved / not_mentioned |
| `n_studies_cited`, `panel_split` | count of studies cited; whether a multi-reviewer panel disagreed |
| **`cc_fda`, `cc_guideline`, `cc_step`** | **clear-cut error flags, set only on overturns and only when the reviewer says so explicitly.** `cc_fda`: FDA-approved for this patient's indication. `cc_guideline`: a *named* guideline or society recommends it for this patient's situation (ASAM, LOCUS and CALOCUS count). `cc_step`: the patient already tried and failed, or cannot use, at least one standard alternative. |

**Clear-cut wrongful denial**
- **Definition (`cc_any`):** an overturned decision with reasoning, where the reviewer explicitly states at least one of the three criteria.
- **Stricter variant (`cc_strict`):** FDA label or named guideline only, excluding "failed step therapy" alone.
- **Why two:** step-therapy failure is common and is the weakest of the three as evidence of plan error.

**Text-grounding guards** (added after validation, §3.2): `fda_status`/`cc_fda` count only if the Findings mention the FDA, and `plan_rationale` counts only if the Findings say why the plan denied (regex in `atlas_analyze.py`). Raw values are kept as `*_raw`.

## 3. Method and validation

### 3.1 Extraction
- **How it ran:** 42,749 requests through the OpenAI Batch API in 9 chunks (`appealio/batch.py`; 50% of list price).
- **Settings:** gpt-5-mini, `reasoning_effort=minimal`, strict JSON-schema structured output.
- **Result:** every request completed and validated (0 failures).
- **Cost:** mean 2,406 input and 138 output tokens; **$18.77** conservatively costed (cached-input discounts ignored).
- **Text-vs-label check:** the text's verdict agrees with the official Determination in **98.95%** of decisions. In 307 the text reads as an overturn but the official label is "upheld", and in 142 the reverse. Spot checks show genuine source errors, e.g. MN02-1056 and r03688, whose text says "medically necessary … denial should be upheld". This is a data-quality finding for DATASHEET §2.

### 3.2 Validity

**Agent labels (made by an LLM agent, Claude — not a human).**
- **Sample:** 100 random decisions outside the pilot sets.
- **Who labelled them:** the agent that built the atlas, reading each Findings text blind to every model's output, against the frozen taxonomy. They are careful labels, but **they come from an LLM, not a human expert**.
- **Cross-check:** a second model family (`google/gemini-3.8-flash` via OpenRouter, same prompt) on 300 decisions, including the 100 agent-labelled ones.
- **Statistics:** Cohen's κ with 1,000-sample bootstrap 95% CIs (`results/atlas.json → validation`).

| Field | Hand vs extractor (n=100) κ [95% CI] | Gemini vs extractor (n=300) κ | Gemini vs hand (n=100) κ |
|---|---|---|---|
| verdict | 1.00 | 0.98 | 1.00 |
| reasoning present | 1.00 | 0.91 | 1.00 |
| **clear-cut (any)** | **0.87 [0.76, 0.96]** | **0.88** | 1.00 |
| cc_fda | 1.00 | 0.98 | 1.00 |
| cc_guideline | 0.81 [0.64, 0.93] | 0.85 | 1.00 |
| cc_step | 0.75 [0.56, 0.90] | 0.76 | 1.00 |
| reason direction (pro-patient / pro-plan) | 0.83 [0.71, 0.92] | 0.88 | 0.94 |
| decisive reason (18 classes) | 0.56 [0.46, 0.67] | 0.62 | 0.80 |
| area (29 classes) | 0.64 [0.54, 0.74] | 0.60 | 0.91 |
| fda_status (guarded) | 0.94 | 0.92 | 1.00 |
| plan_rationale (guarded) | 0.91 | 0.88 | 0.91 |
| treatment name (token match) | 90% | 93% | 94% |

**What validation found, and why it matters.**
- **Two systematic errors before the guards.**
  - The extractor filled `fda_status` from world knowledge (κ 0.47 unguarded; e.g. "Harvoni is FDA-approved" when the text never mentions the FDA).
  - It inferred `plan_rationale` from the IMR type or the reviewer's framing (**κ 0.10 unguarded**). The plan's reason is stated in only 6/100 agent-labelled-labelled Findings, and the regex matches exactly those 6.
  - The guards restore κ to 0.94 and 0.91. They were designed on the same 100 labels, so they are disclosed as post-hoc. Their agreement with Gemini (κ 0.92 and 0.88 on 300, 200 of them unseen) is the out-of-sample check.
  - **Why it matters:** an atlas that reports "FDA-approved" or "the plan said X" from model memory would invent evidence.
- **The clear-cut flag is reliable but over-called.**
  - Against the agent labels: sensitivity 1.00 and specificity 0.91 (37 extractor positives vs 31 agent-labelled).
  - Among overturns that is 77% vs 65% in the sample.
  - We therefore also report a Rogan–Gladen misclassification-corrected estimate.
  - Most errors are `cc_step`, where the boundary between "tried other things" and "failed the standard alternative" is fuzzy.
- **Fine-grained labels are only moderately reliable.**
  - Decisive reason (κ 0.56) and area (κ 0.64) are moderate.
  - Most disagreements sit between neighbouring classes: other_drug vs other_specialty_drug; insufficient_evidence vs not_indicated_for_patient; standard_of_care vs literature_supports.
  - The binary direction is reliable (κ 0.83), and the focus areas (GLP-1, mental-health level of care, autism, gender-affirming care, oncology) are lexically distinct.
  - The playbook therefore reports "reason mentioned" shares, which pool decisive and supporting reasons, rather than a single decisive class.
- **Gemini agrees with the agent labels more than gpt-5-mini does** (κ 0.80 vs 0.56 on decisive reason; 1.00 vs 0.87 on clear-cut). gpt-5-mini at minimal effort is the cheaper, noisier extractor. Re-extracting all 42,749 decisions with Gemini 3.8 Flash would cost about $240 at the observed $0.0056 per decision, or about $120 at OpenRouter batch pricing. That is over this study's budget, so the misclassification correction is the cheaper remedy.

## 4. Findings

### RQ1. Why plans deny, and why reviewers overturn or uphold

- **The plan's own reason is almost never in the public record.**
  - Only **11.0%** of Findings state why the plan denied (4,690 decisions), almost all from 2001–2006 and 2018–2019.
  - When it is stated, it is generic: not medically necessary 67%, experimental/investigational 27%, level of care 1.5%, plan criteria 1.4%, cosmetic 1.4%, documentation 0.9%, step therapy 0.7%.
  - **Why it matters:** DMHC's public data cannot show *how* plans justify denials. Auditing plan reasoning needs the denial letters, which the data does not include.
- **Why reviewers overturn** (decisive reason, 21,883 overturns with reasoning):
  - literature supports 23.7%, clinical severity 23.2%, named guideline supports 22.9%, failed prior treatments 15.0%, FDA-approved for the indication 7.5%, standard of care 5.7%.
  - Counting every reason mentioned: clinical severity 77%, standard of care 67%, literature 66%, failed prior treatments 53%, guideline 34%, FDA label 16%.
- **Why reviewers uphold:** insufficient or unproven evidence is decisive in **58.8%** of upholds, then guideline does not support 9.2%, alternatives not tried 5.9%, documentation missing 5.7% and lower level of care appropriate 5.1%.
- **Guidelines cited in overturns:** AASLD and IDSA (hepatitis C, about 1,000 each), ASAM 729, LOCUS 703, NCCN 511, AAOS 509, CALOCUS 384, APA 372, ACR 367, AACE 285, WPATH 135. NCCN is also the body cited most often in *upholds* (596), so oncology guidelines cut both ways.
- **Split panels:** 5.4% of decisions [5.2, 5.7] record a split multi-reviewer panel.

### RQ2. How common are clear-cut wrongful denials?

(Rates are among decisions with reasoning, Wilson 95% CIs. `figures/atlas_trend.png`, `figures/atlas_areas.png`)

| | Rate |
|---|---|
| Overturned (all 42,749) | 52.5% [52.0, 53.0] |
| **Clear-cut wrongful denial, share of overturns** | **64.6% [63.9, 65.2]**; misclassification-corrected **61.2%** |
| Clear-cut, share of all decisions | 34.3% [33.9, 34.8] (14,130 decisions) |
| Strict (FDA label or named guideline), share of overturns | 40.5% [39.9, 41.2] |
| … reviewer states FDA-approved for the indication | 12.6% of overturns |
| … named guideline recommends it | 32.2% |
| … failed or contraindicated standard alternatives | 46.0% |

**Trend.**
- **Raw shares:** clear-cut wrongful denials were 27.4% of decisions in 2016 and **56.4% in 2025**. As a share of overturns they rose from 48.9% to 77.9% (83.1% in 2024).
- **Trend test** (logistic regression on year, 2016–2025, the era with one consistent Findings format): OR **1.15 per year [1.14, 1.16]**.
  - Adjusted for Findings length and IMR type: OR 1.12 [1.11, 1.13].
  - Among overturns only: OR 1.16 [1.14, 1.17].
  - Strict definition: OR 1.14 [1.13, 1.15].
  - Overturns themselves rose more slowly: OR 1.10 [1.09, 1.11].
  - So the growth is not only "more overturns". A rising share of overturns are ones where the reviewer says the plan went against FDA labelling, a named guideline or documented step-therapy failure.
- **Why the pre-2016 line is not comparable:** 2001–2006 Findings are short case summaries (often verdict only), and 2007–2014 texts are truncated before the verdict (shaded in the figure).

**By treatment area** (2001–2026; trend = OR per year, 2016–2025)

| Area | n | Overturned | Clear-cut (% of decisions) | Clear-cut (% of overturns) | Trend in clear-cut share |
|---|---|---|---|---|---|
| GLP-1 for weight (semaglutide, tirzepatide) | 1,597 | **87.4%** [85.6, 88.9] | **74.3%** [72.1, 76.4] | 85.1% | OR 1.25 [1.13, 1.38] |
| Gender-affirming care | 267 | 82.8% [77.8, 86.8] | 64.4% [58.5, 69.9] | 77.8% | OR 1.23 [1.08, 1.41] |
| Other specialty drugs (hep C, …) | 2,676 | 77.8% | 68.4% | 87.8% | flat |
| GLP-1 for diabetes | 334 | 70.1% | 53.3% | 76.1% | flat |
| Autism (ABA etc.) | 1,038 | 68.1% [65.2, 70.9] | 28.8% [26.1, 31.6] | 42.3% | flat; overturns *falling* (OR 0.90 [0.84, 0.96]) |
| Mental-health level of care | 4,780 | 60.3% [58.9, 61.7] | 50.5% [49.1, 51.9] | 83.7% | **OR 1.44 [1.40, 1.49]** |
| Immunology biologics | 953 | 63.3% | 51.5% | 81.4% | OR 1.19 |
| Cancer drugs | 447 | 46.5% [42.0, 51.2] | 27.3% [23.4, 31.6] | 58.7% | OR 1.11 [1.01, 1.22] |
| Cancer radiation (incl. proton) | 679 | 40.9% | 18.0% | 43.9% | OR 1.18 [1.07, 1.28] |
| Imaging & diagnostics | 4,024 | 48.0% | 15.0% | 31.3% | OR 1.13 |
| Reconstructive / cosmetic | 940 | 34.9% | 13.6% | 39.0% | falling (OR 0.84) |
| Post-acute (SNF, home health) | 381 | 18.4% | 4.7% | 25.7% | flat |

**What stands out.**
- **GLP-1 for weight is the most lopsided area in the dataset.**
  - Almost 9 in 10 appealed denials are overturned, and 3 in 4 decisions are clear-cut.
  - In the typical overturn the reviewer states that the drug is FDA-approved for chronic weight management at the patient's BMI (FDA label cited in 53% of overturns). The plan's preferred alternatives have usually failed or are contraindicated (69%).
  - Volume went from 14 decisions in 2021 to 604 in 2024.
- **Mental-health level of care changed sharply in 2020.**
  - Overturns rose from 53% (2019) to 84% (2020), and the clear-cut share from 46% to 81%.
  - Reviewers increasingly score the patient on a named criteria set (ASAM, LOCUS, CALOCUS-CASII) and find the plan's denial inconsistent with it.
  - The timing coincides with the *Wit v. United Behavioral Health* ruling (2019) and California SB 855 (2020/21), which require generally accepted criteria. We describe the coincidence and do not test causation.
- **Autism ABA is overturned often, but rarely clear-cut** (42% of overturns). Wins rest on clinical severity, standard of care and literature, not on labels or guidelines, and the overturn rate has fallen since 2016.

### RQ3. Arguments and delay

**Associations with the outcome within strata.**
- **Method:** Mantel–Haenszel odds ratios pooled over treatment category × IMR type × era strata (`results/atlas.json → rq3.associations_mh`).
- **Caveat:** these are post-hoc. A reviewer who has decided to overturn writes the supporting reasons, so read them as "which arguments accompany wins", not as effects.

| Feature in the Findings | Overturn with / without | MH odds ratio [95% CI] |
|---|---|---|
| Failed prior treatments documented | 81.4% / 38.3% | **7.17 [6.79, 7.58]** |
| FDA-approved for the indication stated | 78.3% / 50.7% | **2.76 [2.52, 3.02]** |
| At least one study cited | 60.7% / 50.4% | 1.51 [1.43, 1.58] |
| Named guideline cited | 62.5% / 49.4% | 1.33 [1.26, 1.40] |
| Split panel | 55.4% / 53.1% | 1.68 [1.50, 1.88] |
| Plan's stated reason = insufficient documentation (n=44) | 11.4% / 53.2% | 0.17 [0.07, 0.44] |
| Plan's stated reason = plan criteria not met (n=66) | 24.2% / 53.2% | 0.41 [0.24, 0.73] |
| Plan's stated reason = wrong level of care (n=70) | 20.0% / 53.2% | 0.40 [0.22, 0.73] |
| Plan's stated reason = experimental (n=973) | 38.5% / 53.5% | 0.96 [0.80, 1.17], none once IMR type is stratified |

- **Documentation is the actionable lever.** "Failed prior treatments documented" has by far the largest within-stratum association, and documentation gaps are the leading pro-plan reason after "insufficient evidence".
  - In autism ABA, documentation missing appears in 38% of upholds.
  - In mental-health level of care, "a lower level of care is appropriate" appears in 42% of upholds, and missing documentation in 25%.
  - **Why it matters for appeals:** the difference between winning and losing is often what the record shows, and a patient or physician can change that before filing.

**Playbook** (`data/atlas/playbook.json`, `figures/atlas_reasons.png`): per area, the reasons cited in wins, the guidelines cited in wins, and the reasons cited in losses. Examples:
- GLP-1 for weight: literature 87%, clinical severity 84%, failed alternatives 69%, FDA label 56%; cited bodies AACE, ADA, Endocrine Society. Losses: insufficient evidence 61%, not indicated 25%.
- Gender-affirming care: clinical severity 96%, standard of care 83%, guideline 68% (WPATH, Endocrine Society). Losses: cosmetic 39%.
- Cancer drugs: literature 91%, standard of care 73%, FDA label 33% (NCCN, ASCO). Losses: insufficient evidence 87%, guideline does not support 34%.

**Delay** (`figures/atlas_delay.png`; DaysToReview is days from receipt to the IMR decision)

| Group | n | Median days [IQR] |
|---|---|---|
| Clear-cut overturn | 13,944 | 15 [6, 21] |
| Other overturn | 8,183 | 19 [8, 21] |
| Upheld | 19,931 | 19 [8, 21] |

- The 4-day pooled gap (bootstrap CI [−4, −3]) **is entirely a mix effect**: clear-cut cases are more often expedited.
- Within IMR type, clear-cut cases wait exactly as long as other cases:
  - standard: median 21 vs 21 days, difference 0 [−1, 0];
  - expedited: 5 vs 4 days.
- 6.9% [6.4, 7.4] of standard-track clear-cut cases took more than 30 days.
- Clear-cut cases sum to **206,293 patient-days** spent in IMR alone, on top of the plan's internal appeal, which the data does not record.
- **Why it matters:** IMR applies no fast lane to denials that contradict a label or guideline on their face. A triage rule that flagged clear-cut patterns, such as GLP-1 on-label or ASAM-documented level of care, could shorten review for most of these patients.

### RQ4. Does the playbook improve appeal letters?

**Setup** (`scripts/atlas_rq4.py`, `results/atlas_rq4.json`)
- **Cases:** the first 40 IMR-Appeal test cases (2024–2025) that already had scored baseline and v2 letters.
- **New system, `baseline+atlas`:** the identical one-shot gpt-5-mini baseline prompt, plus:
  - a playbook block for the case's area, and for its treatment where ≥15 past overturns exist (as for semaglutide);
  - an instruction to use it only where the case file supports it.
- **Leakage control:** the playbook comes from atlas rows dated ≤2023 only, and the area and treatment are classified from the outcome-blind case file.
- **Scoring:** the benchmark's own scorer and judge (`benchmark_eval.score_letter`, gpt-5-mini). The comparison is paired against the existing scores for the same cases; Wilcoxon tests, Holm-corrected across 6 tests.

| System (n=40) | Reviewer-reason coverage | Unsupported-claim rate | Patient fabrications / letter | Letters with a patient fabrication |
|---|---|---|---|---|
| baseline (one-shot) | 0.898 [0.85, 0.94] | 0.263 [0.21, 0.31] | 0.63 [0.08, 1.38] | 6 |
| **baseline + atlas playbook** | **0.903 [0.85, 0.95]** | 0.232 [0.19, 0.27] | 0.28 [0.00, 0.70] | 2 |
| v2 (Appealio agent) | 0.886 [0.83, 0.94] | **0.026** [0.01, 0.05] | 0.25 [0.03, 0.58] | 4 |

**Paired differences (playbook minus comparator).**
- vs baseline: coverage +0.005 [−0.03, 0.04]; unsupported rate −0.031 [−0.08, 0.02]; patient fabrications −0.35 [−1.18, 0.35]. All Holm p = 1.0.
- vs v2: coverage +0.017 [−0.03, 0.06], p = 1.0; unsupported rate **+0.207 [0.16, 0.25]**, Holm p = 2.6e-6.

**Result: a null on coverage.**
- The playbook did not raise reviewer-reason coverage. On this sample the one-shot baseline already argues about 90% of the reviewer's reasons, so there is little headroom: the benchmark reasons are mostly the generic winning arguments (FDA label, guideline, failed alternatives, severity) that a capable model produces without help.
- It did not raise fabrication either. The point estimates moved the right way (fewer unsupported claims, 2 vs 6 letters with an invented patient fact), but not significantly at n=40.
- It does not replace the grounding in the v2 pipeline, which still has about 9× fewer unsupported claims.
- **Why it matters:** the atlas's value is as public evidence about denials and as a reviewer-side triage signal (RQ2–RQ3), not as a prompt add-on for letter coverage. A playbook could matter more for weaker models or for areas where the generic arguments fail (autism ABA, oncology, imaging), but 40 cases cannot show that.
- **Minor:** the RQ4 playbook text kept a placeholder guideline token ("OTHER") that the main analysis filters out. It was present in a few prompts and is unlikely to matter.
- **Cost:** $0.41 in total (letters $0.18, area classification $0.01, scoring $0.23).

## 5. Limitations

- **Selection.**
  - Only denials that were appealed all the way to IMR appear. Fewer than 1% of denials are appealed (REPORT §2), and patients who reach IMR are those with stronger cases or more resources.
  - Rates here are conditional on reaching IMR, not rates of wrongful denial among all denials. The clear-cut share is a lower bound on how often plans issue such denials only under assumptions we cannot test.
- **No insurer in the data.** We cannot attribute patterns to plans, which is the most policy-relevant cut.
- **Post-hoc text.** Findings justify a decision already made. RQ3 associations are not causal, and "clear-cut" is the reviewer's framing, not an independent clinical audit of the plan.
- **LLM extraction errors.**
  - Fine-grained labels are moderate (κ 0.56–0.64).
  - The clear-cut flag is over-called (specificity 0.91; corrected estimate 61% vs 65% observed).
  - The text-grounding guards were tuned on the agent-label set.
  - The hand labels were made by the agent itself (an LLM) rather than a human annotator. A human-expert label set is the clear next step.
- **Format drift.** The structure of the Findings changed in about 2007 and 2015–2016, so trends before 2016 mix real change with documentation change. We report 2016–2025 trend tests and adjust for text length.
- **Partial 2026** (546 rows) is in the atlas and the area tables but excluded from trend tests.
- **Taxonomy boundaries.** `other` (10%) and `other_drug` absorb cases that a richer taxonomy would split. The treatment-name normalization is light (rule-based merges only).

## 6. Cost

- **OpenAI** (gpt-5-mini, Batch, conservative list-price accounting): **$18.77**. Pilots: $1.14 (gpt-4.1-mini $0.64, gpt-5-mini $0.51). RQ4: $0.41. **Total OpenAI: $20.32.**
- **OpenRouter** (Gemini 3.8 Flash cross-check, 300 decisions): **$1.67**.
- Every call is logged to `logs/atlas.jsonl`.

## 7. Reproduce

```bash
.venv/bin/python scripts/atlas_build.py pilot --n 200 --model gpt-5-mini --out data/atlas/pilot_v1f_5mini.jsonl
.venv/bin/python scripts/atlas_build.py submit --model gpt-5-mini --chunk 5000
.venv/bin/python scripts/atlas_build.py collect --wait
.venv/bin/python scripts/atlas_build.py merge
.venv/bin/python scripts/atlas_build.py cross --model google/gemini-3.8-flash --n 300
.venv/bin/python scripts/atlas_build.py handsheet --offset 0 --batch 10   # blind sheet for hand labels
.venv/bin/python scripts/atlas_analyze.py
.venv/bin/python scripts/atlas_rq4.py gen --n 40 && .venv/bin/python scripts/atlas_rq4.py score && .venv/bin/python scripts/atlas_rq4.py report
```
