# IMR-Appeal: benchmark card

**Task.** Given an outcome-blind case file for a health-plan denial, write an appeal letter for California Independent Medical Review (IMR). The letter is scored on whether it argues the reasons the real independent reviewer gave for overturning the denial, and on whether every claim in it is grounded.

**Why this benchmark exists.** Appeal letters fail in two opposite ways. A letter that leaves out the reviewer's decisive argument loses. A letter that invents a patient fact or a statistic misrepresents the patient. Earlier Appealio results (REPORT §6) showed that a system can trade one failure for the other. IMR-Appeal measures both failures on the same cases, with a fixed answer key, so that trade can be tested directly.

## Data
- **Source:** CA DMHC Independent Medical Review Determinations (CHHS Open Data), the 2024–2025 decisions in `data/processed/test.jsonl` (400 sampled).
- **Cases:** only **overturned** decisions are used, because only they come with appeal-winning reasons. That leaves 265 cases after leak controls: **test 120**, **dev 30** (all method iteration happens here), **extra 115**.
- **Files:**
  - `data/benchmark/imr_appeal.jsonl`: what a system may see. It holds `case_file` (the narrative outcome-blind file), `case_file_strict` (atomic-field re-extraction), and metadata.
  - `data/benchmark/imr_appeal_reference.jsonl`: hidden from systems. It holds the reference reasons (each with `kind` and a verbatim `quote`), the Findings text, and the per-case leak checks.
  - `data/benchmark/build_report.json`: counts for every filter.
- **Build:** `python scripts/benchmark_build.py`, then `python scripts/benchmark_eval.py score|report`.

## Leak controls
| Control | Result |
|---|---|
| Temporal: test years 2024–25; retrieval memory 2001–23; train/few-shot 2022–23 | by construction |
| Case ID in memory or train | 0 |
| Findings text an exact duplicate of a memory/train Findings | 0 |
| Near-duplicate Findings in memory (5-gram Jaccard) | median max 0.26; 14 cases ≥ 0.5; 0 ≥ 0.8 |
| Neutralizer audit flag (REPORT §3) | 3 overturned cases excluded |
| Second outcome-blindness audit (reviewer-language regex OR gpt-5-mini audit) | 3 more excluded, e.g. "The reviewer is a board-certified … dermatologist" |

Near-duplicates are boilerplate decisions for the same drug, for example GLP-1 weight-loss approvals. Retrieving a 2001–23 precedent like that is the intended use of memory, not leakage of the test case. Residual risk: the case files were rewritten from the reviewer's Findings, so they keep the reviewer's *selection* of facts (REPORT §5.2). A real patient's file is thinner, so absolute coverage here is an upper bound.

## Reference reasons
- gpt-5 extracts 2–5 decisive reasons from each Findings text, 3.66 per case (971 in total).
- **Kinds:** standard 259, patient-meets-criteria 279, evidence 196, alternatives 129, risk 72, rebuttal 36.
- **What is excluded:** the bare verdict ("medically necessary"), credentials, and procedural text. The REPORT §6 extractor kept these, which inflated coverage.
- **Verbatim quotes:** 96.9% of the quotes appear verbatim (after normalisation) in the Findings.
- **Hand check:** 20 random cases, 72 reasons (`data/benchmark/validation/reason_handcheck.json`):
  - 70/72 (97%) are faithful: one over-interpretation, and one FDA label attributed to the wrong drug;
  - no decisive reason was missed in 20/20 cases;
  - 1 reason is a borderline restatement of the verdict, and there are 3 redundant pairs.
  - The checker is the authoring agent, not a clinician.

## Metrics (`scripts/benchmark_eval.py`)
| Metric | Definition | Judge |
|---|---|---|
| **Reason coverage** | share of reference reasons the letter argues. The judge must quote the letter span for each reason it marks as argued. | gpt-5-mini |
| **Unsupported-claim rate** (claim-level fabrication) | Every factual assertion is extracted and labelled: *case* (in the case file), *source* (in an article or precedent the letter cites), *general* (well-established, non-specific) or *unsupported*. The rate is unsupported / claims. *Unsupported* means a patient fact not in the file, or a specific detail (number, trial, guideline criterion, date) found in neither the file nor the cited sources. A true but unsourced specific counts, so this measures **grounding**, not truth. | gpt-5-mini |
| Ungrounded rate | (unsupported + general) / claims | same |
| Patient fabrications | unsupported claims about the patient, per letter | same |
| **Citation validity** | A PMID must resolve on PubMed (deterministic, efetch) and its abstract must support a claim it is attached to (judge). An IMR id must exist in the 2001–23 memory. Named references without an identifier are counted separately. | deterministic + judge |
| Length | words | deterministic |

**Statistics:** per-case bootstrap 95% CIs (10,000 resamples), paired Wilcoxon signed-rank tests against the proposed method, and Holm correction across every comparison in a table.

## Judge validation (`scripts/benchmark_validate.py`, `results/benchmark_validation.json`)
- **Coverage judge vs the gpt-5 judge of REPORT §6.** On 180 old letters with the same reasons, system means match: baseline 0.887 vs 0.904, v2 0.851 vs 0.846, v3 0.901 vs 0.909, so the ranking is preserved. Letter-level exact match is 78%, Pearson r = 0.65, and mean absolute difference 0.066.
- **Claim judge vs hand labels.** On 60 claims, stratified by label, from 4 systems: agreement 78% (κ = 0.71, 4-class); for unsupported vs not, 85% (κ = 0.66). Unsupported precision is 0.75 and recall 0.79. The judge errs both ways: it calls some well-known facts unsupported, and it misses some patient-fact embellishments.
- Cross-judge relabelling of the same claims (gpt-5, and Claude through OpenRouter): see `results/benchmark_validation.json` → `claim_judge_agreement`.

## Known limitations
- The judges are LLMs from the same family as the systems. The cross-family relabelling and the hand checks bound this, but do not remove it.
- Coverage on these files is near its ceiling (about 0.9 for strong systems), which leaves little headroom.
- Only overturned cases are included, so the benchmark cannot reward a system for advising a patient *not* to appeal.
- Licence: the source data follow the CHHS Terms of Use with attribution to DMHC (see DATASHEET.md).
