# External validity: does Appealio's triage model work outside California?

**Short answer: no.** The California-trained triage stack scores AUC 0.90 on California's held-out years. Applied zero-shot to two other jurisdictions, it falls to near chance:
- Texas IRO decision letters (text): AUC **0.56** [0.50, 0.61].
- New York DFS external appeals (structured fields only): AUC **0.54** [0.51, 0.58].

California's Platt calibration does not transfer either. Re-fitting it on 100 local cases fixes the calibration error, but only by collapsing every prediction toward the local base rate; no case-level discrimination comes back. The 0.83–0.86 strict-file AUC reported in REPORT §5.2 should therefore be read as **California-specific**. No claim about other states or programs is supported.

Script: `scripts/external_eval.py`. Results: `results/external_tx.json`, `results/external_ny.json`, `results/figures/external_calibration.png`. Spend: $3.83 OpenAI (log: `logs/eval_external.jsonl`) and $0 OpenRouter.

---

## 1. Sources searched

| Jurisdiction | Source | Per-case text? | Outcome? | Used? | Why |
|---|---|---|---|---|---|
| **Texas** | TDI, *IRO Decisions – Workers' Compensation* (`tdi.texas.gov/medcases/iro/<year>/<month>/`) | **Yes**: redacted full decision letters (PDF) | Yes (checkbox) | **Yes, text test** | The only official source found with per-case clinical text and outcome |
| **New York** | DFS *External Appeals Searchable Archive*, "Export all data by year (Excel)" | **No**: DFS removed case summaries "to better protect personal information" | Yes | **Yes, structured test** | 63,499 rows, 2019–2026, with diagnosis, treatment, denial reason, coverage, age band and sex |
| New York (old summaries) | Wayback Machine copies of pre-removal case pages | Possibly | Yes | No | DFS withdrew the summaries on privacy grounds. Scraping archived copies would undo that decision. |
| Washington | OIC *Independent review decisions* lookup (since 2016) | Unknown ("full details" link) | Yes | No | ASP.NET postback search. Automated POSTs are 302-redirected to the home page (tried urllib and curl with cookies, referer and origin), so results could not be retrieved without a browser. The site says "non-commercial use only". |
| Oregon | DFR quarterly IRO decision report (Excel) | No; redacted synopses by email request only | Yes | No | Structured only, and NY already covers that design at a larger scale |
| Federal (HHS-administered FERP / MAXIMUS) | CMS pages | No public decision archive found | – | No | The HHS "searchable appeals database" covers Medicare Part C/D IRE, a different program |
| Pennsylvania, Maryland | Insurance Department hearing digests; annual MIA appeals reports | No case-level external-review data | Aggregate only | No | – |
| data.ny.gov | Socrata catalog search for "external appeal" | – | – | No | No external-appeal dataset is listed |

**Licensing and terms**
- **New York DFS:** the site disclaimer grants "permission to reproduce and distribute all information available on this website" for non-commercial use, provided contents are unaltered and DFS is credited. We redistribute nothing. The raw export is kept locally in `data/external/ny/raw/` for reproducibility, and `ny_all.csv` is a lossless conversion of it.
- **Texas TDI:** the decisions are published because Texas Labor Code §413.031 requires it. TDI's archived web guidelines treat agency-created material as "largely public domain", and its linking policy allows unrestricted linking. We found no explicit open licence, so we claim none. The PDFs are kept locally, attributed to TDI, and not redistributed.
- **Not committed** (per instructions). `data/external/` holds raw third-party records, so it should be added to `.gitignore` before any commit.

## 2. Preprocessing

All downloads were saved to fresh directories (`data/external/<state>/raw/`) and treated as untrusted. Every parser runs under `python -I` from `scripts/`.

### Texas, the text test (n = 561)
1. **Fetch:** 590 PDFs listed for 2024–2025, the same years as California's test set. These are all public decisions; the TDI listing had no files for May 2024 or November 2025.
2. **Parse** (`pypdf`): extract the *Patient clinical history [summary]* section, which ends where the *Analysis and explanation of the decision* begins, plus the *service in dispute*.
   - Header regexes tolerate pypdf's split and clipped headers ("CLI NICAL", "ALYSIS").
   - The analysis section and the outcome block are never shown to any model.
3. **Label:**
   - 365 letters have a machine-readable ☒ checkbox.
   - In 198 letters the checkbox renders as a bare "X", which is also the redaction token. These were labelled by gpt-5-mini reading the hidden analysis section. The labeller agreed with the checkbox on **80/80** validation letters.
   - 23 PDFs were dropped because they had no parseable sections or the outcome was unclear (590 → 567).
   - "Partially overturned" counts as a patient win, as in New York. Excluding partials does not change any conclusion (`sensitivity_excl_partial`).
4. **De-duplication:** amended re-issues were removed by word-5-gram Jaccard > 0.6, keeping the amended version. This left 563 cases.
5. **Neutralization:** the **same `NEUTRALIZE` prompt, `CaseFile` schema, `CHECK` prompt and gpt-5-mini model as `scripts/neutralize.py`**, imported directly. Two workers'-comp notes were appended, because the pilot showed they were needed:
   - (a) The carrier's utilization-review rationale is the plan's denial reason, which the patient knows from the denial letter, so it goes in `plan_denial_reason`.
   - (b) For the leak checker only: quotes from the carrier's *prior* reviewers, including "the prior denial was upheld on reconsideration", are not outcome leakage.
   - Without (b), the pilot flagged 15 of 20 files for language that every case shares.
   - With both notes, 2 of 563 files were flagged and excluded, leaving **561**.
6. **Redaction is heavy.** The requested service is redacted to "X" in **61%** of case files, and 6% of all history tokens are "X". This is the dataset's main limitation (§5).

### New York, the structured test (n = 1,000)
- One row per unique case number: 62,249 of 63,499 rows.
- Test set: a random 1,000 cases from 2024–2025.
- Case file built only from fields known before the decision: treatment category, sex, age band, diagnosis category, coverage type and denial reason. Health plan and review agent are omitted, because the California stack never sees plan identity.
- For the California metadata model, New York categories were hand-mapped to California's (`NY_TO_CA_*` in the script; 99.1% of test cases mapped).

## 3. Leakage audit (Texas)
The audit mirrors `scripts/leakage_audit.py`; output is in `data/external/tx/audit.json` and `results/external_tx.json → leakage_audit`.

| Probe | Result | Reading |
|---|---|---|
| LLM leak check | 2/563 flagged (0.5% of overturned, 0.3% of upheld) | No outcome-correlated flagging |
| Judgment vocabulary left in files (overturn/upheld/reviewer/medically necessary/…) | 1.25 vs 1.15 hits per file; AUC of hit count **0.52** | The vocabulary does not separate outcomes |
| California-trained TF-IDF probe → Texas | AUC 0.55 [0.50, 0.60] | California's documentation cues ("records", "lack of") don't transfer |
| **Texas 5-fold CV TF-IDF probe** (in-domain) | AUC **0.64** [0.59, 0.69] | The files carry *some* locally learnable signal. Top "upheld" terms: *the record, no, documented as, findings documented*. Top "overturned" terms: *CRPS, upper extremity, lifting, denial letter, MRI report*. |
| Case-file length (within Texas) | AUC 0.60 | A spurious-cue ceiling. California's length model applied here scores 0.40, so the length cue **reverses direction** across states. |
| Strict re-extraction (atomic facts, same `STRICT_SYS`), re-scored | zero-shot 0.578 [0.53, 0.63]; RAG 0.558 [0.51, 0.61] | Narrative − strict ΔAUC = −0.02 [−0.07, 0.03] (zero-shot) and −0.01 [−0.06, 0.04] (RAG) |

**Why it matters:**
- In California, strict re-extraction *removed* 0.05–0.07 AUC of phrasing artefacts. In Texas it removes nothing. There is no phrasing advantage for the model to exploit, so the low transfer AUC is not hiding a leak.
- The in-domain probe (0.64) beats the zero-shot LLM (0.56). Texas outcomes are partly predictable from these files, but **not by California's learned notion of a winnable case**.

## 4. Results

### 4.1 Base rates differ sharply
| Population | Overturn rate |
|---|---|
| California test, 2024–25 (DMHC IMR) | **0.691** |
| California calibration set, 2022–23 | 0.629 |
| California memory, 2001–23 | 0.498 |
| **Texas IRO, workers' comp, 2024–25** | **0.340** (154 overturned + 37 partial / 561) |
| **New York DFS, 2024–25 test sample** | **0.510** |
| New York by year, 2019 → 2026 (incl. partial) | 0.38, 0.43, 0.46, 0.47, 0.45, 0.49, 0.52, 0.54 |

New York shows the same upward drift as California, but about 20 points lower. Texas workers' comp is half California's rate. **Why it matters:** a percentage shown to a patient carries California's prior. That would overstate a Texas worker's odds of winning by roughly 2×.

### 4.2 Discrimination and calibration (95% bootstrap CIs, 1,000 resamples)

**Texas (n = 561, text):**

| Arm | AUC | Brier | Log-loss | ECE |
|---|---|---|---|---|
| Constant at local base rate (reference) | 0.500 | 0.225 | 0.641 | 0 |
| Zero-shot gpt-4.1-mini, raw | **0.558** [0.504, 0.610] | 0.380 [0.341, 0.418] | 3.25 [2.84, 3.68] | 0.372 [0.337, 0.416] |
| ↳ + California Platt | 0.558 | 0.277 [0.259, 0.297] | 0.767 [0.723, 0.812] | 0.203 [0.168, 0.245] |
| RAG gpt-4.1-mini (California memory), raw | 0.544 [0.490, 0.597] | 0.384 [0.345, 0.422] | 3.97 [3.51, 4.46] | 0.386 [0.348, 0.426] |
| ↳ + California Platt (= deployed config) | 0.543 [0.490, 0.596] | 0.281 [0.259, 0.304] | 0.791 [0.735, 0.847] | 0.205 [0.173, 0.249] |
| Interpretable criteria LR (trained on CA 2022–23) | 0.553 [0.500, 0.601] | 0.273 [0.250, 0.296] | 0.806 [0.741, 0.876] | 0.195 [0.160, 0.236] |
| Retrieval kNN (California memory) | 0.477 [0.429, 0.528] | 0.279 | 1.64 | 0.205 |
| California length-only model | 0.398 [0.346, 0.448] | 0.299 | 0.794 | 0.270 |

**New York (n = 1,000, structured fields):**

| Arm | AUC | Brier | Log-loss | ECE |
|---|---|---|---|---|
| Constant at local base rate (reference) | 0.500 | 0.250 | 0.693 | 0 |
| Zero-shot gpt-4.1-mini, raw | **0.544** [0.507, 0.578] | 0.499 | 5.55 | 0.497 |
| ↳ + California Platt | 0.544 | 0.277 [0.266, 0.288] | 0.755 [0.730, 0.779] | 0.160 [0.132, 0.193] |
| RAG gpt-4.1-mini, raw | 0.480 [0.446, 0.516] | 0.506 | 6.41 | 0.505 |
| ↳ + California Platt | 0.477 [0.444, 0.513] | 0.362 [0.341, 0.382] | 1.004 [0.953, 1.055] | 0.316 [0.287, 0.348] |
| California metadata LR (mapped categories) | 0.474 [0.439, 0.510] | 0.265 | 0.726 | 0.108 |
| *Local ceiling:* NY metadata LR trained on NY 2019–23 (not zero-shot) | 0.681 [0.649, 0.712] | 0.225 | 0.640 | 0.069 |

**Findings:**
1. **Discrimination does not transfer.** Every California-trained arm is at or barely above chance in both states.
   - Compare California's 0.90 on narrative files and 0.83–0.86 on strict files.
   - RAG over California memory does not help, and in New York it hurts. The retrieved precedents carry California's case mix and outcomes, which is the wrong prior for a different program.
2. **This is a model problem, not an absence of signal.**
   - A New York metadata model trained on New York's own history reaches 0.68 from the same six fields where the California stack gets 0.54.
   - A Texas TF-IDF probe reaches 0.64.
   - Why it matters: what predicts a win is jurisdiction- and program-specific (workers'-comp ODG visit caps; NY Medicaid inpatient and home-care disputes), so a model must be fitted locally.
3. **The raw logprob model is confidently wrong out of domain.** In New York it predicts a mean P(overturn) of 0.04 against a base rate of 0.51 (log-loss 5.5 nats). Structured-only files look like "thin record" cases, which the model learned to call upheld.
4. **The interpretable criteria model fails the same way (0.55).** Its criteria assume a health-plan denial. In Texas, "guideline supports request" is answered *yes* in 0.9% of files and "FDA-approved" in 0%. The checklist does not describe workers'-comp disputes.

### 4.3 Does California's Platt calibration still calibrate?
**Partly, and not well enough to show patients.**
- It removes the saturation blow-up: Texas log-loss falls from 3.25 to 0.77, New York from 5.55 to 0.76.
- But the calibrated probabilities are still worse than a constant at the local base rate on every proper scoring rule (Texas Brier 0.277 vs 0.225; New York 0.277 vs 0.250).
- **Calibration slope** of the California-calibrated zero-shot probabilities on local data:
  - Texas: slope 0.21, intercept −0.67. Predictions are far too extreme, and too optimistic: mean 0.50 vs observed 0.34.
  - New York: slope 0.24.
- Why it matters: §5.3 of the report justifies showing patients a percentage because the calibrated model is reliable. That justification does not carry over to another jurisdiction.

### 4.4 Re-fitting calibration on 100 local cases
200 random splits: fit on 100 local cases, evaluate on the rest. Medians are shown with 2.5–97.5 percentile ranges.

| | Texas zero-shot | Texas RAG | NY zero-shot | NY RAG |
|---|---|---|---|---|
| California Platt (same held-out cases): ECE | 0.202 | 0.206 | 0.160 | 0.316 |
| **Platt re-fit on 100 local**: ECE | **0.053** [0.001, 0.121] | **0.048** [0.001, 0.122] | **0.055** [0.012, 0.122] | **0.050** [0.009, 0.123] |
| Re-fit Brier (constant base-rate reference) | 0.226 (0.225) | 0.227 (0.225) | 0.253 (0.250) | 0.253 (0.250) |
| Re-fit log-loss (reference) | 0.645 (0.641) | 0.647 (0.641) | 0.699 (0.693) | 0.700 (0.693) |
| Intercept-only re-fit (keep CA slope): ECE | 0.143 | 0.196 | 0.076 | 0.185 |

- **Re-fitting cuts ECE about 4×, but only by flattening.** Brier and log-loss land on the constant-base-rate reference, so the re-fitted model says "about 34%" (Texas) or "about 51%" (New York) to everyone (see the figure).
- Shifting only the intercept is not enough, because California's slope is far too steep for these populations.
- Why it matters: 100 local labels fix the honesty of the number but give no case-level advice. Deploying in a new state needs local *training* data, not just a recalibration.

![External calibration](results/figures/external_calibration.png)

*Reliability diagrams for the deployed configuration (RAG gpt-4.1-mini + Platt). Grey: raw log-probabilities. Red: California Platt. Blue: Platt re-fit on 100 local cases (one split, evaluated on the remainder); its points bunch at the local base rate.*

## 5. Limitations
- **Texas is workers' compensation, not health insurance.** The guidelines differ (ODG/ACOEM rather than plan medical policy), the payer is a WC carrier, and the disputes are dominated by therapy visits, injections, imaging and behavioral programs. Texas therefore tests transfer across *program and state* together; the two effects cannot be separated. Commercial health-plan IRO decisions in Texas are not published.
- **Heavy redaction.** 61% of Texas case files have the requested service redacted. Some of the drop from 0.90 to 0.56 is information loss, not domain shift. The in-domain probe (0.64) bounds what these files can support.
- **New York is structured-only.** It tests whether the stack can reason from categories; the deployed product reads letters. A text test in New York would need the withdrawn summaries, which we deliberately did not use (§1).
- **The reviewer writes the Texas history.** Like California's Findings, the Texas histories are written by the IRO reviewer, so fact selection could still carry the outcome. The audit (§3) found no such advantage, but it cannot rule out subtle selection.
- **Labels.** 35% of Texas labels come from an LLM reading the analysis section. They agreed with the checkbox on 80/80 checks; the error rate is probably low but not zero.
- **Unchanged parts.** The system prompt still names California IMR, by design: this is a zero-shot test of the deployed stack. A state-aware prompt was not tried.
- **Sample sizes.** Texas has 561 cases, so CIs are about ±0.05 AUC. That is enough to rule out California-level performance (upper bound 0.61 vs 0.83+), not to rank the arms against each other.
- **Washington** might offer health-insurance IRO text. It needs a browser-driven retrieval and a check of its non-commercial terms; this is the most promising next step.

## 6. Reproduce
```bash
P=".venv/bin/python -I scripts/external_eval.py"
$P fetch-tx --years 2024 2025 && $P parse-tx && $P neutralize-tx    # Texas text test set
$P prep-ny                                                          # place the DFS Excel export in data/external/ny/raw/ first
$P eval-tx && $P audit-tx && $P eval-ny --n 1000 && $P report
```
Predictions are cached per case (`data/external/*/preds.jsonl`, `criteria.jsonl`, `strict.jsonl`), so re-runs are free.
