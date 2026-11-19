# Datasheet: California DMHC IMR Determinations, as used by Appealio

Format follows Gebru et al., *Datasheets for Datasets* (CACM 2021). It covers the raw source table (`data/raw/imr.csv`) and every derived file Appealio builds from it (`data/memory/`, `data/processed/`, `data/ft_local/`). All counts were computed with `.venv/bin/python` (pandas) on the local files on 2026-11-19. Appendix A lists the commands.

## 1. Motivation

| Question | Answer |
|---|---|
| Why was the source created? | California law requires the Department of Managed Health Care (DMHC) to publish Independent Medical Review (IMR) decisions. An IMR is an outside physician review of a denied, delayed or modified service that the plan judged not medically necessary, experimental/investigational, or non-urgent. If the enrollee wins, the plan must authorize the service (CHHS portal description). |
| Who created it? | DMHC, Help Center, Consumer Complaint Division. Published on the CalHHS Open Data Portal. |
| Funding | California state agency. No external grant. |
| Why does Appealio use it? | It is the only large public record of physician-reviewed insurance appeals that includes the reviewer's reasoning. That makes three things possible: (a) case memory for retrieval-augmented triage, (b) labels for outcome prediction, and (c) ground-truth reviewer reasons for scoring appeal letters. |
| Derived files | Created by the project author for MPCS 57200 (Autumn 2026). |

## 2. Composition

### 2.1 Instances

Each row is one IMR decision about one requested service for one enrollee. The file has 42,749 rows and 14 columns.

| Column | Content | Missing (empty) |
|---|---|---|
| ReferenceID | Case ID, `{MN,EI,UR}{yy}-{n}`. The prefix always matches `Type`, and `yy` always matches `ReportYear`. | 0 |
| ReportYear | 2001–2026 | 0 |
| DiagnosisCategory / SubCategory | 48 category labels / free list | 0 / 2 |
| TreatmentCategory / SubCategory | 58 category labels / free list | 0 / 1 |
| Determination | "Overturned Decision of Health Plan" (22,445) or "Upheld Decision of Health Plan" (20,304) | 0 |
| Type | Medical Necessity 31,504 (73.7%); Experimental/Investigational 10,476 (24.5%); Urgent Care 769 (1.8%) | 0 |
| AgeRange | 7 bands: 0–10 … 51–64, 65+ | 691 (1.62%) |
| PatientGender | Female / Male / Other | 691 (1.62%), the same rows as AgeRange |
| IMRType | Standard 30,208; Expedited 12,541 | 0 |
| DaysToReview | 0–133, median 18 | 691 (1.62%), different rows (2007–2021, 2024, 2026) |
| DaysToAdopt | 1–636, median 36 | 0 |
| Findings | The reviewer's free-text summary of the case, the reasoning and (in most years) the verdict | 0 empty; 4 under 200 chars |

**Label.** `overturned = Determination.startswith("Overturned")`. The overall overturn rate is **52.5%**.

**Findings length (characters).** Mean 1,812, SD 1,050. Percentiles: p5 518, p25 1,146, **median 1,654**, p75 2,187, p95 3,814, max 6,996. Memory embeddings use only the first 6,000 characters (`memory.doc_text`).

### 2.2 Coverage over time

| Years | Rows | Overturn rate | Role in Appealio |
|---|---|---|---|
| 2001–2023 | 36,758 | 49.8% | Retrieval memory (all rows; none have empty Findings) |
| ↳ 2022–2023 | 4,022 | — | Pool for the 800-case train/calibration sample |
| 2024–2025 | 5,445 | 68.9% | Pool for the 400-case test sample. Never indexed. |
| 2026 | 546 | 69.6% | **Not used anywhere.** A partial year (see 2.6). |

<details><summary>Rows and overturn rate per year</summary>

| Year | n | Overturn | Year | n | Overturn |
|---|---|---|---|---|---|
| 2001 | 28 | 0.250 | 2014 | 1,433 | 0.383 |
| 2002 | 695 | 0.350 | 2015 | 2,079 | 0.515 |
| 2003 | 738 | 0.379 | 2016 | 3,055 | 0.561 |
| 2004 | 788 | 0.387 | 2017 | 2,954 | 0.471 |
| 2005 | 959 | 0.326 | 2018 | 2,683 | 0.482 |
| 2006 | 1,080 | 0.409 | 2019 | 2,331 | 0.525 |
| 2007 | 1,342 | 0.425 | 2020 | 2,197 | 0.621 |
| 2008 | 1,521 | 0.446 | 2021 | 2,133 | 0.609 |
| 2009 | 1,432 | 0.448 | 2022 | 1,776 | 0.600 |
| 2010 | 1,453 | 0.455 | 2023 | 2,246 | 0.642 |
| 2011 | 1,435 | 0.477 | 2024 | 2,715 | 0.655 |
| 2012 | 1,203 | 0.490 | 2025 | 2,730 | 0.723 |
| 2013 | 1,197 | 0.407 | 2026 | 546 | 0.696 |
</details>

**Why it matters:** the overturn rate roughly doubled between 2002 and 2025. Memory (49.8%) and test (68.9%) have different base rates. Any score drawn from memory, such as kNN, is biased toward "upheld" on recent cases, so calibration must be fitted on recent years. That is why Appealio calibrates on 2022–23.

### 2.3 Subpopulations and sensitive attributes

| Group | n | Overturn rate |
|---|---|---|
| Type: Medical Necessity | 31,504 | 0.551 |
| Type: Experimental/Investigational | 10,476 | 0.453 |
| Type: Urgent Care | 769 | 0.423 |
| IMRType: Expedited / Standard | 12,541 / 30,208 | 0.556 / 0.512 |
| Age 0–20 (0–10 + 11–20) | 7,307 | 0.598 (0–10 alone: 0.657, n = 2,926) |
| Age 21–40 | 9,536 | 0.547 |
| Age 41–64 | 23,362 | 0.504 |
| Age 65+ | 1,853 | 0.460 |
| Age/sex missing (2001–2003 only) | 691 | 0.337 |
| Female | 24,100 | 0.534 |
| Male | 17,862 | 0.519 |
| Other | 96 | 0.667 (first appears in 2018) |

- **Sensitive attributes present:** age band, gender, and health condition (diagnosis and treatment, which reveal things like mental health, HIV, pregnancy and gender-affirming care).
- **Sensitive attributes absent:** race, ethnicity, language, income, disability, geography and health plan. These fairness axes cannot be audited with this data (REPORT §9.4).
- **Why it matters:** historical outcomes differ by age (0.598 vs 0.460). A model trained on outcomes can reproduce that gap, which is why REPORT §7.1 runs counterfactual sex and age swaps.
- **The 65+ group is small** (1,853 rows) because Medicare beneficiaries mostly go through a separate federal appeals process.
- **Missing demographics are confounded with year.** All 691 rows are from 2001–2003, so their low overturn rate (0.337) reflects the era, not the group.

### 2.4 De-identification by the source, and residual risk

- **What the source does.** No names, dates of birth, addresses, plan names, member IDs or provider-facility identifiers appear in the structured columns. Age is published as a band. The data dictionary (PDF, last modified 2020-05-06) still lists a numeric `PaientAge` [sic] field. The current file has `AgeRange`, plus `IMRType`, `DaysToReview` and `DaysToAdopt`, none of which the dictionary documents. The CKAN field `de_identification_method` is **empty**, so DMHC does not document how Findings text is redacted.
- **Residual risks in Findings (regex counts):**
  - **Exact ages** ("54-year-old") appear in 36.2% of rows. That is finer than the published band.
  - **Full calendar dates** of services (e.g. "09/05/25") appear in 826 rows, concentrated in 2004–05 and 2016–23.
  - **Physician names** appear in at least 17 rows ("Dr. Lisa Cassileth on 11/02/…", "Dr. Douglas DeSalvo on 9/21/20"). Some are treating providers; others are historical (e.g., "Dr. Charles Neer").
  - **No emails, phone numbers or SSN patterns** were found.
  - One row's Findings is literally "Confidential Confidential", which suggests manual redaction.
- **Mosaic risk.** Exact age + sex + rare diagnosis + treatment + service date + named provider could re-identify an enrollee when linked with other data. CalHHS's own de-identification guidance warns about rare events and the mosaic effect.
- **What Appealio adds.** It republishes nothing. Memory stores the Findings verbatim (`data/memory/meta.jsonl`, 72.6 MB) for local retrieval, and `test.jsonl`/`train.jsonl` keep Findings for the letter judge. These files are git-ignored derivatives and should not be redistributed. User-supplied denial letters, a separate input, are scrubbed on the device before any API call (REPORT §7.2). That scrubbing does not apply to the public IMR text, which is sent to OpenAI for embedding and neutralization.

### 2.5 Outcome leakage in Findings

Findings are written *after* the decision, by the reviewer:
- **64.8%** contain an explicit verdict sentence ("should be upheld/overturned/reversed").
- **61.4%** contain a "Final Result:" block. The rate is 0% before 2015, 92.3% in 2015–19, 98.4% in 2020–23 and 99.1% in 2024–26.
- Most narratives begin with "Nature of" (19,446) or "Findings:" (5,629) and use "The physician reviewer found…" framing.
- **The subtler leak** is the choice and phrasing of facts ("the record does not show an acute change…").

**How the project handles it:**
1. **Outcome-blind case files** (`scripts/neutralize.py`): an LLM keeps only facts a patient would know and drops the verdict, reviewer language and justifying citations. A second LLM call flags judgment language, and flagged files are excluded.
2. **Strict re-extraction** (`scripts/leakage_audit.py`): each clean test case file is re-extracted into atomic fields (age/sex, diagnosis, service, prior treatments, objective findings, denial category). Statements about documentation or criteria are forbidden. Note that it reads the *case file*, not the raw Findings. Strict texts have a median of 375 characters, versus 586 for test case files.
3. **Audit result** (REPORT §5.2): a TF-IDF probe reaches AUC 0.866 on case files and 0.772 on strict files. Leakage is reduced, not eliminated, so triage AUC is an upper bound.
4. **Self-retrieval:** the 2022–23 training cases are also in memory, so retrieval must exclude each case's own record.

### 2.6 Known errors, noise and anomalies

| Issue | Evidence | Effect on Appealio |
|---|---|---|
| Exact duplicate rows | 39 duplicated rows; 42,710 unique IDs. No conflicting duplicates. By year: 2026 = 16 rows, 2003 = 14, 2002 = 12, others ≤ 6. | 31 duplicates are inside memory (36,758 rows, 36,727 unique IDs). They slightly double-weight a few cases in kNN. The 2024–25 pool has none. |
| Partial year 2026 | 546 rows, about 20% of a full year. The local file's MD5 `19027bab…` equals the portal's published hash for the CSV last modified 2026-06-01. | The file covers 2026 only through roughly May. Unused. |
| Taxonomy change in 2026 | 19 diagnosis labels (521 of 546 rows) and 24 treatment labels (277 rows) appear only in 2026, e.g. "Musculoskeletal" replacing "Orth/Musculoskeletal" and "Neoplasms (Tumor)" replacing "Cancer". | Category features don't carry over to 2026. Re-map labels before any future use. |
| Taxonomy drift overall | Only 23 diagnosis and 27 treatment labels are shared between ≤2014 and ≥2024. There are near-synonyms ("Gen Surg Proc" / "Gen Surg proc", "DME" / "Durable Med Equip"). | The structured-feature baselines are noisier. |
| Degenerate Findings | Four rows under 200 characters: ".", "Confidential Confidential", and two truncated sentences. | Negligible. |
| Format change over time | Before 2015: no "Final Result" block. Median length: 1,607 (≤2023) vs 1,952 (2024–25). | Memory documents are stylistically unlike test documents. |
| Outdated data dictionary | It lists `PaientAge` (numeric). The file has `AgeRange`, and four columns are undocumented. It calls ReferenceID unique, which is false. | The meaning of `DaysToAdopt` (max 636) and `DaysToReview` is undocumented. Appealio does not use them. |
| Conflicting licence metadata | See §6. | Cite the source and don't claim an open licence. |

### 2.7 Is it a sample?

The source claims to contain *all* DMHC-administered IMRs since 2001-01-01. It does not cover: IMRs for plans regulated by the California Department of Insurance, ERISA self-funded plans, Medicare, Medi-Cal fee-for-service, workers' compensation IMR (a different program run by DIR), or denials that were never appealed. The datastore API reports 42,749 records, which matches the local file.

## 3. Collection process

- **Source pipeline.** DMHC collects IMR applications from enrollees (via the DMHC Help Center; the CKAN `data_collection_tool` field is `http://wpso.dmhc.ca.gov/imr/`). Independent physician reviewers at a contracted review organization write the findings. DMHC codes the categories and publishes the table. The portal does not document how categories are assigned or how findings are summarized.
- **Consent.** Enrollees file IMRs voluntarily. There is no record of consent to publication beyond the statutory requirement.
- **Appealio's acquisition.** The single CSV resource was downloaded from data.chhs.ca.gov to `data/raw/imr.csv` (85,409,358 bytes, 2026-11-16). Its MD5 matches the portal hash for the version last modified 2026-06-01.
- **Timeframe.** Decisions from 2001 to roughly May 2026. ReportYear is the year the case was reported, not the year of the denial.

## 4. Preprocessing, cleaning and labeling

No rows are dropped or deduplicated in the raw file. Every derived step is shown below. All LLM calls go through `appealio/llm.py` and are logged to `logs/`.

| Derived file | Built by | Selection | n | Contents |
|---|---|---|---|---|
| `data/memory/meta.jsonl`, `emb.npy` | `appealio/memory.py:build()` | ReportYear ≤ 2023 and Findings not blank | **36,758** (2001–2023, overturn 49.8%) | Metadata, label, verbatim Findings; `text-embedding-3-small` embeddings of type, categories and Findings[:6000] (float16, L2-normalized) |
| `data/processed/train.jsonl` | `scripts/neutralize.py` (seed 0, shuffle, first n) | 2022–23 | **800** (353 from 2022, 447 from 2023); 23 leak-flagged → **777 clean** | Outcome-blind case file, leak flag and evidence, label, demographics, Findings |
| `data/processed/test.jsonl` | `scripts/neutralize.py` | 2024–25 | **400** (202 / 198); 12 leak-flagged → **388 clean** | Same fields |
| `data/processed/test_strict.jsonl` | `scripts/leakage_audit.py` | Clean test cases | **388** (IDs = clean test IDs) | Strict atomic-field text |
| `data/processed/ft_train.jsonl` / `ft_val.jsonl` | `scripts/finetune.py` (seed 0, shuffle; val = max(40, n/10)) | 777 clean train cases | **700 / 77** | Chat messages in the decision-model prompt format. Target "A" (overturned) / "B". Train 439 A / 261 B; val 50 A / 27 B. |
| `data/ft_local/train.jsonl`, `valid.jsonl`, `test_msgs.jsonl` | `scripts/finetune_local.py` | Same splits | 700 / 77 / 388 | MLX LoRA format |
| `ft_probe.jsonl`, `ft_dummy.jsonl` | Diagnostics for the blocked OpenAI job | — | 50 / 10 | A 50-example subset (37 A / 13 B); a 10-line non-medical colour quiz |
| `test_cases.jsonl` | Early prototype run | 2024–25 | 6 (1 leak) | Unused in reported results |

**Split integrity (verified):**
- 0 test IDs in memory;
- 0 overlap between train and test;
- all 800 train IDs *are* in memory, which is why self-retrieval is excluded;
- 2026 is unused.

**Sample composition:**

| | Train (800) | Test (400) |
|---|---|---|
| Overturn, all / clean | 0.614 / 0.629 | 0.678 / 0.691 |
| Overturn among leak-flagged | 0.087 (2 of 23) | 0.250 (3 of 12) |
| Type MN / EI / UR | 613 / 182 / 5 | 341 / 55 / 4 |
| Female / Male / Other | 457 / 337 / 6 | 248 / 150 / 2 |
| Median case-file length | 701 chars | 586 chars |
| Clean test age bands | — | 0–20: 31; 21–40: 106; 41–64: 222; 65+: 29 |

**Why it matters:** the leak checker mostly flags *upheld* cases, because "records do not document…" is upheld-side language. Excluding them raises the base rate slightly and removes some of the hardest upheld cases.

**LLM neutralization (`scripts/neutralize.py`).**
- **Rewrite:** model `gpt-5-mini` (reasoning effort "low"), structured output `CaseFile{requested_service, patient_facts, plan_denial_reason}`. The input is `Type` + Findings.
- **Leak check:** a second `gpt-5-mini` call returns `LeakCheck{leaks_outcome, evidence}`. Denial type is explicitly not counted as leakage.
- **Failures:** failed calls are skipped (`safe()`). Both runs wrote the full n (`logs/neut_test.log`: 400; `logs/neut_train.log`: 800).
- **Example evidence:**
  - flagged: "Submitted records did not document mechanical symptoms…";
  - flagged: "…described as clinically appropriate in type, frequency, extent, site, and duration."

**Strict re-extraction** uses `gpt-5-mini` with schema `Strict` (logged as step `strict_extract`).

**Letter ground truth.** For overturned test cases, a `gpt-5` judge extracts the reviewer's 2–5 decisive reasons from the hidden Findings (REPORT §3).

**Labels** come from the source `Determination` field. They are not re-labeled.

**Raw data retained:** yes, `data/raw/imr.csv` is unmodified, and the MD5 matches the portal.

## 5. Uses

**Intended (this project):**
- retrieval memory of precedent for appeal drafting and triage;
- held-out evaluation of IMR outcome prediction under a temporal split;
- reference reasons for scoring appeal letters;
- aggregate fairness description by age band and sex.

**Other suitable uses:**
- aggregate research on IMR trends by treatment, type and year;
- consumer guidance on which kinds of denials are often overturned.

**Uses to avoid:**
- **Insurer-side use to pre-screen, deny or "appeal-proof" denials.** For example, tuning denial language so it survives IMR, or targeting denials at services or groups with low overturn rates. This turns a patient-protection record against patients.
- **Individual clinical decisions.** Findings are summaries written for a coverage decision, not clinical guidance. Overturn rates are not evidence of efficacy.
- **Deciding whether to appeal from a predicted probability alone.** Base rates drift (49.8% → 68.9%), and triage AUC is an upper bound (§2.5).
- **Re-identification or linkage** of Findings with other data (§2.4). This includes publishing excerpts that contain exact ages, dates and provider names.
- **Training a classifier on raw Findings** as if they were pre-decision inputs. The text contains the verdict.
- **Generalizing beyond DMHC-regulated California plans** (§2.7), or to the 2026 category taxonomy without re-mapping.
- **Claiming fairness by race, ethnicity, language or income.** These fields are absent.

## 6. Distribution

- **Source:** "Independent Medical Review (IMR) Determinations, Trend", CalHHS Open Data Portal.
  - Landing page: https://data.chhs.ca.gov/dataset/independent-medical-review-imr-determinations-trend (dataset id `b79b3447-4c10-4ae6-84e2-1076f83bb24e`).
  - CSV: https://data.chhs.ca.gov/dataset/b79b3447-4c10-4ae6-84e2-1076f83bb24e/resource/3340c5d7-4054-4d03-90e0-5f44290ed095/download/independent-medical-review-imr-determinations-trends.csv
  - Also mirrored on catalog.data.gov.
  - Suggested citation (portal field): "DMHC IMR Data, 2001 - Current". Contact: OpenData@dmhc.ca.gov.
- **Licence / terms (verified 2026-11-19 via the portal's CKAN API, `package_show`):**
  - The portal's own metadata has `data_license: "Terms of Use"`, `license_id: null` and `isopen: false`. It points to the portal Terms of Use (https://data.chhs.ca.gov/pages/terms), which returned HTTP 403 to automated fetches, so its exact wording was **not** verified.
  - The data.gov harvest record of the same dataset lists `license: http://www.opendefinition.org/licenses/cc-by` and `accessLevel: public`.
  - **Treat it as:** public, freely downloadable state data, used under the CalHHS portal Terms of Use, with attribution to DMHC. Do not claim a specific open licence.
- **Appealio's derivatives** are not redistributed. `data/` holds verbatim Findings, embeddings and LLM rewrites. Rebuild them from the public CSV with the scripts listed in `README.md`.
- **Third-party processing:** Findings text was sent to OpenAI for embedding and rewriting, under OpenAI API terms.

## 7. Maintenance

- **Source:**
  - **Updates:** maintained by DMHC and updated irregularly (`accrual_periodicity: "other"`). CSV last modified 2026-06-01; metadata created 2017-06-16.
  - **Old versions:** not archived on the portal. Pin by MD5 (`19027bab4f9bcd9ff2224e8de67953c9`).
  - **Errata:** no channel other than the contact email.
- **Derivatives:**
  - Maintained by the project author for the course only, with no planned updates.
  - Re-running `memory.build()` on a newer CSV changes memory only through `LAST_MEMORY_YEAR = 2023`, but re-running `neutralize.py` re-samples cases.
- **Before any refresh:**
  1. dedupe on ReferenceID;
  2. map the 2026 category taxonomy to the old labels;
  3. refit calibration on the most recent years (base-rate drift);
  4. re-run the leak check and leakage audit.

## Appendix A. Commands behind every number

All commands run from `~/appealio` with `.venv/bin/python`. They load the raw file with `df = pd.read_csv("data/raw/imr.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)`, then set `df["yr"] = df.ReportYear.astype(int)` and `df["ov"] = df.Determination.str.startswith("Overturned")`.

| Statistic | Expression |
|---|---|
| Rows, overturn rate | `len(df)`, `df.ov.mean()` |
| By year / range / group | `df.groupby(<col>).ov.agg(["size","mean"])` |
| Missingness | `(df[c].str.strip()=="").sum()` for each column |
| Findings length | `df.Findings.str.len().describe(percentiles=[.05,.25,.5,.75,.95])` |
| Duplicates | `df.duplicated().sum()`, `df.ReferenceID.nunique()` |
| ID/Type/Year consistency | `df.ReferenceID.str.extract(r"^([A-Z]+)(\d{2})-")`, crossed with Type and ReportYear |
| Verdict text | `df.Findings.str.contains(r"should be (upheld\|overturned\|reversed)", case=False)`, `str.contains("Final Result")` |
| Residual identifiers | `str.contains(r"\d+[- ]year[- ]old")`, `r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"`, `r"\b(?:Mr\|Mrs\|Ms\|Dr)\.? [A-Z][a-z]+"`, plus email/phone/SSN patterns |
| 2026-only labels | labels in `df[df.yr==2026][c]` that are not in `set(df[df.yr<2026][c])` |
| Memory | `wc -l data/memory/meta.jsonl`; `pd.read_json(..., lines=True)`: year range, `overturned.mean()`, `id.nunique()` |
| Splits | `pd.read_json("data/processed/{train,test}.jsonl", lines=True)`: `year`, `leak`, `overturned`, `type`, `gender`, `age` counts; ID overlap with memory and with each other |
| FT targets | `Counter(r["messages"][-1]["content"] for r in ft_*.jsonl)` |
| Models used | `logs/calls.jsonl` and `logs/eval_leakage.jsonl`: `step` ∈ {neutralize, leak_check, strict_extract} → `model` |
| Source hash / count | `md5 -q data/raw/imr.csv`; CKAN `package_show` and `datastore_search?limit=0` (`total` = 42,749) |
