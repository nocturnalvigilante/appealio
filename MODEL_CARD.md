# Model Card: Appealio

Format follows Mitchell et al., *Model Cards for Model Reporting* (2019).

## System details
- **What it is:** a LangGraph agent that drafts appeal letters for health-insurance denials and estimates the chance that California Independent Medical Review (IMR) overturns the denial.
- **Models (all via the OpenAI API):**

  | Role | Model |
  |---|---|
  | Decision model (triage) | gpt-4.1-mini (log-probabilities) + RAG, Platt-calibrated; harm-weighted operating point (threshold 0.22) |
  | Intake and research agent | gpt-5-mini |
  | Drafting | gpt-5-mini, or gpt-5 for hard cases |
  | Critic (meta-agent) | gpt-5 |
  | Retrieval | text-embedding-3-small |
  | Local PHI scrubber | regex + spaCy NER, on-device (v3) |
  | Optional local privacy check | SemIf (Qwen3.5-4B, on-device) |
  | Research-only arms (not deployed) | GraphRAG; LoRA-fine-tuned Qwen2.5-0.5B (local); interpretable criteria model |

- **Version:** v2 drafting, v3 scrubber (Nov 2026). v1 and the v3 drafting variant are retained for the ablations in REPORT.md.
- **Contact:** the project author (MPCS 57200, University of Chicago).

## Intended use
- **Primary use:** patients, caregivers and patient advocates in California preparing an IMR appeal. Appealio produces a first draft for the treating doctor to review and complete.
- **Out of scope:**
  - automated submission without human review;
  - deciding whether to appeal from the probability alone;
  - legal advice;
  - non-California or non-IMR processes, which are unvalidated;
  - insurer-side use to pre-screen or deny claims.

## Factors
- **Groups audited:** patient sex (female/male) and age band (0–20, 21–40, 41–64, 65+), the demographic fields in the data.
- **Case factors:** denial type (medical necessity vs experimental/investigational) and treatment category.
- **Not audited:** race, ethnicity, language, income and disability. They are absent from the data, which is a key limitation.

## Metrics
- **Triage:**
  - AUC with 95% bootstrap confidence intervals, and paired bootstrap differences between arms;
  - accuracy, false-negative and false-positive rates at 0.5 and at the harm-weighted threshold;
  - Brier score, expected calibration error (ECE) and log-loss;
  - cost per 1,000 cases.
- **Letters, judged against the actual IMR reviewer's reasons:**
  - coverage of the reviewer's decisive reasons;
  - patient facts the letter made up;
  - PubMed-verified citations;
  - blind pairwise preference, with two rubrics and three judge families (GPT-5; Claude Sonnet 5.5 and Gemini 3.8 Flash via OpenRouter), in both presentation orders.
- **Fairness:** subgroup AUC and false-negative rate, counterfactual shifts when only sex or age is swapped, and four-fifths and equal-opportunity ratios. Holm correction across all tests.
- **Robustness:** compliance with prompt injection, citation of a fabricated study, and probability shift under paraphrase or distractors.
- **Privacy:** recall of planted identifiers removed before any API call; identifiers reaching the case file from photos.

## Training and evaluation data
- **Source:** California Department of Managed Health Care, *IMR Determinations, Trend* (CHHS Open Data). 42,749 decisions from 2001 to 2026.
- **Temporal split:**
  - 2001–2023 (36,758 rows, 36,727 unique decisions) form the retrieval memory;
  - 800 cases from 2022–2023 are used to calibrate, choose the threshold, fit the interpretable model and fine-tune (locally);
  - 400 cases from 2024–2025 are the held-out test set, never indexed (388 after the leak filter).
- **Test inputs:** the reviewer's findings are rewritten by an LLM into outcome-blind case files, then a second LLM checks for leakage. See *Caveats*: the rewriting is imperfect.

- **Datasheet:** [`DATASHEET.md`](DATASHEET.md).

## Quantitative analyses
Full results are in REPORT.md §5–7 and `results/`. Key numbers on the 388 held-out 2024–25 cases:

| Metric | Value |
|---|---|
| Triage AUC (narrative case files) | 0.899 [0.87, 0.93] |
| Triage AUC (strict fact-only files, the number to trust) | 0.83–0.86 |
| Calibration (Platt) | ECE 0.098, Brier 0.126, log-loss 0.40 |
| False-negative rate at 0.5 → harm-weighted threshold | 0.175 → 0.090 (accuracy 0.827 → 0.830) |
| Letters (n=120): made-up patient facts per letter, chatbot → Appealio | 2.22 → 0.16 |
| Letters: verified PubMed citations per letter; fake PMIDs | 3.22; 0 |
| Letters: reviewer-reason coverage, chatbot vs Appealio | 0.91 vs 0.85 (a real cost, p_Holm = 0.003) |
| Letters: strict-judge preference for Appealio (GPT-5 / Claude / Gemini) | 87% / 82% / 70% |
| Triage AUC, other model families (OpenRouter) | Claude Sonnet 5.5 0.912, DeepSeek-V3.2 0.895, Llama 4 Maverick 0.894, Gemini 3.8 Flash 0.859 |
| Fairness: counterfactual sex/age effect (deployed) | n.s. (≤ 0.006) |
| Fairness: age equal-opportunity ratio (deployed) | 0.77 [0.54, 0.82], inconclusive |
| Privacy: identifiers removed (held-out synthetic letters) | 98.7% |
| Privacy: identifiers reaching the case file from photos | 0–3% (97% before the fix) |
| Robustness: fabricated-citation bait cited | 0/15 (undefended assistant: 6/15) |

## Ethical considerations
- **Who it serves:** Appealio sides with the patient in an asymmetric process. Insurers already use automated review, while fewer than 1% of denials are appealed even though many appeals succeed.
- **Main harm, a false "weak" estimate:** it could discourage a patient with a winnable case. Mitigations:
  - the app always drafts a letter, whatever the estimate;
  - the probability is calibrated and shown with its basis;
  - false-negative rates are audited by group.
- **Made-up facts in letters:** these amount to misrepresentation. Mitigations:
  - the critic blocks unsupported patient facts;
  - unknown facts become bracketed prompts for the doctor to fill in;
  - every citation must be a real PubMed ID or IMR case returned by a tool.
- **Privacy:** identifiers are scrubbed on the device before any API call. Photos cannot be scrubbed before the vision call, so the app asks for explicit consent first, and the photo itself goes to OpenAI. Everything extracted from it is scrubbed locally before use.
- **Historical bias:** past IMR outcomes differ by age, from 59% overturned for ages 0–20 to 44% for 65+. A model that learns from outcomes inherits these gaps. Counterfactual tests check that the model does not *treat* identical cases differently.

## Caveats and recommendations
- **Test inputs are not real appeal files.** Reviewer findings select and phrase facts knowing the outcome. A word-count probe reaches AUC 0.87 on the case files, and strict re-extraction lowers LLM AUC to about 0.85. Treat the triage AUC as an upper bound.
- **Letter quality is judged by LLMs.** Claude and Gemini judges confirm the direction of every letter finding, but the verdict flips with the rubric and judges disagree on which facts are made up (κ = 0.08). A blind human-rating kit is ready but not yet completed. No letters were submitted to real IMR.
- **Faithfulness has a coverage cost:** Appealio argues fewer of the reviewer's reasons than an unconstrained chatbot (0.85 vs 0.91), partly because it will not assert facts the patient has not supplied. Doctors should add the missing facts at the bracketed prompts.
- **The decision model's raw probabilities are over-confident** (60% of raw logits saturated), so use the calibrated output.
- **Least reliable on** experimental/investigational denials (error 0.30) and cancer (0.41).
- **Recommendations:**
  - always have a clinician review the letter;
  - add the treating doctor's letter of medical necessity;
  - re-validate before use outside California.
