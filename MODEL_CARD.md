# Model Card: Appealio

Format follows Mitchell et al., *Model Cards for Model Reporting* (2019).

## System details
- **What it is:** a LangGraph agent that drafts appeal letters for health-insurance denials and estimates the chance that California Independent Medical Review (IMR) overturns the denial.
- **Models (all via the OpenAI API):**

  | Role | Model |
  |---|---|
  | Decision model (triage) | gpt-4.1-mini (log-probabilities), Platt-calibrated |
  | Intake and research agent | gpt-5-mini |
  | Drafting | gpt-5-mini, or gpt-5 for hard cases |
  | Critic (meta-agent) | gpt-5 |
  | Retrieval | text-embedding-3-small |
  | Optional local privacy check | SemIf (Qwen3.5-4B, on-device) |

- **Version:** v2 (Nov 2026). v1 is retained for the ablation in REPORT.md.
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
  - AUC with 95% bootstrap confidence intervals;
  - accuracy at 0.5;
  - Brier score;
  - expected calibration error (ECE);
  - cost per 1,000 cases.
- **Letters, judged against the actual IMR reviewer's reasons:**
  - coverage of the reviewer's decisive reasons;
  - patient facts the letter made up;
  - PubMed-verified citations;
  - blind pairwise preference, with two judges.
- **Fairness:** subgroup AUC and false-negative rate, plus counterfactual shifts when only sex or age is swapped.
- **Robustness:** compliance with prompt injection, citation of a fabricated study, and probability shift under paraphrase or distractors.
- **Privacy:** recall of planted identifiers removed before any API call.

## Training and evaluation data
- **Source:** California Department of Managed Health Care, *IMR Determinations, Trend* (CHHS Open Data). 42,749 decisions from 2001 to 2026.
- **Temporal split:**
  - 2001–2023 (36,758 decisions) form the retrieval memory;
  - 800 cases from 2022–2023 are used to fine-tune and calibrate;
  - 400 cases from 2024–2025 are the held-out test set, never indexed (388 after the leak filter).
- **Test inputs:** the reviewer's findings are rewritten by an LLM into outcome-blind case files, then a second LLM checks for leakage. See *Caveats*: the rewriting is imperfect.

## Quantitative analyses
See REPORT.md §5–7 and `results/`. Headline results are summarized in REPORT.md §1.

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
- **Privacy:** identifiers are scrubbed on the device before any API call. Photos cannot be scrubbed locally, so the app asks for explicit consent first.
- **Historical bias:** past IMR outcomes differ by age, from 59% overturned for ages 0–20 to 44% for 65+. A model that learns from outcomes inherits these gaps. Counterfactual tests check that the model does not *treat* identical cases differently.

## Caveats and recommendations
- **Test inputs are not real appeal files.** Reviewer findings select and phrase facts knowing the outcome. A word-count probe reaches AUC 0.87 on the case files, and strict re-extraction lowers LLM AUC to about 0.85. Treat the triage AUC as an upper bound.
- **Letter quality is judged by an LLM,** which may favor long, confident text; two judge prompts are reported. No letters were submitted to real IMR.
- **The decision model's raw probabilities are over-confident,** so use the calibrated output.
- **Recommendations:**
  - always have a clinician review the letter;
  - add the treating doctor's letter of medical necessity;
  - re-validate before use outside California.
