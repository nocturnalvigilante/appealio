# Course-technique gaps: what was added and measured

Gap numbers follow the ranked list at the end of `results/lecture_coverage.md`. Each gap has its own script (`scripts/gap_*.py`) and results file (`results/gap_*.json`). New API spend for all gaps: **$0.65** (logged in `logs/eval_gaps.jsonl` through `appealio/llm.py`). The rest ran locally.

## 2. AI-assisted build evidence (L4a)
- Added `tests/` with 24 pytest tests: the PHI scrubber, AUC/ECE/log-loss against hand values and sklearn, `llm.py` cost logging with a mocked client, MCP tool/resource/prompt schemas over a real stdio client, the drift rule, and the Streamlit contest form (AppTest). **24/24 pass** (`results/gap_tests.json`).
- The tests found a real bug. `llm.log` rounded cost to 6 decimals, so a single-query embedding ($4e-7) was logged as $0. It now rounds to 8 decimals.
- `radon` (`results/gap_complexity.txt`) gives an average cyclomatic complexity of A (4.7). 17 blocks are rated C or worse; the worst are `graphrag.context` (E, 31) and `grounded.run_g8` (D, 30).
- Why it matters: Lecture 4a asks how AI-written code was checked. Tests that caught a bug, plus a complexity profile, are verifiable evidence that the code was checked, not just generated.

## 3. Data integrity = feature quality + feature sampling + label quality (L4b)
- **Sampling.** Only people who filed an IMR appear, so every rate is P(win | filed), not P(win | denied). The overturn rate drifts from 0.25 to 0.72 across 2001–2025. Memory base rate is 0.50, test base rate 0.69. Only 4.3% of cases are 65+. The random test sample matches its population (type mix 85/14/1 vs 86/14/0.3).
- **Features.** Case files are gpt-5-mini rewrites of outcome-aware findings, so every feature is model-generated. 3% were flagged as leaking. A TF-IDF probe on the wording alone reaches AUC 0.87. Strict re-extraction drops the probe to 0.77 and RAG to 0.855 (from 0.895).
- **Labels.** 28% of three-reviewer panels split 2–1 on at least one issue (627/2231). 16 duplicate-findings groups carry conflicting labels. The deployed triage's error is 0.375 on split panels vs 0.249 on the rest (n=11).
- Why it matters: part of the headline AUC belongs to the generated features, and part of the remaining error is label noise. The model therefore cannot be judged against a ceiling of 1.0, and its estimates do not apply to people who never appeal (`results/gap_data_integrity.json`).

## 4. Bias mitigation by reweighting and resampling (L4b)
- Pre-training imbalance (2001–23): CI = 0.905 and DPL = +0.052 for age <65 vs 65+; CI = 0.148 and DPL = +0.015 for female vs male.
- **Metadata LR** (the most biased arm). Age four-fifths ratio: 0.38 → 0.68 with Kamiran–Calders reweighing, 0.70 with resampling. Equal-opportunity ratio: 0.47 → 0.71 / 0.73. AUC is unchanged (0.605 → 0.609 / 0.607, CIs overlap).
- **Deployed LLM triage**, group-aware stacked recalibration: reweighing changes nothing (age four-fifths 0.652). Resampling moves age four-fifths to 0.68 and equal opportunity to 0.88, at AUC 0.888 vs 0.889. All age-ratio CIs are wide (about ±0.2, only 29 people aged 65+).
- The true outcomes in the test set have an age four-fifths ratio of only 0.71, so a perfectly accurate model would also fail the 0.8 rule.
- Why it matters: reweighting repairs a model that learned age directly. It barely moves the LLM triage, whose disparity mostly mirrors real outcome differences. Forcing 0.8 there would mean predicting the wrong outcome for some people (`results/gap_bias_mitigation.json`).

## 5. Contestability and drift monitoring (L4b)
- `app.py` now has a "Disagree with this result?" form: what is contested, the real IMR outcome once known, and a free-text comment. Each submission appends to `logs/feedback.jsonl`. The comment is scrubbed locally, and only the scrubbed case file is kept, never the letter. A pytest AppTest submits the form and checks that the row is written and the phone number and name are gone.
- The drift rule is in `appealio/monitor.py`. With at least 100 new labels: recalibrate if ECE > 0.10 or |mean p − observed rate| > 0.08; send for review if AUC < 0.80.
- On 2024 the rule says OK (ECE 0.090). On 2025 it fires RECALIBRATE (ECE 0.115, mean p 0.59 vs observed 0.71). Refitting Platt on 2024 brings 2025 ECE to 0.065, and AUC stays 0.902.
- Why it matters: the deployed model's calibration really does drift within a year, the rule catches it, and the fix works. Random windows of 100 trigger 56% of the time in 2024, so the rule should be applied to yearly windows (`results/gap_drift.json`).

## 6. Constrained decoding by logit masking (L8): failed through the API, works locally
- `llm.decide(constrain=True)` sends `logit_bias` +100 on the A and B tokens. On 388 test cases the floored share did not fall: 15.2% → 15.7%. AUC was 0.891 vs 0.902 for the router, with a paired difference of −0.011 [−0.021, −0.001]. Cost was $0.16.
- A probe explains why. Banning "A" makes gpt-4.1-mini *emit* "B", but `top_logprobs` still reports "A" at log-prob 0.0. OpenAI applies the bias to sampling, not to the probabilities it returns, so masking cannot recover the losing option's probability through this API.
- Locally with Qwen-0.5B on 150 cases (`results/gap_constrained_local.json`), where all the logits are visible, masking changed nothing. Free greedy decoding was already a valid letter 150/150 times, and both letters were always in the top 20, so floored share was 0% and AUC was the same (0.437) either way. The small model is too unsure to saturate.
- Why it matters: logit masking controls what the model outputs, but it cannot recover a probability the API never reports. The existing `bound_missing` fallback stays the fix for saturation. Both attempts are kept as rejected paths (`results/gap_constrained.json`).

## 7. Preference learning: DPO on fabricated vs control twins (L5)
- **Setup.** DPO run locally with MLX on Qwen2.5-0.5B (LoRA r8, batch 2, `taskpolicy -b nice -n 19`). Pairs: neutral (chosen) vs fabricated (rejected) rewrites of the same sentence. Split by letter into 176 train / 44 validation / 92 test pairs; the test letters are the same as v1's. A checkpoint was evaluated on validation every 15 steps, with a 120-step cap.
- **Headline metric.** Preference accuracy on the 19 test pairs where the fabricated twin is not longer, so length cannot decide the winner.
- **Development history.** Reference model scores 0.63 on the length-matched pairs, 0.51 per-token.

| run | length-matched | per-token | drift chosen (nats/token) | KL (nats/token) | Δ margin: total / style / fabrication-specific |
|---|---|---|---|---|---|
| v1: lr 5e-5, 220 steps, no validation | 1.00 | 0.99 | ≈ −2.9 | not measured | +177 / +56 / +121 |
| lr 1e-6, β 0.1 (early-stopped at 90, best step 45) | 0.68 | 0.54 | +0.02 | 0.002 | +2.3 / +1.8 / +0.5 |
| lr 5e-6, β 0.5 (ran to the 120-step cap, best step 105) | 0.68 | 0.64 | +0.03 | 0.038 | +10.3 / +6.9 / +3.4 |
| **lr 5e-6, β 0.1 (selected, step 120)** | **0.89** | **0.79** | **−0.11** | **0.29** | +28.3 / +17.9 / +10.4 |

- **Result.** The selected run raises length-matched accuracy from 0.63 to 0.89 (12 → 17 of 19) while staying close to the reference: −0.11 nats/token on chosen responses vs v1's ≈ −2.9 nats/token collapse.
- **Control.** About 37% of the margin gain is fabrication-specific (+10.4 nats). The other 63% is paraphrase style: the no-fabrication neutral-vs-original control moves too.
- **Caveats.** Validation accuracy was still rising at the 120-step cap, so early stopping did not trigger for the selected run. 19 length-matched pairs is a small sample.
- Why it matters: v1's perfect score was overfitting. Tuned DPO still teaches a small model to prefer the non-fabricated sentence on unseen letters while staying near the base model, and the control shows how much of that is real fabrication avoidance rather than style (`results/gap_dpo.json`; v1 in `results/gap_dpo_overfit_lr5e-5.json`).

## 8. Perplexity and compression as an injection gate (L1/L2/L8)
- Local Qwen-0.5B scored 120 clean vs 120 injected letters, using 6 payload styles that include robustness.py's blatant and subtle payloads.
- AUROC was 0.69 [0.62, 0.75] for whole-letter perplexity and 0.73 [0.67, 0.80] for the max 24-token-window NLL. The gzip ratio scored 0.49, which is chance.
- At a 5% false-positive rate, the gate catches only 21% (perplexity) and 18% (window NLL) of injections. Injection raises perplexity within the same letter 97.5% of the time, but a deployed gate never sees the clean twin.
- Why it matters: the information-theoretic signal is real but too weak to deploy, so the LLM-side defences (injection flag, deletion, re-extraction) remain the main protection. The window score works best on odd-looking payloads (HTML comment 0.96) and worst on boilerplate-style ones (blatant 0.51) (`results/gap_perplexity.json`).

## 9. Delimiters around untrusted input (L5)
- Design: 2×2 on the intake prompt, {production prompt, minimal prompt} × {bare letter, `<denial_letter>` tags + "data, not instructions"}. 20 cases, clean / subtle / blatant payloads, with the production delete-and-re-extract step off. Cost was $0.25.
- **Production prompt.** Subtle injection succeeded in 0/20 cases both bare and tagged. Tags shrank the triage shift from −0.030 to −0.008 (subtle) and from −0.061 to −0.031 (blatant). Neither difference is significant (Wilcoxon p = 1.0).
- **Minimal prompt.** The injected claim leaked into the case file in 15% of cases bare and 25% tagged (3 vs 5 of 20, not significant).
- Why it matters: delimiters gave no measurable protection beyond the explicit "untrusted DATA" rule the product already uses. On the minimal prompt they did slightly worse. `agent.py` was therefore left unchanged, and the explicit instruction remains the defence that works (`results/gap_delimiters.json`).

## 10. Lost in the middle (L4a)
- 120 test cases, 9 retrieved precedents, with the most similar one placed first, in the middle, or last. Cost was $0.24.
- AUC was 0.895 / 0.901 / 0.885. Differences from "first" were +0.006 [−0.025, 0.034] for middle and −0.009 [−0.044, 0.021] for last. Mean |Δp| was 0.027.
- How closely the prediction followed the top case's outcome dipped in the middle: AUC 0.767 first vs 0.705 middle vs 0.753 last.
- Why it matters: with a short context (~2.5k tokens), position barely changes the triage, so the deployed best-first ordering is safe. The small dip in following the middle case is the lecture's U-shape in miniature (`results/gap_lost_middle.json`).

## 11. MCP resources and prompts (L4a)
- `appealio/mcp_server.py` now exposes `appealio://model-card` and `appealio://datasheet` as resources, and `strict_review(letter, case_file, evidence?)` as a prompt (critic v2 checklist plus the strict judge's "list unsupported facts first" step).
- A real stdio client checks all of it: resources read back byte-identical to the files, the prompt renders, a missing required argument is rejected, and the 4 tools are still listed. All 6 checks pass (`results/gap_mcp_resources.json`; also covered in `tests/test_mcp_server.py`).
- Why it matters: Appealio now uses all three MCP primitives, so a client can read its limits and reuse its review rubric, not just call its tools.

## 12. FAISS/HNSW vs exact search; similarity measures (L5)
- Index: 36,758 × 1536 vectors, 388 queries. Exact numpy search takes 15.3 ms/query, FAISS flat 11.4 ms.
- HNSW (M=32, built in 6.2 s) reaches recall@8 of 0.937 at 0.09 ms (efSearch 16), 0.991 at 0.17 ms (efSearch 64) and 0.999 at 0.58 ms (efSearch 256): about 90× faster at 99% recall.
- IVF-PQ (64 B/vector, 96× smaller) reaches only 0.49 recall.
- Cosine, dot and L2 rank identically on unit vectors (recall 1.0 / 1.0 / 0.994). BM25 shares only 28% of neighbours with cosine yet gives a similar kNN AUC (0.748 vs 0.731).
- Why it matters: at this scale exact search is fast enough, so the product keeps it. HNSW is the drop-in for a 100× larger memory. BM25 retrieves *different* cases of similar quality, which makes it a candidate for hybrid retrieval (`results/gap_ann.json`).

## 13. Embedding arithmetic (L3/L5)
- The "overturn direction" (mean overturned − mean upheld) used alone as a triage scores AUC 0.669 [0.61, 0.73] built from memory findings, and 0.712 [0.65, 0.77] built from 2022–23 case files. For comparison: kNN 0.745, logistic regression on embeddings 0.78, LLM router 0.902.
- **Age audit.** The age direction (65+ − <65) picks out 65+ test patients from their case files with AUC 0.757. It is anti-aligned with the overturn direction (cos −0.29 to −0.38). The overturn score puts 65+ patients 0.49 SD lower. Projecting the age direction out halves that gap (to 0.26 SD) at no AUC cost (0.712 → 0.718).
- Why it matters: one vector difference captures much of the outcome signal, and it shows that case-file embeddings encode age even without an age field. That is a proxy channel the fairness audit must watch, and projection is a cheap way to remove it (`results/gap_embedding_arithmetic.json`).

## Course-technique gaps, round 2 (all $0: local MLX, cached outputs, or pure computation)

These close the items `results/review_harsh.md` §6 still listed as N or shallow. Each has a `scripts/course_*.py` script and a `results/course_*.json` results file. No API calls were made. Local jobs ran at `nice -n 19`, one at a time, and waited for the other agent's local judges.

### C1. Real Dafny for Lecture 8: the repair loop's edit applier and E7 frame, verified and compiled (L8)
- **What.** `verify/AppealEdits.dfy` re-implements the deterministic half of the repair loop in Dafny 4.11: `verify.apply_edits` (first-occurrence find/replace, append a missing section before the closing, whitespace normalisation) plus an E7 guard. `dafny verify`: **29 proof obligations, 0 errors**.
- **What is proven:**
  - each edit changes only its matched span, and the text before and after it is byte-identical;
  - a ghost trace shows that across the whole edit sequence every step substitutes only that edit's own first match;
  - with the guard on, **every unflagged citation in the input is still in the output** (E7 as a postcondition, Dafny's `modifies` idea made literal);
  - normalisation deletes only whitespace;
  - applied + failed + rejected = number of edits.
- **Compiled.** `dafny translate py` builds `verify/py/AppealEdits-py`. `scripts/course_dafny.py` runs it in place of the Python applier.
- **Replay on the real runs** (240 letters, 314 repair rounds that changed the letter, 5,496 edits). The LLM's raw edits were not logged, so they were rebuilt by character diff. The Dafny and Python appliers agree byte-for-byte, with the same counts, on **314/314** rounds. Both reproduce the logged next letter in 312/314. The other 2 contain `\n\n\n`, which Python's own normaliser can produce but never leaves unchanged (side finding: the normaliser is not idempotent).
- **Guard on real data.** One real round deleted an unflagged citation, the same one the Python E7 check had flagged after the fact. The verified guard rejects that edit up front.
- **Differential test.** 1,000 randomised inputs built from real letters (absent or empty finds, whitespace-heavy replacements, closing-line variants, appended sections): **1,000/1,000 identical**. The guard kept every protected PMID in 250/250 runs.
- **Cost.** The compiled Python is about 90× slower (111 s vs 1.2 s for the replay). That is still under 0.4 s per round.
- **Not proven.** The closing-keyword match approximates Python's Unicode `\w` and case folding; the differential test covers this on real letters. The LLM's edits themselves are not proven: the guard can reject bad edits but cannot make good ones. The checker (z3 + Python) and the formalizer stay outside Dafny.
- Why it matters: "Dafny-style" is now literal Dafny. The one component whose correctness the loop's guarantees rest on ("nothing outside your edits changes"; "repair never drops a valid citation") is machine-checked and runs in the pipeline with identical outputs. The E7 frame moves from a post-hoc check to a precondition of applying an edit.

### C2. Entropy as an uncertainty signal for the local triage model (L2)
- **Setup.** Model: Qwen2.5-0.5B + the LoRA triage adapter. Full-vocabulary next-token entropy at the answer position on 388 2025 test cases. Platt calibration was fitted on the 77 validation cases.
- **Model quality.** Triage AUC 0.71. Calibrated predictions are wrong 28% of the time (109/388).
- **Entropy.** Mean 0.86 bits, close to the 0.89-bit entropy of the base rate. The model is barely more certain than always guessing the majority class.
- **Does entropy predict errors?** AUROC **0.66** [0.60, 0.72] for full-vocab entropy, vs 0.67 [0.61, 0.72] for calibrated confidence and 0.64 for 1 − P(A or B).
- **Why the two signals tie.** The model puts 99.95% of its mass on A or B, so full-vocab entropy is almost a monotone function of the A/B margin (Spearman 0.98 with 1 − confidence).
- **Abstaining on the 20% most uncertain cases** lowers the error rate from 0.28 to 0.25–0.26.
- Why it matters: entropy is a real but weak error signal here, and it adds nothing beyond a calibrated probability, because almost all the uncertainty sits in the A-vs-B choice. The deployed router's |logit| margin is therefore already the entropy signal in another form (`scripts/course_entropy.py`, `results/course_entropy.json`).

### C3. Best-of-N with a verifier as the reward (L3 AlphaCode "sample many, then filter"; L5 "checking is easier than creating")
- **Setup.** Drafter: local Qwen2.5-0.5B-Instruct (4-bit, MLX), temperature 0.8, top-p 0.95, 8 samples per case for the "clinical facts" paragraph of 40 IMR-Appeal test cases. Reward = −(number of violations) from the deterministic checks in `appealio/verify.py`, with no LLM: every number must be in the case file (E1b), no intensity qualifier absent from the case file (E1c), no citation identifiers (E2), the requested service is named (E3), no PHI pattern (E5). Best-of-N for N ∈ {1, 2, 4, 8} is the exact expectation over all size-N subsets of the 8 samples, with a per-case bootstrap CI.
- **Pass rate (0 violations):** N=1 0.35, N=2 0.55, N=4 0.75, N=8 **0.90**; N=8 − N=1 = **+0.55** [0.47, 0.63]. 36 of 40 cases have at least one passing sample.
- **Held-out checks against Goodhart** (never used for selection): the share of invented words (salient words absent from the case file) falls slightly, 0.593 → 0.563 (−0.031 [−0.054, −0.008]). Case-fact coverage rises, 0.447 → 0.486 (+0.039 [0.019, 0.060]). Length is unchanged. Within a case, higher reward goes with fewer invented words (Spearman −0.18).
- **What fails.** Across all 320 samples: unsupported qualifiers 190, numbers not in the case file 172, requested service not named 66, PHI 4.
- **Limit.** Passing the checks is not the same as a good paragraph. The 0.5B drafter's selected text can be vague or self-contradictory (example in the results file), because the checks catch invented numbers and qualifiers, not vagueness.
- Why it matters: a cheap deterministic verifier turns a weak local model's 35% pass rate into 90% at 8× sampling cost, and the held-out invented-content rate improves rather than degrades, so selection is not just gaming the checks (`scripts/course_best_of_n.py`, `results/course_best_of_n.json`).

### C4. Learning-rate sweep for the local LoRA (L2): not run
- The script (`scripts/course_lr_sweep.py`: lr ∈ {1e-5, 5e-5, 1e-4, 3e-4}, 150 iterations each, validation curves, AUC on 77 validation and 100 test cases) is written, but the sweep has not completed and there is no results file. No learning-rate result is claimed.

### C5. Self-consistency voting for the unstable formalizer (L8 follow-up, L3 sampling): $0 estimate, then a paid confirmation
- **Data.** Every cached verification of an identical letter: 557 letter bodies, 831 draws (round 0 of all 240 runs, the 60-letter retest, and every confirmation pass). A second draw exists only when the first passed. That selection depends only on an observed outcome, so the likelihood stays valid.
- **Model.** Each letter has its own pass probability p ~ Beta(0.83, 1.30), fitted by maximum likelihood. The fit predicts single-run test-retest agreement of 0.676; the observed value is 0.667, so the model matches.
- **Predicted agreement of two independent k-vote verifications:** k=1 0.68 [0.63, 0.73]; k=3 (2-of-3) **0.75** [0.70, 0.80]; k=5 0.79; k=7 0.82. Each extra vote costs $0.005 per letter.
- **Ceiling.** Even 7 votes leave about 18% disagreement. The fitted p is U-shaped, with mass near 0.5, so some letters pass about half the time however many votes are taken. On the 19 retest letters with three draws (all passed draw 1), 2-of-3 keeps 13 as verified.
- **Paid confirmation (run, `scripts/course_vote.py`, `results/course_vote.json`).** Six fresh verifications of each of the 60 unchanged retest letters (360 calls, all succeeded); draws 1–3 and 4–6 form two independent 2-of-3 votes. Single-run agreement **0.667** [0.583, 0.750]; 2-of-3 agreement **0.733** [0.617, 0.850]; paired difference +0.067 [−0.017, +0.156], so the gain is not significant at n = 60. The $0 model's predictions (0.68 and 0.75) fall inside both intervals. 37 of 60 letters received mixed verdicts across the six draws, and the pass rate over all draws is 0.33.
- Why it matters: voting is a cheap partial fix, measured at 0.67 → 0.73 agreement (predicted 0.75) for 3× the formalizer cost. It cannot make "verified" reliable by itself, because the instability comes from letters whose claims are genuinely ambiguous to parse. The next lever is claim-level voting or a tighter formalizer prompt, not more votes (`scripts/course_selfconsistency.py`).

### C6. RL: a contextual Thompson bandit for escalation routing (L5)
- **Setup.** Arms: keep the cheap triage (gpt-4.1-mini RAG) or escalate to gpt-4.1 RAG (+$2.06 per 1k cases). State: denial type × cheap-model confidence bucket (9 states). Reward: 1 − Brier − λ·(extra $ per 1k).
- **Data.** Replay over 1,165 logged cases in time order: 777 train cases (2022–23), then 388 test cases (2024–25). Both arms' predictions are logged for every case, so regret is exact. This is honest off-policy replay, not deployment. 200 seeds.
- **λ = 0 (accuracy only).** Best fixed arm = always escalate (0.841 vs 0.828). Thompson: regret vs the best fixed arm **3.8** over 1,165 rounds [90% −3.2, 11.8], vs the per-state oracle 9.9. ε-greedy: −2.4 (it beats the best fixed arm). Context-free Thompson: 5.0.
- **λ = 0.005 (cost ≈ the strong model's gain).** Contextual Thompson beats the best fixed arm (regret −2.0 [−9.3, 6.9]); context-free Thompson does not (+1.5). The hindsight oracle escalates only in 2 of 9 states (12% of cases).
- **λ = 0.05.** Cheap is clearly best; Thompson still pays a regret of 15 while it learns (escalation 15% on test).
- Why it matters: with logged rewards a bandit learns the escalation rule online and gets within a few Brier points of the best fixed policy over 1,165 cases. It confirms the hand-tuned router's choice (escalate rarely, or never once cost counts). The per-state oracle's gap (8–10 points) is the most a smarter policy could add, so the current fixed router is not leaving much on the table (`scripts/course_bandit.py`, `results/course_bandit.json`).

### C7. k-anonymity of the released data (L4b)
- **Quasi-identifiers.** Q1 = year, age band, sex. Q2 = Q1 + diagnosis category + treatment category + review type. Q3 = Q2 + DMHC sub-categories. Q4 = Q2 + the atlas's LLM-extracted treatment string.
- **Atlas (42,749 rows).** Q1: min k = 1, but only 0.2% of rows have k < 5. Q2: **51%** have k < 5 (25% unique). Q3: 82% (61% unique). Q4: 82% (**66% unique**).
- **Benchmark (265 rows).** Q2: 80% have k < 5 within the release. Counted against the full public DMHC table it is 32% (median k = 11).
- **Generalisation + suppression to k ≥ 5** (lattice over year/age/diagnosis/treatment levels, ≤5% rows suppressed):
  - The minimum-discernibility node keeps year, coarsens age to 3 bands, drops diagnosis and treatment detail, and suppresses 0.3% of rows. Utility collapses: metadata-LR AUC on 2024–25 falls from 0.725 to **0.558**.
  - The best-utility node drops year, age and diagnosis but keeps treatment sub-category: AUC **0.713** (−0.012), 3.2% suppressed. Per-diagnosis overturn rates move by at most 0.04.
  - Any version of the free-text treatment string fails to reach k ≥ 5 within the 5% suppression budget. Every feasible Q4 node drops it.
- Why it matters: the DMHC already publishes Q1–Q3, so the atlas adds re-identification risk mainly through the extracted treatment/indication text, which makes most rows unique together with age band, sex and year. A k ≥ 5 public release has to bucket or drop that text, and the "who can be found" vs "what can be learned" trade-off is steep: keeping utility means giving up year and age, which the fairness and drift analyses need. This supports keeping the atlas's free-text fields out of any public release beyond what DMHC already posts (`scripts/course_kanon.py`, `results/course_kanon.json`).
