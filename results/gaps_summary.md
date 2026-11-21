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
