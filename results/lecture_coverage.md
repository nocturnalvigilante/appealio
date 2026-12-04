# Lecture coverage audit (harsh-grader view)

Every distinct technique or concept in Lectures 1–8, checked against the code and result files, not against REPORT claims. Slide numbers are PDF page numbers. Lecture 8's formal-methods half is taken from `~/Downloads/lecture-code/` (the slides in `Lecture-8.pdf` are only the title page, p9). Its Dafny repair loop was built separately; see 8.7 in the update table at the end.

Legend: **Y** = used, with evidence · **P** = partial · **N** = not used · **N/A** = not applicable, with a reason a grader should accept.

## Lecture 1: overview, history, agents

| # | Slide | Technique / concept | Used | Evidence (verified) | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 1.1 | p22–25 | Statistical learning: regression, hypothesis tests | Y | Metadata logistic regression (REPORT.md:132); Wilcoxon, binomial and Holm tests in `scripts/stats_extra.py:5-6,61`; `results/stats_extra.json` (25 tests) | – |
| 1.2 | p27–29 | ML vs statistics ("ML generalizes, no error bounds") | Y | Bootstrap CIs on every arm (REPORT.md:127); the LLM beats metadata LR, AUC 0.905 vs 0.605 | – |
| 1.3 | p32–34 | Featurization is the hard part | Y | LLM as featurizer: 10 criteria, then LR (`scripts/interpretable.py:67`, `results/interpretable.json`, AUC 0.885); TF-IDF probe (`scripts/leakage_audit.py:64`) | – |
| 1.4 | p35 | Datasaurus: summary statistics hide structure | P | Overall AUC broken down by subgroup in `results/error_analysis.json` (cancer error rate 0.41 vs 0.16 overall) | Say so in one sentence in §5.6. No cost |
| 1.5 | p38 | Data cleaning still needed | Y | DATASHEET.md:123 (39 duplicate rows); 2026 partial year excluded (REPORT.md:82) | – |
| 1.6 | p42 | Zero-shot learning | Y | `appealio/triage.py` `zero_shot`; REPORT.md:137 | – |
| 1.7 | p43, p75 | CLIP / contrastive co-embeddings | N/A | Input is text or a photo of text, read by a vision LLM (§7.5). Nothing needs image–text retrieval | – |
| 1.8 | p47–48 | GANs; PixelDefense (reject inputs with low generation probability) | N | – | Input-anomaly gate: score each uploaded letter's perplexity under the local Qwen2.5-0.5B (already installed, MLX) and flag outliers (injected text, non-denial uploads). Run it on the 25+20 injection letters from `scripts/robustness.py` against clean letters and report AUROC. **$0** |
| 1.9 | p61; L8 p26 | **Perplexity** as the metric for LLMs | N | grep finds no "perplex" anywhere in the repo | As 1.8, plus letter-level perplexity: chatbot vs v2 letters under a fixed local LM, to test whether fabricated letters are "more fluent" (this explains why the generic judge prefers them, §6.4). **$0** |
| 1.10 | p85 | LLMs can't do arithmetic: give them tools | Y | Deterministic PubMed and IMR lookups (`appealio/tools.py:47,55,102`); citations checked in code (`appealio/agent.py:275-282`) | – |
| 1.11 | p96–98 | Agent = LLM + tools; agentic workflow | Y | Research tool loop (`appealio/agent.py:155-200`); 7-node graph (`agent.py:331-343`) | – |
| 1.12 | p105 | API keys out of source | Y | `.gitignore:1` holds `.env`; grep finds no `sk-` keys in `*.py` | – |
| 1.13 | p106 (HW1-2) | Compression (zip) as an anomaly detector | N | – | gzip ratio of each letter as a second $0 anomaly feature next to 1.8. One line of Python |
| 1.14 | p17, p61 | Responsible AI; "metrics, not impressions" | Y | All of §7; leakage audit caught a false +0.035 (REPORT.md:295-299) | – |

## Lecture 2: neural nets, information theory, sampling

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 2.1 | p6–10 | Neural nets: neurons, weights, activations | P | Used only through LoRA (`scripts/finetune_local.py:7`) | N/A beyond this: building an MLP adds nothing to the task |
| 2.2 | p11–12 | Loss functions: MAE, MSE | Y (implicit) | Brier score is MSE on probabilities, reported for every arm (REPORT.md:129) | Label Brier as "MSE loss (L2 p11)" in the table. $0 |
| 2.3 | p13–17, 20–25 | Gradient descent, SGD, learning rate, batch size, backprop | P | LoRA training: 700 steps, batch 2, 2 epochs (REPORT.md:221) | No LR or batch sweep, and no loss curve shown. Add a 3-point LR or batch sweep on the local LoRA and plot validation loss (`logs/ft_local_train.log` already exists). **$0**, about 1 h on the laptop |
| 2.4 | p18–19 | Bad losses and activations (0-1 loss, vanishing gradient) | N/A | No custom network is trained | – |
| 2.5 | p35–37 | Softmax | Y | Decision model = softmax over option tokens A and B (`appealio/llm.py:128-155`) | – |
| 2.6 | p41 | Overfitting, validation error, epochs | P | LoRA validation loss 0.144 (REPORT.md:221); temporal train/test split | Show the train vs validation curve from `logs/ft_local_train.log`. $0 |
| 2.7 | p43–48 | Entropy | N | – | Binary entropy of the decision distribution as the router or uncertainty signal (it is monotone in the \|logit\| margin used at REPORT.md:201); say so. Also report the entropy of the base rate (0.69 → 0.89 bits) as the "majority class" log-loss floor. $0 |
| 2.8 | p49–55 | Cross-entropy as the loss | Y | Log-loss reported for every arm; calibration comparison (`scripts/calibration_compare.py:1-9`, `results/calibration_compare.json`: 1.98 → 0.40) | – |
| 2.9 | p57–61, 69 | Temperature (0 = argmax, 1 = sample) | Y | `temperature=0` in decision calls (`appealio/llm.py:142`); temperature scaling T=10.8 (REPORT.md:190); noise analysis (REPORT.md:575) | – |
| 2.10 | p62 | Build a toy LLM | N/A | Course exercise, not a product component | – |

## Lecture 3: generative architectures

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 3.1 | p5–8 | Encoder/decoder, autoencoders, latent space | N/A | The product generates text through hosted LLMs. A denial-letter autoencoder has no use | – |
| 3.2 | p9–13 | VAEs, reparameterization | N/A | Same reason | – |
| 3.3 | p17–20 | Word2Vec; **latent-space and embedding arithmetic** | N | Embeddings are used only for nearest-neighbour search (`appealio/memory.py:76`) | "Overturn direction": mean embedding of overturned minus upheld memory decisions. Project each test case onto it, report AUC as a $0 arm, and do the same for an age direction (65+ minus under-40) as a proxy audit. Uses cached embeddings, so **$0** |
| 3.4 | p30–34 | Normalizing flows; generated distribution ≠ training distribution | N/A (concept P) | The "distribution mismatch" idea appears as base-rate drift and calibration (REPORT.md:81, §5.3) | – |
| 3.5 | p36–40 | GANs: generator vs discriminator | P | Drafter vs critic loop (`agent.py:284-313`). Judge study pits a fabrication generator against judges (`scripts/judge_study.py:1-30`; detection recall 0.80, `results/judge_study.json`) | Name the analogy explicitly. $0 |
| 3.6 | p41–46 | Diffusion | N/A | No images are generated | – |
| 3.7 | p50–55 | CLIP / unCLIP / prior | N/A | Same | – |
| 3.8 | p56–65 | DALL-E 3: rewrite inputs into the detailed distribution the model expects ("upsampling" prompt) | P | `scripts/neutralize.py` rewrites Findings into case files; intake turns a letter into a structured `Intake` (`agent.py:81-93`) | Measure the gap it implies: real denial letters are thinner than case files (REPORT.md:175). Run triage on a "thin" version (intake from a synthetic denial letter) vs the case file for 50 cases (gpt-4.1-mini, **<$0.10**) and report the AUC drop |
| 3.9 | p66 | Encoder-decoder image captioning | N/A | – | – |
| 3.10 | p68–75 | Transformers, attention, QKV, positional encoding | N/A (concept) | – | See 4a.12 (lost in the middle) for the applied form |
| 3.11 | p76 | AlphaCode: sample many, then filter by evaluation | P | Keeps the best of up to 3 drafts (`agent.py:303-306`) | Best-of-N (N=3) drafts scored by the deterministic citation check plus critic, on 20 dev cases. About **$1.30** |
| 3.12 | p78 | 3D generation | N/A | – | – |

## Lecture 4a: agentic coding, MCP, context engineering, agent loops

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 4a.1 | p3, 18–42 | By hand vs vibe-coded vs collaborative; how AI coding was used | **N** | No CLAUDE.md, no process notes; git has 4 commits (`git log`); README and REPORT never say how the code was written | Add a "How this was built" section: which parts an agent wrote, which plans or reviews were used, what had to be fixed by hand (e.g. leakage self-retrieval bug, REPORT.md:177). **$0, high grading value** (Lecture 8 p3 "show your work") |
| 4a.2 | p22–38 | Cyclomatic complexity; Goodhart ("measure becomes target") | N | – | `radon cc -s appealio scripts` → report the mean and worst functions (`grounded.py` 687 lines, `judge_study.py` 922). $0. Goodhart is already shown in substance (the judge rewards fabrication, §6.4); cite p37 |
| 4a.3 | p43–46 | Few-shot / "bootstrap with an MVP" | Y | Few-shot triage arm (`appealio/triage.py:37-41`, AUC 0.910) | – |
| 4a.4 | p47 | Agents write tests | **N** | No `tests/` directory | pytest for `check_citations` (`agent.py:275`), the scrubber (`privacy.py`, planted-identifier cases already exist) and the router threshold. $0 |
| 4a.5 | p48, 105, 108–112 | Self-review is biased; reviewer in a separate agent, different model, team of reviewers | Y | Critic is gpt-5 over gpt-5-mini drafts (`agent.py:295-297`); cross-family judges (`results/cross_judge.json`); 5-judge study incl. self-preference (`results/judge_study.json` `self_preference`) | – |
| 4a.6 | p51–52 | Model vs agent | Y | Decision model (no tools) vs research agent (tools) | – |
| 4a.7 | p54–55 | MCP: **tools, resources, prompts** | P | 4 `@mcp.tool()`s only (`appealio/mcp_server.py:26-54`); `results/mcp_eval.json` 4/4 pass | Add `@mcp.resource` for MODEL_CARD.md and DATASHEET.md (transparency at the protocol level), and an `@mcp.prompt` "review my appeal for made-up facts" that carries the strict-judge rubric. Rerun `scripts/mcp_eval.py`. $0 |
| 4a.8 | p56 | JSON-RPC, stdio transport | Y | Real client over stdio, protocol 2025-11-25 (REPORT.md:607) | – |
| 4a.9 | p59–60, 70 | Context engineering (what goes into the prompt) | Y | Raw letter never reaches downstream nodes; structured case file only (REPORT.md:106); evidence and precedents truncated (`agent.py:243,256`) | – |
| 4a.10 | p71–75, 82–83 | CLAUDE.md, context canary, rules of engagement | N | Not in the repo | Folded into 4a.1 |
| 4a.11 | p64 | **Lost in the middle** | N | – | Triage RAG: reorder the 5 retrieved decisions (most similar first, in the middle, or last) on the 388 test cases with gpt-4.1-mini, about 3×$0.16. **<$0.50**. Directly tests a lecture claim on this task |
| 4a.12 | p66–67 | Compaction / summarized memory | N/A | Single-pass pipeline with no long conversations | – |
| 4a.13 | p88–89 | Tool naming, deferred tool loading | Y | Descriptive tool names and docstrings (`mcp_server.py:27-54`) | – |
| 4a.14 | p102–104 | Agent loop / ReAct (reason, act, observe) | Y | Up to 6 tool rounds (`agent.py:170-186`); revise loop `after_critic` (`agent.py:312`) | – |
| 4a.15 | p106 | Limit iterations | Y | `revisions >= 3` cap (`agent.py:313`) | – |
| 4a.16 | p114 | Software factory | N/A | One-person project | – |

## Lecture 4b: responsible AI

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 4b.1 | p7 | Six dimensions: privacy, fairness, explainability, robustness, transparency, governance | Y | REPORT §7.1–7.4 (lines 472-596) | – |
| 4b.2 | p8 | Alignment | P | Data/instruction separation, "side with the patient" (REPORT.md:690) | Thin. One paragraph tying the judge study (judges reward fabrication) to reward misspecification is enough. $0 |
| 4b.3 | p9, 19–20 | Trade-offs: privacy vs explainability, transparency vs security | P | Coverage vs faithfulness trade-off measured (§6.2) | Not discussed explicitly. The app shows 8 past decisions as an explanation, yet DATASHEET says the Findings contain exact ages and physician names (REPORT.md:83). That is a live privacy-vs-explainability conflict. Scrub the displayed excerpts with `privacy.scrub` and write it up. $0 |
| 4b.4 | p21 | Bias is overloaded (bias-variance vs social) | P | Depth-3 tree vs LR (REPORT.md:269) | One sentence. $0 |
| 4b.5 | p22–23 | Disparate treatment vs impact vs outcome | Y | Counterfactual swaps (REPORT.md:481-487); four-fifths (`scripts/stats_extra.py:35-37`) | – |
| 4b.6 | p24 | Group vs individual fairness | Y | Group: FNR gaps (REPORT.md:491-498). Individual: same-case sex and age swaps | Label which is which. $0 |
| 4b.7 | p27–39 | Fairness across the lifecycle: stakeholders, ethical fit, data, algorithm, metrics with CIs, **drift**, **way for users to contest decisions** | P | Per-group CIs (REPORT.md:517); drift diagnosed (REPORT.md:81) | **No in-app feedback or contest channel** (grep `feedback` in `app.py`: none) and no drift-monitoring plan. Add an `st.form` "report a problem with this estimate or letter" that appends to `logs/feedback.jsonl`, plus a monitoring rule (refit Platt yearly, alert when the rolling overturn rate moves >5 pts). $0 |
| 4b.8 | p41 | Human-centered design: is AI necessary, or would a simple rule system do? | Y | `scripts/interpretable.py`; AUC 0.885 vs 0.899 (REPORT.md:262-285) | – |
| 4b.9 | p43–44 | Biased data in, biased model out (skewed, tainted, proxies) | Y | Proxies via Cramér's V (`scripts/fairness.py:157`, V=0.34) | – |
| 4b.10 | p45 | **Data integrity = feature quality + feature sampling + label quality** | P | Only scattered across §3 and DATASHEET. Never organized under this equation | Add a 3-row table. **Feature quality:** features are outputs of another model (LLM-rewritten case files, LLM-extracted criteria), which slide p46 warns against; the leakage audit is the evidence. **Sampling:** selection bias, since only patients who file IMR are in the data (<1% of denials, REPORT.md:35), California only, and Medicare 65+ under-sampled. **Label quality:** the IMR outcome is a tainted or proxy label; reference reasons hand-checked 70/72 (BENCHMARK.md). $0 |
| 4b.11 | p46 | Feature quality (direct, reproducible, understandable) | P | Strict atomic-field re-extraction (REPORT.md:160) | See 4b.10 |
| 4b.12 | p47 | Sampling biases: selection, measurement, historical, confirmation | P | Historical (age gradient, REPORT.md:477); temporal drift | **Selection bias (who appeals) is never discussed** (grep "selection" finds only four-fifths). One paragraph. $0 |
| 4b.13 | p50 | Label quality: tainted and imprecise labels | P | Error analysis "label or data error 1/30" (REPORT.md:256); reason hand-check (BENCHMARK.md) | Fold into 4b.10 |
| 4b.14 | p51 | Datasheets | Y | `DATASHEET.md` (collection p136, duplicates p123) | – |
| 4b.15 | p52–53 | EDA; correlations with sensitive attributes | Y | `scripts/fairness.py:157-173`; `results/fairness.json` | – |
| 4b.16 | p54–57 | Label imbalance metrics: **CI_norm, DPL**, accuracy difference | P | Equivalent gaps reported (FNR and selection ratios) but not the named metrics | Compute CI_norm and DPL for sex and age bands on the memory and test splits from `data/processed`. 10 lines, $0 |
| 4b.17 | p59 | Redaction, **k-anonymity** | P | Redaction yes (`appealio/privacy.py`, 98.7% recall, `results/privacy_compare.json`); k-anonymity no | k-anonymity of (age band, sex, diagnosis, treatment, year) over the 42,749 public rows, plus the share of rows with k<5. Supports the §3 residual-identifier claim with a number. $0 |
| 4b.18 | p60–61 | Differential privacy | N/A (argued) | REPORT.md:698 | Accept. Optional $0 demo: randomized-response release of the per-age overturn rates (flip 25%) showing the age gradient survives |
| 4b.19 | p62–64, 70 | **Reweighting / upsampling / SMOTE** | N | – | Mitigation is currently only by threshold. Refit Platt or the criteria LR with group-balanced sample weights (age 65+ upweighted) and report the equal-opportunity change against the 0.77 baseline (REPORT.md:521), plus p70's accuracy trade-off. Uses cached predictions, so **$0** |
| 4b.20 | p72 | Explainability (law requires explained denials) | Y | Criteria coefficients (REPORT.md:271-280); evidence IDs per argument | – |
| 4b.21 | p74 | Evaluate performance **and** fairness | Y | §5.6 + §7.1 | – |
| 4b.22 | p41 | Opt-out / consent | Y | Photo consent checkbox (`app.py:39-43`) | – |

## Lecture 5: customizing LLMs, prompt engineering, RAG

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 5.1 | p8–16 | Why customize (domain limits, accuracy, bias) | Y | §2 risks list (REPORT.md:38-45) | – |
| 5.2 | p20–21 | Unsupervised learning / clustering | Y | Louvain communities in GraphRAG (`appealio/graphrag.py:173`); embedding canonicalization (`scripts/graphrag_canon.py:5`) | – |
| 5.3 | p23 | Supervised learning | Y | LR, tree, Platt | – |
| 5.4 | p25 | Semi-supervised (masking) | N/A | Concept of pre-training | – |
| 5.5 | p27–29, 58–71 | **RL: states/actions, Bellman, Q-learning, policy gradient, PPO** | N | Argued only for RLHF (REPORT.md:694-697) | Two-arm contextual bandit over {RAG, zero-shot} triage keyed by denial type, using rewards from cached train predictions (−log-loss). Report the learned policy vs fixed arms. Uses cached predictions, so **$0**. Honest framing: tabular Q over 2 states and 2 actions, as in the p63 grid world |
| 5.6 | p39 | Model cards | Y | `MODEL_CARD.md` (out-of-scope uses at line 25) | – |
| 5.7 | p41 | Pretraining / additional pretraining | N/A | Out of scope (REPORT.md:700) | – |
| 5.8 | p43–45 | Fine-tuning, PEFT/LoRA, transfer learning | Y | `scripts/finetune_local.py`; AUC 0.43 → 0.71 (REPORT.md:224-227); blocked OpenAI job documented (REPORT.md:219) | – |
| 5.9 | p47, 51–52 | **RLHF** / instruction tuning | P (argued) | Argued not applicable because the labels flip with the rubric (REPORT.md:694-697) | **That argument is weaker now.** `results/judge_study_twins.jsonl` has controlled fabricated-vs-neutral twins whose preference label does *not* depend on any judge. DPO the local Qwen2.5-0.5B on 78 twin pairs (TRL or mlx-lm, CPU), then report the held-out reward margin, i.e. how often the policy prefers the faithful twin. **$0**. Or rewrite §8 to acknowledge the twins and explain why they still aren't used |
| 5.10 | p55–56 | Self-rating RL / "checking is easier than creating" | P | Deterministic verifier + critic as an inference-time reward (`agent.py:275-306`) | Name it as such; see 3.11 |
| 5.11 | p81–84 | Few-shot / one-shot | Y | `triage.py:37-41` | – |
| 5.12 | p87 | Rule: **delimiters** | P | Section labels `CASE FILE:`, `EVIDENCE LIST:` (`agent.py:266-268`); `<<<…>>>` only in the second photo pass (`agent.py:90`) | The untrusted letter in intake is passed bare as the user message (`agent.py:91-93`). Wrap it in `<denial_letter>…</denial_letter>` tags and rerun the subtle-injection test (`scripts/robustness.py`, 20 cases, **<$0.50**). This makes delimiters a measured defence |
| 5.13 | p88, 92 | Rule: structured output / specified format | Y | `llm.parse` with `response_format=schema` (`appealio/llm.py:101-108`); Intake, Letter, Critique, ArgPlan models | – |
| 5.14 | p89 | Rule: ask the model to check conditions | Y | `injection_detected` flag (`agent.py:84`); critic's (a)/(b)/(c) checks (`agent.py:290-294`) | – |
| 5.15 | p91 | Rule: specify the steps | Y | Numbered steps 1–5 in `DRAFT_SYS` (`agent.py:200-214`); research "(1)…(2)…" (`agent.py:162-167`) | – |
| 5.16 | p93 | Rule: work out its own solution before concluding | Y | Strict judge "First list any patient facts… NOT in the case file" (`scripts/eval_letters.py:56-57`); fabaware protocol (`scripts/judge_study.py`); 104/120 vs 21/120 flip (REPORT.md:21-22) | Strongest single piece of course-technique evidence. Label it "Fulford–Ng tactic 6" in the report |
| 5.17 | p94–95 | Chain-of-thought | Y | `triage.py` `chain_of_thought`; AUC 0.888, ECE 0.099 (REPORT.md:142) | – |
| 5.18 | p96–97 | **COSTAR** | P | REPORT §8 claims "role/format (COSTAR)" (REPORT.md:674), but no prompt is written as COSTAR. DRAFT_SYS has Context, Objective and Audience implicitly | The claim overstates the code. Either remove it or run a COSTAR-structured draft prompt as an ablation on the 30-case dev split of `BENCHMARK.md` (**about $2**) |
| 5.19 | p103–106 | RAG | Y | `memory.search` (`appealio/memory.py:71-76`); RAG triage; precedent RAG in drafting (`agent.py:254-257`); strict-file gain +0.024 (REPORT.md:168) | – |
| 5.20 | p108–112 | Embeddings | Y | `text-embedding-3-small` via `llm.embed` (`appealio/llm.py:159`) | – |
| 5.21 | p113–116 | Cosine vs **other similarity measures** | P | Cosine only (`memory.py:76`) | kNN arm with dot product vs Euclidean vs BM25 (`rank_bm25`), on cached vectors. $0 |
| 5.22 | p117–118 | Embedding arithmetic | N | – | See 3.3 |
| 5.23 | p122–124 | Vector DBs, ANN (LSH, HNSW), **FAISS** | P | Exact brute-force numpy search over 36,758 vectors (`memory.py:76`). No FAISS or ANN | `faiss.IndexHNSWFlat` vs exact search: recall@8 and latency. $0. Shows the lecture's ANN trade-off on real data |
| 5.24 | p125 | Document loaders | P | `pypdf` for PDF upload (`app.py:34-35`) | Fine as is |
| 5.25 | p126–127 | Streamlit RAG app; RAG web service | Y | `app.py`; MCP server as the callable service | – |
| 5.26 | p128–143 | GraphRAG: entities, communities, summaries, global vs local, comparison with vector RAG | Y | `appealio/graphrag.py:10-16,173,273-300`; `results/graphrag.json`, `graphrag_canon.json`; build cost $1.72 (REPORT.md:315) | – |

## Lecture 6: apps

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 6.1 | p2–4 | Streamlit | Y | `app.py:15-43` (limits expander, uploader, consent); AppTest run (REPORT.md:614) | – |
| 6.2 | p5–7 | A model is not an application | Y | Full pipeline, app, MCP, logging (`appealio/llm.py` logs every call) | – |
| 6.3 | p8–12 | LangChain / LangGraph runnable graphs, conditional edges | Y | `StateGraph` with a conditional edge (`agent.py:13,331-343`); drafting route (`agent.py:149`) | – |
| 6.4 | p13 | Agent = action + action input | Y | Tool calling (`agent.py:170-186`) | – |

## Lecture 7: variations on a theme

| # | Slide | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 7.1 | p2 | Don't just use your favourite frontier model | Y | `results/cross_model.json`: 6 models, 4 families (REPORT.md:343-357) | – |
| 7.2 | p3–5 | Orchestrators: pi, oh-my-pi | N/A | Harnesses for coding agents; the product needs no coding harness | Mention in 4a.1 if pi or Claude Code built the project |
| 7.3 | p6–9 | Decision models (Jev, OpenJev) | Y | One-token logprob decision (`appealio/llm.py:128-155`) | – |
| 7.4 | p10 | SemIf locally | Y | `appealio/semif.py:13-30`; AUC 0.924 on 100 cases (REPORT.md:144); privacy second gate (REPORT.md:214) | – |
| 7.5 | p11–12 | Routers, OpenRouter | Y | Learned margin router τ=0 (REPORT.md:198-207, `scripts/router_analysis.py`); `openrouter/auto` arm 0.868 (`results/cross_model.json`) | – |
| 7.6 | p13–14 | Meta-agents | Y | Critic meta-agent (`agent.py:288`) | – |
| 7.7 | p15 (HW7-1) | "Jev claims no hallucinations": what does it mean? | P | A decision model can only return an option. Implicit in design | Two sentences: the triage cannot hallucinate text but can be confidently wrong (ECE 0.19 raw), so "no hallucination" ≠ "correct". $0 |

## Lecture 8: final-project guidelines, recap, formal verification

| # | Slide / code | Technique | Used | Evidence | Cheap way to add, or why N/A |
|---|---|---|---|---|---|
| 8.1 | p3 | "Use a variety of techniques" | Y | REPORT §8 table (REPORT.md:669-702) | References say "Lectures 1–7" (last REPORT reference line). Add Lecture 8 |
| 8.2 | p3 | **"Show your work, even rejected paths"** | P | Strong in REPORT: v1→v2→v3, router redesign, 4 rounds, leakage-inflated +0.035. **But the newest work is missing from REPORT**: grep finds no BENCHMARK, judge study, grounded pipeline (g1–g7) or human-agreement results in REPORT.md | Add a REPORT section summarizing `BENCHMARK.md`, `results/grounded_rounds.json` (g1…g7, each with a diagnosis), `results/judge_study.json` and `results/human_agreement.json`. **$0, highest impact** |
| 8.3 | p3 | "How you kept it responsible" | Y | §7 + MODEL_CARD + DATASHEET | Stale claim: REPORT.md:439 says the human rating is "pending", but `results/human_agreement.json` has 20 rated pairs (humans prefer Appealio 16/20, p=0.012; humans flag fabrication in baseline 14 vs Appealio 0; strict Gemini judge κ=0.74). Update the text |
| 8.4 | L8 p26 | Perplexity / cross-entropy as a formal metric | N | – | See 1.9 |
| 8.5 | code part1 | Lean: generate, then verify proofs | N/A | No mathematical proofs in the domain | – |
| 8.6 | code part2 | **Constrained decoding: logit masking, GBNF grammars** | P | OpenAI strict JSON-schema outputs (`llm.py:105-108`) are grammar-constrained decoding; `max_tokens=1` decisions | Explicit logit masking would fix a measured bug. REPORT.md:194 says the losing option falls outside the top-20 logprobs in 60% of cases. Pass `logit_bias={tokA:+100, tokB:+100}` on gpt-4.1-mini: both options then appear and their ratio is preserved. Rerun 388 test cases (**about $0.04**) and report saturation % and ECE before vs after. For SemIf, a one-line `A|B` GBNF grammar |
| 8.7 | code part3 | Z3/SMT and Dafny checkers; LLM + verifier repair loop | (in progress elsewhere) | Not counted here, as instructed | Note: Appealio's citation registry (`agent.py:275-282`) + revise loop is already a "deterministic checker + LLM repair" loop. Say so when the formal one lands |
| 8.8 | code part4 | Limits: weak specs and cheats that still "verify" | P | Shown in substance: citation check passes a real PMID that doesn't support the claim; BENCHMARK adds an abstract-support judge (BENCHMARK.md "Citation validity"); 403/406 valid | Frame it as "our spec (PMID ∈ registry) is weak; here is the cheat it admits and the stronger spec". $0 |
| 8.9 | p73 | Keep up with research papers | Y | 40+ references incl. 2026 papers (REPORT.md:724+) | – |

## Verification notes (claims checked against files)

- **Confirmed:** LangGraph conditional edge, citation registry, critic, few-shot, CoT, logprob decision model (`temperature=0`, `max_tokens=1`), Platt/temperature/isotonic comparison, LoRA, SemIf, GraphRAG with Louvain, global and local search, MCP (tools only), Streamlit consent gate, spaCy scrubber, four-fifths and equal opportunity, Cramér's V, Holm.
- **Overstated:** "COSTAR" (REPORT.md:674): no prompt is COSTAR-structured. "Vector database": a numpy matrix, not a vector DB.
- **Stale:** human rating "pending" (REPORT.md:439) vs completed `results/human_agreement.json`.
- **Unreported in REPORT:** BENCHMARK.md, the grounded g1–g7 pipeline and ablations, the 5-judge dose-response study ($24.2 spend, `results/judge_study.json` `spend_usd`), and human agreement. The docs/ page mentions the benchmark and dose-response, but REPORT does not.
- **Uncomfortable result a grader will notice in BENCHMARK.md:** plain RAG (coverage 0.897, unsupported 0.015) is within noise of Appealio v2 (0.879, 0.009) at lower cost. REPORT should state what the full agent adds over plain RAG; otherwise the agent's complexity looks unjustified.
- **No tests, no process record:** no `tests/` and no CLAUDE.md, so nothing shows how AI-assisted coding was used (Lecture 4a is half the course's agentic content).

## Gaps ranked by grading impact

1. **Newest work missing from REPORT** (8.2, 8.3): benchmark, g1–g7 grounded rounds, judge dose-response study, completed human rating (16/20, p=0.012). These are the best "show your work / rejected paths" evidence and are currently invisible. $0.
2. **No record of how AI coding was used** (4a.1, 4a.2, 4a.4, 4a.10): add a build-process section, radon complexity numbers and a few pytest tests. $0.
3. **Data integrity = feature + sampling + label quality** (4b.10–4b.13), including the never-mentioned IMR selection bias and the "features are outputs of another model" issue. A slide-titled equation the grader will look for. $0.
4. **Bias mitigation by reweighting/upsampling** (4b.19) and named imbalance metrics CI_norm/DPL (4b.16): mitigation is currently only by threshold. $0 on cached predictions.
5. **User contest/feedback channel + drift monitoring** (4b.7): Streamlit form + monitoring rule. $0.
6. **Constrained decoding / logit masking** (8.6): `logit_bias` on A/B fixes the documented top-20 saturation. About $0.04.
7. **RLHF argument undercut by own data** (5.9): DPO on the judge-study twins locally, or acknowledge the twins in §8. $0.
8. **Perplexity / compression anomaly gate** (1.9, 1.13, 1.8): local Qwen perplexity + gzip ratio on injection vs clean letters. $0.
9. **Delimiters as a measured injection defence** (5.12): tag the untrusted letter, rerun 20 subtle-injection cases. <$0.50.
10. **Lost-in-the-middle test** (4a.11): reorder RAG context on 388 cases. <$0.50.
11. **MCP resources and prompts** (4a.7): model card and datasheet as resources, strict-review rubric as a prompt. $0.
12. **FAISS/HNSW vs exact search; other similarity measures** (5.21, 5.23). $0.
13. **Embedding arithmetic "overturn direction" + age-direction proxy audit** (3.3, 5.22). $0.
14. **Fix overstatements**: COSTAR claim, "Lectures 1–7" reference; plain RAG ≈ v2 explanation. $0.
15. Small items: entropy (2.7), RL bandit framing (5.5), k-anonymity (4b.17), LR/batch sweep (2.3), privacy-vs-explainability of displayed past-case excerpts (4b.3).

## Update after the gap work and the REPORT revision

The audit above is the pre-gap snapshot and is kept as written. Current status of every item it marked N, P or stale (details in `results/gaps_summary.md` and the REPORT sections listed):

| Item | Was | Now | Evidence |
|---|---|---|---|
| 1.8, 1.9, 1.13, 8.4 Perplexity / gzip gate | N | Y (rejected path) | `results/gap_perplexity.json`; REPORT §7.10 |
| 2.7 Entropy | N | Y | Local LoRA triage: full-vocab entropy predicts errors with AUROC 0.66, which ties calibrated confidence (0.67) (`results/course_entropy.json`, gaps_summary C2) |
| 3.3, 5.22 Embedding arithmetic | N | Y | `results/gap_embedding_arithmetic.json`; REPORT §7.10 |
| 4a.1, 4a.2, 4a.4 Tests, complexity | N | Y | `tests/` (24/24 pass), `results/gap_complexity.txt`; REPORT §7.10 |
| 4a.7 MCP resources and prompts | P | Y | `results/gap_mcp_resources.json`; REPORT §7.10 |
| 4a.11 Lost in the middle | N | Y | `results/gap_lost_middle.json`; REPORT §7.10 |
| 4b.7 Contest channel, drift | P | Y | `app.py` form, `appealio/monitor.py`, `results/gap_drift.json` |
| 4b.10–4b.13 Data integrity | P | Y | `results/gap_data_integrity.json`; REPORT §7.10 |
| 4b.16, 4b.19 Imbalance metrics, reweighting | N/P | Y | `results/gap_bias_mitigation.json`; REPORT §7.10 |
| 5.9 RLHF / DPO | P | Y (local demonstration) | `results/gap_dpo.json` (redone with validation and control); REPORT §7.10, §8 |
| 5.12 Delimiters | P | Y (rejected path) | `results/gap_delimiters.json`; REPORT §7.10 |
| 5.18 COSTAR | P, overstated | P, claim corrected | REPORT §8 now says the prompts carry role/audience/format elements but are not COSTAR templates |
| 5.21, 5.23 Similarity measures, FAISS/HNSW | P | Y (offline only) | `results/gap_ann.json`; production keeps exact numpy cosine search (REPORT §8, §7.10) |
| 8.1 "Lectures 1–7" reference | stale | fixed | REPORT references list Lectures 1–8 |
| 8.2 Newest work missing from REPORT | P | Y | REPORT §6.6–6.9, §5.11, §7.8–7.9 |
| 8.3 Human rating "pending" | stale | fixed | REPORT §6.4 (`results/human_agreement.json`) |
| 8.6 Logit masking | P | Y (rejected path) | `results/gap_constrained.json`, `gap_constrained_local.json`; REPORT §7.10 |
| 8.7 Z3 verifier + repair loop; Dafny | in progress | Y (Dafny now real) | `appealio/verify.py`, `results/verify_*.json`; REPORT §6.9. The edit applier and E7 frame are in real Dafny (`verify/AppealEdits.dfy`, 29/29 obligations verified), compiled to Python, and byte-identical to the Python applier on 314/314 logged repair rounds (`results/course_dafny.json`, gaps_summary C1) |
| 8.8 Weak specs that still verify | P | Y | `results/verify_gaps.json` (G1–G6); REPORT §6.9 |
| Plain RAG ≈ v2 | unaddressed | addressed | REPORT §6.6 states it and what v2 adds (5 vs 15 letters with a patient fabrication) |
| 5.5 RL (bandit) | N | Y (off-policy replay) | Contextual Thompson escalation router over 1,165 logged cases; regret vs best fixed arm 3.8 (λ=0) and −2.0 (λ=0.005) (`results/course_bandit.json`, gaps_summary C6) |
| 4b.17 k-anonymity | P | Y | Atlas: 51–82% of rows have k<5 depending on the quasi-identifier set. Reaching k≥5 costs metadata AUC 0.725→0.713 at best, and the free-text treatment field must be dropped (`results/course_kanon.json`, gaps_summary C7) |
| 2.3, 2.6 LR sweep, validation curves | P | P (not run) | Script written (`scripts/course_lr_sweep.py`, 4-point LoRA LR sweep with validation curves) but the sweep has not completed; no result is claimed (gaps_summary C4) |
| 3.11, 5.10 Best-of-N with a verifier as reward | P | Y | Local drafter, N∈{1,2,4,8}, deterministic spec checks as reward (`results/course_best_of_n.json`, gaps_summary C3) |
| 8.7b Formalizer instability | open | Y | 2-of-3 self-consistency predicted 0.68 → 0.75 test-retest agreement; measured on 60 letters × 6 fresh verifications: 0.667 → 0.733 (+0.067 [−0.017, 0.156], not significant) (`scripts/course_vote.py`, `results/course_vote.json`, gaps_summary C5) |
