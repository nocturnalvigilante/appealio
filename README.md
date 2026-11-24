# Appealio

An AI agent that turns a health-insurance denial into a cited appeal letter for California Independent Medical Review (IMR). It also estimates the chance that the appeal wins and audits itself for privacy, fairness, robustness and hallucination.

Final project for MPCS 57200 Generative AI (UChicago, Autumn 2026). The full write-up is in [`REPORT.md`](REPORT.md) (PDF: [`REPORT.pdf`](REPORT.pdf)), the model card in [`MODEL_CARD.md`](MODEL_CARD.md) and the dataset datasheet in [`DATASHEET.md`](DATASHEET.md).

## Pipeline

```
denial letter (text / PDF / photo)
  └─ scrub        local PHI removal (regex + name rules); optional local SemIf residual-PHI check
  └─ intake       structured case file + prompt-injection flag            gpt-5-mini, structured output
  └─ triage       RAG over 36,758 past IMR decisions → decision model     gpt-4.1-mini logprobs
                  router: escalate to gpt-4.1 only when 0.35 < p < 0.65; Platt-calibrated
  └─ research     tool-calling agent: PubMed + past-case search           gpt-5-mini + tools (also MCP)
  └─ draft        cheap or strong model chosen by a conditional edge      gpt-5-mini / gpt-5
  └─ critic       meta-agent + deterministic citation check; ≤2 revisions gpt-5
  └─ finalize     letter + calibrated chance + disclaimer
```

The product uses OpenAI. Every call goes through [`appealio/llm.py`](appealio/llm.py), which logs the step, model, tokens, latency and cost of each call to `logs/`. Model ids of the form `provider/model` (e.g. `anthropic/claude-sonnet-5.5`) are routed to OpenRouter, used only for the cross-family experiments; set `OPENROUTER_API_KEY` in `.env` to run them.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm   # NER model for the local PHI scrubber
echo "OPENAI_API_KEY=sk-..." > .env            # never committed
echo "OPENROUTER_API_KEY=sk-or-..." >> .env     # optional: cross-family experiments only
# data: CHHS "Independent Medical Review (IMR) Determinations, Trend" CSV → data/raw/imr.csv
.venv/bin/python -c "from appealio import memory; memory.build()"   # embed 2001-2023 decisions
.venv/bin/streamlit run app.py                                        # web app
.venv/bin/python -m appealio.mcp_server                               # MCP server (4 tools)
```

## Spending guard

Every hosted model call passes through `appealio/budget.py`, which enforces hard caps of **$33 on OpenAI** and **$20 on OpenRouter**. Before a request is sent, its worst-case cost is reserved; if that could pass the cap, the request is refused and never sent. Batch and fine-tuning jobs and unpriced models are blocked. Check spending with `python -m appealio.budget status`. Run paid jobs from one machine only, since each machine keeps its own ledger (`logs/budget_ledger.json`).

## Reproduce the experiments

| Script | What it measures |
|---|---|
| `scripts/neutralize.py` | Builds outcome-blind case files (2024-25 test, 2022-23 train) with an LLM leak check |
| `scripts/evaluate.py` | Triage arms (baselines, zero-/few-shot, CoT, RAG, router, local fine-tune, GraphRAG): AUC, Brier, ECE, log-loss, cost |
| `scripts/leakage_audit.py` | Threats to validity: TF-IDF probe, strict re-extraction |
| `scripts/calibrate.py` | Platt calibration of the deployed triage |
| `scripts/finetune.py` | Fine-tunes gpt-4.1-mini as the decision model (blocked: OpenAI closed self-serve fine-tuning to the org, see REPORT §5.5) |
| `scripts/finetune_local.py` | Local LoRA fine-tune of Qwen2.5-0.5B with MLX (separate `.venv-mlx`, `pip install mlx-lm`): scores the base and fine-tuned models |
| `scripts/eval_letters.py` | Letter quality vs a one-shot baseline, judged against the real reviewer's reasons; PubMed citation verification |
| `scripts/fairness.py` | Subgroup error rates, counterfactual sex/age swaps, proxy analysis |
| `scripts/robustness.py` | Prompt injection, fabricated-citation bait, paraphrase, distractors |
| `scripts/privacy_eval.py` | PHI scrubbing recall on synthetic letters with planted identifiers |
| `scripts/calibration_compare.py` | Temperature scaling vs Platt vs isotonic; log-loss (cross-entropy) |
| `scripts/error_analysis.py` | Triage errors by denial type/treatment/diagnosis; causes of the 30 most confident errors |
| `scripts/interpretable.py` | Explainability: 10 LLM-extracted criteria + logistic regression / decision tree vs the LLM |
| `scripts/graphrag_eval.py`, `graphrag_canon.py` | GraphRAG (knowledge graph + community summaries over past decisions) vs vector RAG triage; entity-canonicalization iteration |
| `scripts/iterate_triage.py`, `iterate_round2.py`–`iterate_round4.py` | Four improvement rounds (prompting, stacking, leakage re-test, strict-only fit) |
| `scripts/multimodal_eval.py`, `image_injection_eval.py` | Photo-of-letter intake: clean scan / phone photo / low quality vs text; injection printed inside a photo |
| `scripts/privacy_compare.py` | Scrubber v2 (frozen in `scripts/privacy_v2_baseline.py`) vs v3 on identical letters |
| `scripts/mcp_eval.py` | End-to-end MCP client test of the 4 server tools |
| `scripts/cross_model.py` | OpenRouter: zero-shot triage with Claude, Gemini, DeepSeek, Llama and the auto router; strict-file and counterfactual checks for the best one |
| `scripts/cross_judge.py` | OpenRouter: re-judges all letter pairs with Claude and Gemini (identical prompts, both orders): self-preference, position bias, κ |
| `scripts/human_rating_kit.py`, `human_agreement.py` | Blind human-rating kit (`results/human_rating/rate.html`) and human–judge agreement |
| `scripts/stats_extra.py` | Four-fifths and equal-opportunity ratios; letter significance tests; Holm correction |
| `scripts/figures.py` | Report figures → `results/figures/` |
| `scripts/build_pdf.py` | REPORT.md → REPORT.pdf (needs `pip install markdown` and Chrome) |
| `run_all.sh` | Reproduces everything in order (cached; costly steps marked) |

## Data

The California Department of Managed Health Care's IMR determinations are public at data.chhs.ca.gov: 42,749 decisions from 2001 to 2026, each with the reviewer's findings. Appealio uses a temporal split. Decisions from 2023 and earlier form the agent's case memory. Decisions from 2024–2025 are the test set and are never indexed.

## Large data files
Files over GitHub's 100 MB limit (atlas batches, TX/NY external data, memory index, stage logs) are stored as split archives in `large/`. Restore them with `bash scripts/restore_large.sh`. API keys go in a local `.env` (not committed).
