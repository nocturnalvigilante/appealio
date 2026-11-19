# Appealio

An AI agent that turns a health-insurance denial into a cited appeal letter for California Independent Medical Review (IMR). It also estimates the chance that the appeal wins and audits itself for privacy, fairness, robustness and hallucination.

Final project for MPCS 57200 Generative AI (UChicago, Autumn 2026). The full write-up is in [`REPORT.md`](REPORT.md) and the model card in [`MODEL_CARD.md`](MODEL_CARD.md).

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

OpenAI is the only hosted model provider. Every call goes through [`appealio/llm.py`](appealio/llm.py), which logs the step, model, tokens, latency and cost of each call to `logs/`.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm   # NER model for the local PHI scrubber
echo "OPENAI_API_KEY=sk-..." > .env            # never committed
# data: CHHS "Independent Medical Review (IMR) Determinations, Trend" CSV → data/raw/imr.csv
.venv/bin/python -c "from appealio import memory; memory.build()"   # embed 2001-2023 decisions
.venv/bin/streamlit run app.py                                        # web app
.venv/bin/python -m appealio.mcp_server                               # MCP server (4 tools)
```

## Reproduce the experiments

| Script | What it measures |
|---|---|
| `scripts/neutralize.py` | Builds outcome-blind case files (2024-25 test, 2022-23 train) with an LLM leak check |
| `scripts/evaluate.py` | Triage: 14 arms (baselines, zero-/few-shot, CoT, RAG, fine-tuned, router): AUC, Brier, ECE, cost |
| `scripts/leakage_audit.py` | Threats to validity: TF-IDF probe, strict re-extraction |
| `scripts/calibrate.py` | Platt calibration of the deployed triage |
| `scripts/finetune.py` | Fine-tunes gpt-4.1-mini as the decision model (blocked: OpenAI closed self-serve fine-tuning to the org, see REPORT §5.5) |
| `scripts/finetune_local.py` | Local LoRA fine-tune of Qwen2.5-0.5B with MLX (separate `.venv-mlx`, `pip install mlx-lm`): scores the base and fine-tuned models |
| `scripts/eval_letters.py` | Letter quality vs a one-shot baseline, judged against the real reviewer's reasons; PubMed citation verification |
| `scripts/fairness.py` | Subgroup error rates, counterfactual sex/age swaps, proxy analysis |
| `scripts/robustness.py` | Prompt injection, fabricated-citation bait, paraphrase, distractors |
| `scripts/privacy_eval.py` | PHI scrubbing recall on synthetic letters with planted identifiers |
| `scripts/figures.py` | Report figures → `results/figures/` |

## Data

The California Department of Managed Health Care's IMR determinations are public at data.chhs.ca.gov: 42,749 decisions from 2001 to 2026, each with the reviewer's findings. Appealio uses a temporal split. Decisions from 2023 and earlier form the agent's case memory. Decisions from 2024–2025 are the test set and are never indexed.
