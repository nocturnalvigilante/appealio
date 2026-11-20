#!/usr/bin/env bash
# Reproduce every result in REPORT.md, in dependency order.
#
# Every step caches its outputs (data/, results/), so a rerun only pays for what is missing.
# Steps marked $$ call the OpenAI API; the approximate cost of a run from scratch is shown.
# Prerequisites: .venv with requirements.txt, `python -m spacy download en_core_web_sm`,
# OPENAI_API_KEY in .env, data/raw/imr.csv (CHHS portal, see DATASHEET.md).
# Optional: .venv-mlx (pip install mlx-lm) for the local fine-tune; SemIf for the local arms.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

step() { echo; echo "=== $*"; }

step "1. Retrieval memory: embed 36,758 decisions (2001-23)                      \$\$ ~\$0.60"
[ -f data/memory/emb.npy ] || $PY -c "from appealio import memory; memory.build()"

step "2. Outcome-blind case files + leak check (test 2024-25, train 2022-23)    \$\$ ~\$3"
[ -f data/processed/test.jsonl ]  || $PY scripts/neutralize.py --years 2024 2025 --n 400 --seed 1 --out data/processed/test.jsonl
[ -f data/processed/train.jsonl ] || $PY scripts/neutralize.py --years 2022 2023 --n 800 --seed 2 --out data/processed/train.jsonl

step "3. Triage arms on 388 test cases (cached in results/triage_preds.jsonl)   \$\$ ~\$2"
$PY scripts/evaluate.py
$PY scripts/calibrate.py                 # Platt map fitted on train (self-retrieval excluded)
$PY scripts/router_analysis.py           # learned router threshold (tau)
$PY scripts/calibration_compare.py       # temperature vs Platt vs isotonic, log-loss (free)

step "4. Threats to validity: lexical probe + strict re-extraction             \$\$ ~\$1"
$PY scripts/leakage_audit.py

step "5. Error analysis, interpretable criteria model, GraphRAG               \$\$ ~\$8"
$PY scripts/error_analysis.py
$PY scripts/interpretable.py
$PY scripts/graphrag_eval.py
$PY scripts/graphrag_canon.py           # canonicalized entities (no new extraction)

step "6. Improvement rounds 1-4 (fit on train, report on test)                 \$\$ ~\$4"
$PY scripts/iterate_triage.py            # round 1: bounded logprobs, statutory-standard prompt
$PY scripts/iterate_round2.py            # round 2: stack LLM + criteria model (free)
$PY scripts/iterate_round3.py            # round 3: the stack on strict files
$PY scripts/iterate_round4.py            # round 4: strict train + strict test

step "7. Letters: Appealio vs one-shot baseline on 120 overturned cases        \$\$ ~\$15"
$PY scripts/eval_letters.py --n 120 --version v2
$PY scripts/eval_letters.py --n 60 --version v3   # argument-first drafting, paired with v2

step "8. Responsible AI audit                                                  \$\$ ~\$6"
$PY scripts/fairness.py
$PY scripts/privacy_eval.py --n 40 --seed0 1000 --out results/privacy_v2_heldout.json
$PY scripts/privacy_eval.py --n 40 --seed0 2000 --out results/privacy_v3_heldout.json
$PY scripts/privacy_compare.py results/privacy_v3_heldout.json && $PY scripts/privacy_compare.py --targeted
$PY scripts/robustness.py --n 25
$PY scripts/multimodal_eval.py
$PY scripts/image_injection_eval.py --n 15
$PY scripts/mcp_eval.py
$PY scripts/stats_extra.py               # four-fifths ratios, letter tests, Holm correction (free)

step "8b. Other model families via OpenRouter (needs OPENROUTER_API_KEY)     \$\$ ~\$18 OpenRouter"
if grep -q OPENROUTER_API_KEY .env 2>/dev/null; then
  $PY scripts/cross_model.py               # triage arms, strict-file check, counterfactual (best non-OpenAI)
  $PY scripts/cross_judge.py               # Claude + Gemini re-judge all 120 letter pairs, both orders
  $PY scripts/stats_extra.py               # re-run Holm with the cross-family tests
else
  echo "no OPENROUTER_API_KEY: skipping cross-family experiments"
fi
$PY scripts/human_rating_kit.py            # blind kit -> results/human_rating/rate.html (free)
# after rating: $PY scripts/human_agreement.py ~/Downloads/answers.json

step "9. Fine-tuning"
$PY scripts/finetune.py || echo "OpenAI fine-tuning unavailable to this org (REPORT §5.5); continuing"
if [ -x .venv-mlx/bin/python ]; then     # local LoRA, ~25 min on an M1 at background priority
  .venv-mlx/bin/python -m mlx_lm lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --train \
    --data data/ft_local --adapter-path data/ft_local/adapters --batch-size 2 --num-layers 8 \
    --grad-checkpoint --iters 700 --learning-rate 1e-4 --mask-prompt --max-seq-length 768 --seed 0
  .venv-mlx/bin/python scripts/finetune_local.py && $PY scripts/finetune_local.py --merge
fi

step "10. Metrics table and figures (free)"
$PY scripts/evaluate.py --arms none      # rebuilds results/triage_metrics.csv from cached predictions
$PY scripts/figures.py
$PY scripts/build_pdf.py                 # REPORT.pdf
echo; echo "done: see REPORT.md / REPORT.pdf"
