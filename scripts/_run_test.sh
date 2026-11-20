#!/bin/bash
# test-split generation chain (PubMed-using jobs run one after another to respect NCBI rate limits)
cd "$(dirname "$0")/.."
PY=".venv/bin/python scripts/grounded_experiments.py"
CFG='{"check_model": "gpt-5"}'
nice -n 15 $PY gen --system grounded --tag g3 --cfg "$CFG" --split test --workers 6 > logs/t_g3.out 2>&1
nice -n 15 $PY gen --system rag --split test --workers 6 > logs/t_rag.out 2>&1
nice -n 15 $PY gen --system v2 --split test --workers 4 > logs/t_v2.out 2>&1
nice -n 15 $PY gen --system v3 --split test --workers 5 > logs/t_v3.out 2>&1
for A in noF noV noB noP; do
  nice -n 15 $PY ablate --tag g3 --abl $A --cfg "$CFG" --split test --workers 6 > logs/t_$A.out 2>&1
done
echo CHAIN_B_DONE
