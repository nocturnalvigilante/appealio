#!/bin/bash
cd /share/data/ranalab/rajhansini/appelio
P=/tmp/claude-1558/-home-nfs-rajhansini/275b75c9-64ea-402f-a382-5bf0b844131e/scratchpad/testenv/bin/python
export APPEALIO_BENCH=data/benchmark_2026
st(){ echo "[$(date +%H:%M)] $1 spent=$($P -c "from appealio import budget as b; print(b.status()['openai']['spent'])")"; }
st resume
$P scripts/grounded_experiments.py gen --system grounded --tag g8c --split test --workers 12 --cfg "$(cat logs/g8c.json)" >> logs/g8c_2026.out 2>&1 &
$P scripts/revise_experiments.py gen --tag rv --draft baseline --set test --workers 12 --cfg "$(cat logs/rv.json)" >> logs/rv_2026.out 2>&1 &
wait; st "g8c+rv"
$P scripts/benchmark_eval.py score --systems baseline g8c rv --split test 2>&1 | tail -3; st "scored"
$P scripts/benchmark_eval.py report --systems baseline g8c rv --split test --ref rv --out results/fresh2026_test.json 2>&1 | tail -40
st done
