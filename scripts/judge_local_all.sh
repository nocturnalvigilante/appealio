#!/bin/bash
# Runs every local judge in turn at low priority (nice 19): download -> judge -> delete the model (disk ~95% full).
# Compute budget (Apple M1, ~30 s per 3B pairwise call) forces a reduced pair set for later judges; see JUDGE_LOCAL.md.
# Usage: bash scripts/judge_local_all.sh   (logs to logs/judge_local.log)
cd "$(dirname "$0")/.."
PY=.venv-mlx/bin/python
LOG=logs/judge_local.log
FULL="twins omission truespec:true~false truespec:false~base"
SMALL="twins truespec:true~false"
run() {  # model, pairs, extra tasks
  m=$1; pairs=$2; extra=$3
  free=$(df -m ~ | tail -1 | awk '{print $4}')
  if [ ! -d ~/.cache/huggingface/hub/models--${m//\//--}/snapshots ] && [ "$free" -lt 4500 ]; then
    echo "SKIP $m: only ${free}MB free" | tee -a $LOG; return; fi
  echo "=== $m $(date)" | tee -a $LOG
  nice -n 19 .venv-mlx/bin/hf download "$m" >> $LOG 2>&1 || { echo "DOWNLOAD FAIL $m" | tee -a $LOG; return; }
  nice -n 19 $PY scripts/judge_local_run.py --model "$m" --tasks verify generic $extra --pairs $pairs >> $LOG 2>&1 || echo "RUN FAIL $m" | tee -a $LOG
  nice -n 19 $PY scripts/judge_local_run.py --model "$m" --tasks casefile --casefile-ties-only --pairs $pairs >> $LOG 2>&1 || echo "RUN FAIL casefile $m" | tee -a $LOG
  [ "$m" != mlx-community/Qwen2.5-0.5B-Instruct-4bit ] && rm -rf ~/.cache/huggingface/hub/models--${m//\//--}  # keep the pre-existing 0.5B
  echo "=== done $m $(date)" | tee -a $LOG
}
# 3B judges were started first but the machine was swapping hard (30 GB swap in use by other apps); see JUDGE_LOCAL.md.
run mlx-community/Qwen2.5-1.5B-Instruct-4bit "$FULL" ppl
run mlx-community/Llama-3.2-1B-Instruct-4bit "$SMALL" ""
run mlx-community/Qwen2.5-0.5B-Instruct-4bit "$SMALL" ""
echo ALL_DONE | tee -a $LOG
