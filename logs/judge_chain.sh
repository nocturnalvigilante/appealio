#!/bin/bash
cd ~/appealio
while pgrep -f "scripts/judge_study.py (judge|make)" >/dev/null; do sleep 30; done
.venv/bin/python scripts/judge_study.py analyze > logs/judge_study_analyze.out 2>&1
echo CHAIN_DONE
