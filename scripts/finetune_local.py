"""Local fine-tuning arm (on-device, no API): LoRA on Qwen2.5-0.5B-Instruct (4-bit, MLX).

Why local: OpenAI restricted self-serve fine-tuning (no new jobs for orgs without recent
fine-tuned-model use since 2026-07-02; see REPORT §5.5), so gpt-4.1-mini jobs never started.

Train (same 700 outcome-blind 2022-23 case files and prompt format as scripts/finetune.py):
  .venv-mlx/bin/python -m mlx_lm lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --train \
      --data data/ft_local --adapter-path data/ft_local/adapters --batch-size 8 --iters 264 \
      --learning-rate 1e-4 --mask-prompt --max-seq-length 1024 --seed 0
Score (base model as control, then fine-tuned), from the MLX venv:
  .venv-mlx/bin/python scripts/finetune_local.py
Writes data/ft_local/scores.jsonl; scripts/evaluate.py --arms none then picks the arms up
after `.venv/bin/python scripts/finetune_local.py --merge`.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "ft_local"
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def score():
    import mlx.core as mx
    from mlx_lm import load
    rows = [json.loads(l) for l in open(D / "test_msgs.jsonl")]
    out = {}
    for arm, adapter in [("qwen0.5b_zero_local", None), ("qwen0.5b_finetuned_local", str(D / "adapters"))]:
        model, tok = load(MODEL, adapter_path=adapter)
        a, b = tok.encode("A")[-1], tok.encode("B")[-1]
        t0, p = time.time(), []
        for r in rows:
            ids = tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True))
            logits = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
            la, lb = logits[a].item(), logits[b].item()
            p.append(1 / (1 + pow(2.718281828, lb - la)))  # P(A) renormalized over {A, B}
        out[arm] = {"arm": arm, "ids": [r["id"] for r in rows], "p": p, "secs": round(time.time() - t0, 1)}
        print(arm, "done in", out[arm]["secs"], "s", flush=True)
    with open(D / "scores.jsonl", "w") as f:
        for r in out.values():
            f.write(json.dumps(r) + "\n")


def merge():
    P = ROOT / "results" / "triage_preds.jsonl"
    done = {json.loads(l)["arm"]: json.loads(l) for l in open(P)}
    for l in open(D / "scores.jsonl"):
        r = json.loads(l)
        done[r["arm"]] = r
    with open(P, "w") as f:
        for r in done.values():
            f.write(json.dumps(r) + "\n")
    print("merged into", P)


if __name__ == "__main__":
    merge() if "--merge" in sys.argv else score()
