"""Course gap 2.3 / 2.6 (Lecture 2: gradient descent, learning rate, overfitting/validation): a learning-rate sweep
for the local LoRA triage fine-tune (scripts/finetune_local.py: Qwen2.5-0.5B-Instruct-4bit, LoRA r8 on the last
8 blocks, batch 2, prompt-masked, 700 outcome-blind 2022-23 case files).

Sweep: lr in {1e-5, 5e-5, 1e-4 (the deployed value), 3e-4}, 150 iterations each (~0.43 epoch), same seed, batch,
data and LoRA config; validation loss on the 77 held-out 2022-23 cases every 25 steps (val_batches 20 = 40 cases).
After training each adapter is scored on all 77 validation cases and the first 100 2025 test cases: AUC of
P(A) renormalised over {A, B}, as in finetune_local.score.

Run (MLX venv, low priority, one run at a time): nice -n 19 .venv-mlx/bin/python scripts/course_lr_sweep.py
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "ft_local"
SW = D / "lr_sweep"
OUT = ROOT / "results" / "course_lr_sweep.json"
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
LRS = [1e-5, 5e-5, 1e-4, 3e-4]
ITERS, N_TEST = 150, 100
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def train(lr):
    ap = SW / f"lr{lr:g}"
    ap.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--model", MODEL, "--train", "--data", str(D), "--adapter-path",
           str(ap), "--batch-size", "2", "--iters", str(ITERS), "--learning-rate", str(lr), "--mask-prompt",
           "--max-seq-length", "768", "--num-layers", "8", "--seed", "0", "--steps-per-eval", "25",
           "--steps-per-report", "25", "--val-batches", "20", "--save-every", "1000", "--grad-checkpoint"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    log = ANSI.sub("", p.stdout + p.stderr)
    (ap / "train.log").write_text(log)
    val, tr = [], []
    for line in log.splitlines():
        m = re.search(r"Iter (\d+): Val loss ([\d.]+)", line) or re.search(r"^\s*(\d+)\s+val\s+([\d.]+)", line)
        if m:
            val.append([int(m.group(1)), float(m.group(2))])
        m = re.search(r"Iter (\d+): Train loss ([\d.]+)", line) or re.search(r"^\s*(\d+)\s+([\d.]+)\s+[▲▼]", line)
        if m:
            tr.append([int(m.group(1)), float(m.group(2))])
    return {"lr": lr, "val_curve": val, "train_curve": tr, "secs_train": round(time.time() - t0, 1),
            "returncode": p.returncode}


def score(lr):
    import mlx.core as mx
    from mlx_lm import load
    from sklearn.metrics import roc_auc_score
    model, tok = load(MODEL, adapter_path=str(SW / f"lr{lr:g}"))
    a, b = tok.encode("A")[-1], tok.encode("B")[-1]

    def p_a(msgs):
        ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        lg = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = lg - mx.logsumexp(lg)
        return 1 / (1 + pow(2.718281828, lg[b].item() - lg[a].item())), float(mx.exp(lp[a]).item() + mx.exp(lp[b]).item())
    V = [json.loads(l)["messages"] for l in open(D / "valid.jsonl")]
    yv = [m[-1]["content"].strip().startswith("A") for m in V]
    pv = [p_a(m[:-1]) for m in V]
    ty = {json.loads(l)["id"]: json.loads(l)["overturned"] for l in open(ROOT / "data/processed/test.jsonl")}
    T = [json.loads(l) for l in open(D / "test_msgs.jsonl")][:N_TEST]
    pt = [p_a(r["messages"]) for r in T]
    yt = [ty[r["id"]] for r in T]
    return {"valid_auc": round(float(roc_auc_score(yv, [x[0] for x in pv])), 4),
            "test100_auc": round(float(roc_auc_score(yt, [x[0] for x in pt])), 4),
            "test100_mean_pA": round(sum(x[0] for x in pt) / len(pt), 4),
            "test100_pred_overturn_rate_at_0.5": round(sum(x[0] >= 0.5 for x in pt) / len(pt), 4),
            "test100_mass_AB": round(sum(x[1] for x in pt) / len(pt), 4)}


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {"runs": {}}
    res.update({"model": MODEL, "iters": ITERS, "batch": 2, "lora": "r8, scale 20, last 8 blocks", "n_valid": 77,
                "n_test_scored": N_TEST})
    for lr in LRS:
        k = f"{lr:g}"
        if k in res["runs"] and "valid_auc" in res["runs"][k]:
            continue
        r = train(lr)
        print(json.dumps(r), flush=True)
        r.update(score(lr))
        print(json.dumps(r), flush=True)
        res["runs"][k] = r
        OUT.write_text(json.dumps(res, indent=1))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
