"""Gap 6, part 2 (Lecture 8): logit masking where we DO see the full logits (local Qwen2.5-0.5B, MLX).

The OpenAI run (scripts/gap_constrained.py) showed that logit_bias changes the sampled token but not
the reported top_logprobs, so masking could not be measured through that API. Locally we read all
logits, so the three decoders can be compared on the same forward pass:
  free        greedy next token over the full vocabulary: how often is it not a valid option letter?
  top20       the API's view: P from the top-20 log-probs, missing letter floored at -1e9 (saturates)
  masked      logits masked to {A, B} and renormalised (constrained decoding): always valid, never floored
Data: data/ft_local/test_msgs.jsonl (the 388 test case files in the decision prompt), first N.
Run: taskpolicy -b nice -n 19 .venv-mlx/bin/python scripts/gap_constrained_local.py --n 150
Writes results/gap_constrained_local.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm import load
    model, tok = load(MODEL)
    A, B = tok.encode("A")[-1], tok.encode("B")[-1]
    rows = [json.loads(l) for l in open(ROOT / "data/ft_local/test_msgs.jsonl")][:a.n]
    test = {t["id"]: t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl"))}
    y, free_valid, free_tok, p_top, p_mask, t0 = [], [], [], [], [], time.time()
    for r in rows:
        ids = tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True))
        lg = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = np.array(lg - mx.logsumexp(lg))
        g = int(lp.argmax())
        free_valid.append(g in (A, B))
        free_tok.append(tok.decode([g]))
        top = set(np.argsort(-lp)[:20].tolist())
        la = lp[A] if A in top else -1e9
        lb = lp[B] if B in top else -1e9
        m = max(la, lb)
        p_top.append(float(np.exp(la - m) / (np.exp(la - m) + np.exp(lb - m))))
        p_mask.append(float(1 / (1 + np.exp(lp[B] - lp[A]))))
        y.append(float(test[r["id"]]["overturned"]))
    y, p_top, p_mask = map(np.array, (y, p_top, p_mask))
    from collections import Counter
    out = {"model": MODEL, "n": len(y), "secs": round(time.time() - t0, 1),
           "free_greedy_valid_option_rate": round(float(np.mean(free_valid)), 3),
           "free_greedy_top_invalid_tokens": Counter(t for t, v in zip(free_tok, free_valid) if not v).most_common(5),
           "top20_floored_share": round(float(((p_top == 0) | (p_top == 1)).mean()), 3),
           "masked_floored_share": round(float(((p_mask == 0) | (p_mask == 1)).mean()), 3),
           "auc_top20": round(auc(y, p_top), 3), "auc_masked": round(auc(y, p_mask), 3),
           "note": "Qwen-0.5B is a weak triage model (AUC near chance in REPORT); the point is validity and "
                   "saturation of the decoder, not accuracy."}
    json.dump(out, open(ROOT / "results/gap_constrained_local.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
