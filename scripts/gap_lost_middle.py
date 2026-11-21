"""Gap 10 (Lecture 4a): lost in the middle. Does the position of the most relevant retrieved case
in the RAG context change the triage?

Context: 9 retrieved past decisions (more than the deployed 5, so a real "middle" exists).
The most similar case (top-1 by cosine) is put first, in the middle (position 5 of 9) or last; the
other 8 keep their similarity order. Same cases, same prompt, only the order changes.
Metrics per ordering: AUC (bootstrap CI), and "follow rate": how strongly the prediction tracks the
top-1 case's outcome (AUC of p for predicting the top-1 case's outcome). If the model loses the
middle, follow-rate drops when the best case is in the middle.
Uses llm.decide(constrain=True) (gap 6) so probabilities are not saturated.
Subset: first N leak-free test cases (default 120 -> 360 gpt-4.1-mini calls, ~$0.35).
Writes results/gap_lost_middle.json.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_gaps.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

K = 9
CACHE = ROOT / "results" / "gap_lost_middle_preds.jsonl"


def order(hits, where):
    best, rest = hits[0], hits[1:K]
    pos = {"first": 0, "middle": K // 2, "last": K - 1}[where]
    return rest[:pos] + [best] + rest[pos:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]][:a.n]
    E = np.load(ROOT / "data/graphrag/test_emb.npy")[:a.n]
    hits = [memory.search("", K, qvec=q) for q in E]
    done = {}
    if CACHE.exists():
        for l in CACHE.open():
            r = json.loads(l)
            done[(r["id"], r["where"])] = r["p"]
    jobs = [(i, w) for w in ("first", "middle", "last") for i in range(len(test)) if (test[i]["id"], w) not in done]

    def one(job):
        i, w = job
        h = order(hits[i], w)
        state = (f"{test[i]['case_file']}\n\nSIMILAR PAST DECISIONS (for reference):\n"
                 f"{triage.similar_block(h, n=K)}")
        p = llm.decide("gap_lost_middle", state, triage.QUESTION, triage.OPTIONS, system=triage.SYSTEM,
                       constrain=True)["overturned"]
        return {"id": test[i]["id"], "where": w, "p": p}
    with ThreadPoolExecutor(8) as ex, CACHE.open("a") as f:
        for r in ex.map(one, jobs):
            done[(r["id"], r["where"])] = r["p"]
            f.write(json.dumps(r) + "\n")

    y = np.array([t["overturned"] for t in test], float)
    top1 = np.array([h[0]["overturned"] for h in hits], float)
    out = {"n": len(test), "k_context": K, "top1_outcome_auc_vs_truth": round(auc(y, top1), 3), "orderings": {}}
    P = {}
    for w in ("first", "middle", "last"):
        p = np.array([done[(t["id"], w)] for t in test])
        P[w] = p
        m = summarize(y, p, boot=True)
        m["follow_top1_auc"] = round(auc(top1, p), 3)
        m["mean_p_when_top1_overturned_minus_upheld"] = round(float(p[top1 == 1].mean() - p[top1 == 0].mean()), 3)
        out["orderings"][w] = m
    rng = np.random.default_rng(0)
    for w in ("middle", "last"):
        d = [auc(y[i], P[w][i]) - auc(y[i], P["first"][i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
        out[f"auc_{w}_minus_first"] = {"mean": round(float(np.mean(d)), 4),
                                       "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]}
        out[f"mean_abs_dp_{w}_vs_first"] = round(float(np.abs(P[w] - P["first"]).mean()), 4)
    lf = Path(os.environ["APPEALIO_LOG"])
    out["usd"] = round(sum(json.loads(l)["usd"] for l in lf.open() if json.loads(l)["step"] == "gap_lost_middle"), 4)
    json.dump(out, open(ROOT / "results/gap_lost_middle.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
