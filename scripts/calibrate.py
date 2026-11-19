"""Calibrate the agent's triage probability (Platt scaling on the logit).

The decision model's raw log-probabilities are over-confident (ECE ~0.19). The
app shows patients a percentage, so it must mean what it says. Fit on the
2022-2023 training cases, evaluate on the 2024-2025 test predictions.

Usage: python scripts/calibrate.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_triage.jsonl"))
sys.path.insert(0, str(ROOT))
from sklearn.linear_model import LogisticRegression  # noqa: E402

from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import summarize  # noqa: E402

CAL = ROOT / "data" / "calibration.json"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def main():
    train = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    train = [t for t in train if not t["leak"]]
    cache = ROOT / "results/train_router_preds.json"
    if cache.exists():
        p_tr = json.load(cache.open())
    else:
        qv = [v for i in range(0, len(train), 200) for v in llm.embed([t["case_file"] for t in train[i:i + 200]], "cal_embed")]
        # train cases are inside the 2001-2023 memory: drop each case's own record (no self-retrieval)
        hits = [[h for h in memory.search("", 9, qvec=q) if h["id"] != t["id"]][:8] for q, t in zip(qv, train)]
        with ThreadPoolExecutor(8) as ex:
            p_tr = list(ex.map(lambda i: triage.routed(train[i]["case_file"], hits[i])[0], range(len(train))))
        json.dump(p_tr, cache.open("w"))
    y_tr = np.array([t["overturned"] for t in train], float)
    lr = LogisticRegression(C=100).fit(logit(p_tr)[:, None], y_tr)
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    json.dump({"a": a, "b": b, "fit_on": "train 2022-2023, router"}, CAL.open("w"))

    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    preds = [json.loads(l) for l in open(ROOT / "results/triage_preds.jsonl")]
    r = next(p for p in preds if p["arm"] == "router")
    y = np.array([test[i]["overturned"] for i in r["ids"]], float)
    pc = 1 / (1 + np.exp(-(a * logit(r["p"]) + b)))
    print("train", summarize(y_tr, np.array(p_tr)))
    print("router raw       ", summarize(y, np.array(r["p"]), boot=True))
    print("router calibrated", summarize(y, pc, boot=True))
    preds = [p for p in preds if p["arm"] != "router_calibrated"]
    preds.append({"arm": "router_calibrated", "ids": r["ids"], "p": pc.tolist(), "secs": r["secs"]})
    with open(ROOT / "results/triage_preds.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    print("a,b", a, b)


if __name__ == "__main__":
    main()
