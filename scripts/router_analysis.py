"""Router design: when should the cheap decision model escalate to the strong one?

A fixed probability band (0.35-0.65) almost never fires because raw decision-model
probabilities are saturated. Instead, escalate when the cheap model's confidence
margin |logit p| is below tau. tau is chosen on the 2022-2023 training cases
(self-retrieval excluded) as the escalation fraction that maximizes AUC gain per
dollar; the cost/AUC frontier is reported on the 2024-2025 test set.

Usage: python scripts/router_analysis.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_router.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

FRACS = [0, .05, .1, .15, .2, .3, .4, .5, .75, 1.0]


def margin(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.abs(np.log(p / (1 - p)))


def frontier(pc, ps, y, cost_c, cost_s):
    m = margin(pc)
    out = []
    for f in FRACS:
        k = int(round(f * len(pc)))
        esc = np.zeros(len(pc), bool)
        esc[np.argsort(m)[:k]] = True
        p = np.where(esc, ps, pc)
        out.append({"frac": f, "tau": float(np.sort(m)[k - 1]) if k else 0.0, "auc": round(auc(y, p), 4),
                    "usd_per_1k": round(1000 * (cost_c + f * cost_s), 3)})
    return out


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    cache = ROOT / "results/train_cheap_strong.json"
    if cache.exists():
        tr = json.load(cache.open())
    else:
        qv = [v for i in range(0, len(train), 200) for v in llm.embed([t["case_file"] for t in train[i:i + 200]], "router_embed")]
        hits = [[h for h in memory.search("", 9, qvec=q) if h["id"] != t["id"]][:8] for q, t in zip(qv, train)]
        with ThreadPoolExecutor(8) as ex:
            tr = {"cheap": list(ex.map(lambda i: triage.rag(train[i]["case_file"], hits[i], step="router_cheap"), range(len(train)))),
                  "strong": list(ex.map(lambda i: triage.rag(train[i]["case_file"], hits[i], model=llm.DECISION_STRONG,
                                                             step="router_strong"), range(len(train))))}
        json.dump(tr, cache.open("w"))
    ytr = np.array([t["overturned"] for t in train], float)
    # per-case cost of each model, measured on the test run
    cost = {}
    for l in open(ROOT / "logs/eval_triage.jsonl"):
        r = json.loads(l)
        cost.setdefault(r["step"], []).append(r["usd"])
    cc, cs = np.mean(cost["eval_rag_mini"]), np.mean(cost["eval_rag_strong"])
    ftr = frontier(tr["cheap"], tr["strong"], ytr, cc, cs)
    base = ftr[0]["auc"]
    # choose the smallest escalation fraction that captures >= 80% of the full-escalation AUC gain
    gain = ftr[-1]["auc"] - base
    pick = next((r for r in ftr if gain <= 0 or r["auc"] - base >= .8 * gain), ftr[-1])
    json.dump({"tau": pick["tau"], "frac_train": pick["frac"]}, (ROOT / "data/router.json").open("w"))

    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    P = {json.loads(l)["arm"]: json.loads(l) for l in open(ROOT / "results/triage_preds.jsonl")}
    ids = P["rag_4.1mini"]["ids"]
    y = np.array([test[i]["overturned"] for i in ids], float)
    pc, ps = np.array(P["rag_4.1mini"]["p"]), np.array(P["rag_4.1"]["p"])
    fte = frontier(pc, ps, y, cc, cs)
    esc = margin(pc) < pick["tau"] if pick["tau"] else np.zeros(len(pc), bool)
    p_router = np.where(esc, ps, pc)
    res = {"train_frontier": ftr, "test_frontier": fte, "picked": pick, "test_escalated": int(esc.sum()),
           "test_router_v2": summarize(y, p_router, boot=True),
           "test_router_v2_usd_per_1k": round(1000 * (cc + esc.mean() * cs), 3)}
    print(json.dumps(res, indent=1))
    json.dump(res, (ROOT / "results/router.json").open("w"), indent=1)
    P["router_v2"] = {"arm": "router_v2", "ids": ids, "p": p_router.tolist(), "secs": 0}
    with open(ROOT / "results/triage_preds.jsonl", "w") as f:
        for r in P.values():
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
