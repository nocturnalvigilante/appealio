"""Improvement round 3: does the round-2 stack survive the leakage audit?

The criteria model's strongest feature ("plan cites missing records") is the documentation
phrasing that §5.2 identified as leakage. Re-test on the strict atomic-fact test files
(data/processed/test_strict.jsonl, no statements about documentation or criteria):
  deployed-strict  RAG gpt-4.1-mini on strict files (results/leakage.json) + the deployed Platt map
  criteria-strict  the same 10 criteria extracted from the strict files, scored by the train-fitted model
  stack-strict     the train-fitted round-2 stack applied to both
Writes results/iteration_round3.json.  Usage: python scripts/iterate_round3.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_iteration.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

from appealio import llm  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402
from interpretable import SYS, Criteria, featurize  # noqa: E402
from iterate_triage import logit  # noqa: E402

CACHE = ROOT / "data" / "interpretable_criteria_strict.jsonl"


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    lk = json.load(open(ROOT / "results/leakage.json"))
    ids = lk["ids"]
    strict = {json.loads(l)["id"]: json.loads(l)["strict"] for l in open(ROOT / "data/processed/test_strict.jsonl")}
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    yte = np.array([test[i]["overturned"] for i in ids], float)
    ytr = np.array([t["overturned"] for t in train], float)
    cache = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(CACHE)} if CACHE.exists() else {}
    todo = [i for i in ids if i not in cache]
    with ThreadPoolExecutor(10) as ex, CACHE.open("a") as f:
        for i, c in ex.map(lambda i: (i, llm.parse("interp_extract_strict", SYS, strict[i], Criteria,
                                                   model=llm.CHEAP_MODEL, effort="low").model_dump()), todo):
            cache[i] = c
            f.write(json.dumps({"id": i, "c": c}) + "\n")
    crit = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(ROOT / "data/interpretable_criteria.jsonl")}
    Xtr = np.array([featurize(crit[t["id"]]) for t in train])
    Xs = np.array([featurize(cache[i]) for i in ids])
    lr = LogisticRegression(C=1.0, max_iter=2000)
    c_tr = cross_val_predict(lr, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    c_s = lr.fit(Xtr, ytr).predict_proba(Xs)[:, 1]
    cal = json.load(open(ROOT / "data/calibration.json"))
    platt = lambda p: 1 / (1 + np.exp(-(cal["a"] * logit(p) + cal["b"])))
    d_tr = platt(json.load(open(ROOT / "results/train_router_preds.json")))
    d_s = platt(lk["strict_preds"]["rag_4.1mini"])
    st = LogisticRegression(C=100).fit(np.c_[logit(d_tr), logit(c_tr)], ytr)
    s_s = st.predict_proba(np.c_[logit(d_s), logit(c_s)])[:, 1]
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    diff = [auc(yte[i], s_s[i]) - auc(yte[i], d_s[i]) for i in B]
    prev = {k: {v: round(float(np.mean([cache[i][k] == v for i in ids])), 3) for v in ("yes", "no", "unclear")}
            for k in ("plan_cites_missing_records", "documentation_meets_plan_criteria", "prior_treatments_tried_and_failed")}
    out = {"n": len(ids), "strict": {"deployed": summarize(yte, d_s, boot=True), "criteria_model": summarize(yte, c_s, boot=True),
                                     "stack": summarize(yte, s_s, boot=True)},
           "stack_auc_diff_vs_deployed_strict": {"mean": round(float(np.mean(diff)), 4),
                                                 "ci": [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])]},
           "criterion_prevalence_strict": prev}
    json.dump(out, open(ROOT / "results/iteration_round3.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
