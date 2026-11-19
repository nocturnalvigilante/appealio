"""Improvement round 2: combine the deployed LLM decision model with the interpretable
criteria model (results/interpretable.json showed it nearly matches the LLM and is better calibrated).

  stack       logistic regression on [logit(deployed p), logit(criteria-model p)], fitted on train;
              the criteria model's train predictions are 5-fold cross-validated (no in-sample leak)
  stack+harm  the same with the harm-weighted threshold (false negative = 2x false positive) chosen on train
Also re-checks the fairness of each operating point (FNR by sex and age band 65+).
No API calls. Writes results/iteration_round2.json and adds arms to results/iteration_preds.jsonl.
Usage: python scripts/iterate_round2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from appealio.metrics import auc, summarize  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from interpretable import featurize  # noqa: E402
from iterate_triage import logit, rates, threshold  # noqa: E402


def fnr(p, y, m, t):
    k = m & (y == 1)
    return float((p[k] < t).mean()) if k.sum() else float("nan")


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    crit = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(ROOT / "data/interpretable_criteria.jsonl")}
    ytr = np.array([t["overturned"] for t in train], float); yte = np.array([t["overturned"] for t in test], float)
    Xtr = np.array([featurize(crit[t["id"]]) for t in train]); Xte = np.array([featurize(crit[t["id"]]) for t in test])
    lr = LogisticRegression(C=1.0, max_iter=2000)
    c_tr = cross_val_predict(lr, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    c_te = lr.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    cal = json.load(open(ROOT / "data/calibration.json"))
    d_tr = 1 / (1 + np.exp(-(cal["a"] * logit(json.load(open(ROOT / "results/train_router_preds.json"))) + cal["b"])))
    dep = next(r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl")) if r["arm"] == "router_calibrated")
    assert dep["ids"] == [t["id"] for t in test]
    d_te = np.array(dep["p"])
    F = lambda d, c: np.c_[logit(d), logit(c)]
    st = LogisticRegression(C=100).fit(F(d_tr, c_tr), ytr)
    s_tr, s_te = st.predict_proba(F(d_tr, c_tr))[:, 1], st.predict_proba(F(d_te, c_te))[:, 1]
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    diff = [auc(yte[i], s_te[i]) - auc(yte[i], d_te[i]) for i in B]
    sex = np.array([t["gender"] for t in test]); old = np.array([t["age"] == "65+" for t in test])
    ops = {}
    for name, p_tr, p_te in [("deployed", d_tr, d_te), ("criteria_model", c_tr, c_te), ("stack", s_tr, s_te)]:
        for rule in ("0.5", "harm"):
            t = .5 if rule == "0.5" else threshold(p_tr, ytr)
            ops[f"{name}@{rule}"] = {**rates(p_te, yte, t),
                                     "fnr_gap_male_minus_female": round(fnr(p_te, yte, sex == "Male", t) - fnr(p_te, yte, sex == "Female", t), 3),
                                     "fnr_gap_65plus_minus_rest": round(fnr(p_te, yte, old, t) - fnr(p_te, yte, ~old, t), 3)}
    out = {"stack_weights": {"deployed_logit": round(float(st.coef_[0][0]), 3), "criteria_logit": round(float(st.coef_[0][1]), 3)},
           "test": {"deployed": summarize(yte, d_te, boot=True), "criteria_model": summarize(yte, c_te, boot=True),
                    "stack": summarize(yte, s_te, boot=True)},
           "stack_auc_diff_vs_deployed": {"mean": round(float(np.mean(diff)), 4),
                                          "ci": [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])]},
           "operating_points": ops}
    json.dump(out, open(ROOT / "results/iteration_round2.json", "w"), indent=1)
    P = ROOT / "results/iteration_preds.jsonl"
    cache = {json.loads(l)["arm"]: json.loads(l) for l in open(P)}
    cache["stack:test"] = {"arm": "stack:test", "ids": dep["ids"], "p": s_te.tolist()}
    cache["criteria_model:test"] = {"arm": "criteria_model:test", "ids": dep["ids"], "p": c_te.tolist()}
    with P.open("w") as f:
        for r in cache.values():
            f.write(json.dumps(r) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
