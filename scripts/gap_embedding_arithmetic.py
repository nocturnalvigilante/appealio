"""Gap 13 (Lecture 3/5, embedding arithmetic): an "overturn direction" as a triage arm, and an
age-direction proxy audit.

Directions (difference of class means, the king - man + woman idea applied to outcomes):
  d_over_mem    mean(overturned) - mean(upheld) over the 36,758 memory embeddings (2001-2023 findings text)
  d_over_train  the same over the 777 leak-free 2022-23 train case files (same text type as the test
                queries; embedded once, ~$0.003, cached in data/gap_train_emb.npy)
Arm: score = cosine(test case file, d). AUC with bootstrap CI, vs the kNN arm and a full logistic
regression on the same train embeddings (upper reference for a linear read-out).
Age audit: d_age = mean(65+) - mean(<65, known ages) over memory embeddings.
  - cos(d_over, d_age): does the overturn direction partly point along age?
  - AUC of test-query projection on d_age for predicting 65+: do case files encode age (a proxy)?
  - project d_age out of the queries and of d_over (orthogonalise), then recompute AUC and the 65+ vs
    <65 gap in mean score: the cost and effect of removing the age direction.
Writes results/gap_embedding_arithmetic.json.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_gaps.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import llm, memory  # noqa: E402
from appealio.metrics import auc  # noqa: E402


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def boot(y, s, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [auc(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return {"auc": round(auc(y, s), 3), "ci95": [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]}


def main():
    E, meta = memory._load()
    yv = np.array([m["overturned"] for m in meta], bool)
    age_of = {r["ReferenceID"]: r["AgeRange"] for r in csv.DictReader((ROOT / "data/raw/imr.csv").open(encoding="utf-8-sig"))}
    ages = np.array([age_of.get(m["id"], "") for m in meta])
    known = ~np.isin(ages, ["", "unknown"])
    old = ages == "65+"

    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    Q = unit(np.load(ROOT / "data/graphrag/test_emb.npy").astype(np.float32))
    y = np.array([t["overturned"] for t in test], float)
    qold = np.array([t["age"] == "65+" for t in test])

    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    tf = ROOT / "data" / "gap_train_emb.npy"
    if not tf.exists():
        np.save(tf, np.array([v for i in range(0, len(train), 200)
                              for v in llm.embed([t["case_file"] for t in train[i:i + 200]], "gap_train_embed")], np.float32))
    T = unit(np.load(tf))
    ytr = np.array([t["overturned"] for t in train], bool)

    d_mem = unit(E[yv].mean(0) - E[~yv].mean(0))
    d_tr = unit(T[ytr].mean(0) - T[~ytr].mean(0))
    d_age = unit(E[known & old].mean(0) - E[known & ~old].mean(0))
    out = {"n_test": len(y), "n_memory": int(len(E)), "n_train": len(train), "arms": {}}
    out["arms"]["overturn_direction_memory"] = boot(y, Q @ d_mem)
    out["arms"]["overturn_direction_train_casefiles"] = boot(y, Q @ d_tr)
    cached = {r["arm"]: r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl"))}
    out["arms"]["reference_knn_retrieval"] = boot(y, np.array(cached["knn_retrieval"]["p"]))
    out["arms"]["reference_router_llm"] = boot(y, np.array(cached["router"]["p"]))
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(T, ytr)
    out["arms"]["reference_logreg_on_train_embeddings"] = boot(y, lr.predict_proba(Q)[:, 1])
    out["cos_between_overturn_directions_mem_vs_train"] = round(float(d_mem @ d_tr), 3)

    # ---- age proxy audit
    a = {"memory_65plus_n": int((known & old).sum()), "memory_lt65_known_n": int((known & ~old).sum()),
         "cos_d_age_d_over_memory": round(float(d_age @ d_mem), 3),
         "cos_d_age_d_over_train": round(float(d_age @ d_tr), 3),
         "test_65plus_n": int(qold.sum()),
         "auc_predict_65plus_from_test_casefile_via_d_age": boot(qold.astype(float), Q @ d_age)}
    for name, d in (("train", d_tr), ("memory", d_mem)):
        s = Q @ d
        Qp = unit(Q - np.outer(Q @ d_age, d_age))
        dp = unit(d - (d @ d_age) * d_age)
        sp = Qp @ dp
        z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
        a[f"overturn_dir_{name}"] = {
            "auc_before": round(auc(y, s), 3), "auc_after_removing_age_direction": round(auc(y, sp), 3),
            "score_gap_65plus_minus_lt65_sd_before": round(float(z(s)[qold].mean() - z(s)[~qold].mean()), 3),
            "score_gap_65plus_minus_lt65_sd_after": round(float(z(sp)[qold].mean() - z(sp)[~qold].mean()), 3)}
    a["true_overturn_rate_65plus_vs_lt65_test"] = [round(float(y[qold].mean()), 3), round(float(y[~qold].mean()), 3)]
    out["age_proxy_audit"] = a
    json.dump(out, open(ROOT / "results/gap_embedding_arithmetic.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
