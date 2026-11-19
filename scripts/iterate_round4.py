"""Improvement round 4: a leakage-free fit. Round 3 showed the round-2 gain came from documentation
phrasing; here everything is trained AND tested on strict atomic-fact files.

Train side (2022-23, 777 cases): strict re-extraction (same schema and prompt as leakage_audit.py),
the 10 criteria on the strict text, and the RAG decision model on the strict text (self-retrieval
excluded). Fitted on strict train: Platt map for the decision model, criteria logistic model
(5-fold CV predictions for stacking), and the stack. Evaluated on the strict test files.
Writes results/iteration_round4.json.  Usage: python scripts/iterate_round4.py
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

from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402
from interpretable import SYS, Criteria, featurize  # noqa: E402
from iterate_triage import logit, rates, threshold  # noqa: E402
from leakage_audit import STRICT_SYS, Strict, strict_text  # noqa: E402

D = ROOT / "data" / "processed"


def cached(path, keys, fn, workers=10):
    c = {json.loads(l)["id"]: json.loads(l)["v"] for l in open(path)} if path.exists() else {}
    todo = [k for k in keys if k not in c]
    with ThreadPoolExecutor(workers) as ex, path.open("a") as f:
        for k, v in ex.map(lambda k: (k, fn(k)), todo):
            c[k] = v
            f.write(json.dumps({"id": k, "v": v}) + "\n")
    return c


def main():
    train = [t for t in map(json.loads, open(D / "train.jsonl")) if not t["leak"]]
    tr = {t["id"]: t for t in train}
    lk = json.load(open(ROOT / "results/leakage.json"))
    ids = lk["ids"]
    test = {json.loads(l)["id"]: json.loads(l) for l in open(D / "test.jsonl")}
    ytr = np.array([t["overturned"] for t in train], float)
    yte = np.array([test[i]["overturned"] for i in ids], float)
    tids = [t["id"] for t in train]

    s_tr = cached(D / "train_strict_cache.jsonl", tids, lambda i: strict_text(
        llm.parse("strict_extract_train", STRICT_SYS, tr[i]["case_file"], Strict, model=llm.CHEAP_MODEL, effort="low")))
    c_tr = cached(ROOT / "data/interpretable_criteria_strict_train.jsonl", tids, lambda i: llm.parse(
        "interp_extract_strict", SYS, s_tr[i], Criteria, model=llm.CHEAP_MODEL, effort="low").model_dump())
    qv = [v for i in range(0, len(tids), 200) for v in llm.embed([s_tr[k] for k in tids[i:i + 200]], "iter_embed")]
    hits = {k: [h for h in memory.search("", 9, qvec=q) if h["id"] != k][:8] for k, q in zip(tids, qv)}
    d_tr = cached(ROOT / "results/train_strict_rag_preds.jsonl", tids,
                  lambda i: triage.rag(s_tr[i], hits[i], step="iter_strict_rag_train"), workers=8)

    c_te = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(ROOT / "data/interpretable_criteria_strict.jsonl")}
    Xtr = np.array([featurize(c_tr[k]) for k in tids]); Xte = np.array([featurize(c_te[i]) for i in ids])
    lr = LogisticRegression(C=1.0, max_iter=2000)
    cp_tr = cross_val_predict(lr, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    cp_te = lr.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    zd_tr = logit([d_tr[k] for k in tids]); zd_te = logit(lk["strict_preds"]["rag_4.1mini"])
    pl = LogisticRegression(C=100).fit(zd_tr[:, None], ytr)
    dp_tr, dp_te = pl.predict_proba(zd_tr[:, None])[:, 1], pl.predict_proba(zd_te[:, None])[:, 1]
    st = LogisticRegression(C=100).fit(np.c_[logit(dp_tr), logit(cp_tr)], ytr)
    sp_tr = st.predict_proba(np.c_[logit(dp_tr), logit(cp_tr)])[:, 1]
    sp_te = st.predict_proba(np.c_[logit(dp_te), logit(cp_te)])[:, 1]
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    diff = [auc(yte[i], sp_te[i]) - auc(yte[i], dp_te[i]) for i in B]
    out = {"train_strict_auc_raw_decision": round(auc(ytr, np.array([d_tr[k] for k in tids])), 3),
           "strict_test": {"decision_platt_strict": summarize(yte, dp_te, boot=True),
                           "criteria_model_strict": summarize(yte, cp_te, boot=True),
                           "stack_strict": summarize(yte, sp_te, boot=True)},
           "stack_auc_diff_vs_decision": {"mean": round(float(np.mean(diff)), 4),
                                          "ci": [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])]},
           "operating_points": {f"{n}@{r}": rates(pte, yte, .5 if r == "0.5" else threshold(ptr, ytr))
                                for n, ptr, pte in [("decision", dp_tr, dp_te), ("stack", sp_tr, sp_te)]
                                for r in ("0.5", "harm")},
           "criteria_coefficients_strict": sorted([{"feature": f"{k}={v}", "coef": round(float(c), 3)} for (k, v), c in zip(
               [(k, v) for k in Criteria.model_fields for v in ("yes", "no")], lr.coef_[0])], key=lambda d: -abs(d["coef"]))[:8]}
    json.dump(out, open(ROOT / "results/iteration_round4.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
