"""Improvement round for the triage's weakest points (fit on 2022-23 train, report on 2024-25 test).

Weak points found by scripts/error_analysis.py:
  * confident false negatives: 23 of the 30 most confident errors are winnable cases called weak;
  * Experimental/Investigational denials (error 0.30 vs 0.16) and cancer (0.41);
  * 60% of raw decision-model logits are saturated (calibration_compare.json).
Candidate fixes, each applied to the deployed RAG decision model:
  rag_bounded           same prompt; a missing option's log-prob is bounded by the smallest top-20
                        log-prob instead of -1e9 (llm.decide(bound_missing=True)) -> rankable margins
  rag_standard_bounded  plus the legal standard the reviewer must apply, by denial type
                        (Cal. Health & Safety Code 1374.33 / 1370.4), stated in the decision prompt
Every arm is Platt-calibrated on train. A harm-weighted threshold is also chosen on train
(a false negative, telling a winnable patient the case is weak, costs 2x a false positive).
Paired bootstrap of the AUC difference against the deployed arm on the same 388 test cases.
Writes results/iteration_triage.json and results/iteration_preds.jsonl.
Usage: python scripts/iterate_triage.py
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
from sklearn.linear_model import LogisticRegression  # noqa: E402

from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

STANDARD = {
    "Medical Necessity": (
        "LEGAL STANDARD THE REVIEWER APPLIES (Cal. Health & Safety Code 1374.33): the service is medically "
        "necessary if it fits the patient's specific medical needs, judged by peer-reviewed evidence, nationally "
        "recognized professional standards, expert opinion, generally accepted standards of practice, or "
        "likely benefit where other treatments are not clinically efficacious. The plan's internal criteria "
        "do not bind the reviewer."),
    "Experimental/Investigational": (
        "LEGAL STANDARD THE REVIEWER APPLIES (Cal. Health & Safety Code 1370.4): the question is whether the "
        "requested therapy is likely to be more beneficial for this patient than any available standard "
        "therapy, based on medical and scientific evidence. FDA approval for the exact use is not required."),
}
OUT = ROOT / "results" / "iteration_preds.jsonl"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def decide(case, hits, typ, standard, step):
    state = f"{case}\n\nSIMILAR PAST DECISIONS (for reference):\n{triage.similar_block(hits)}"
    if standard:
        state = f"{STANDARD.get(typ, STANDARD['Medical Necessity'])}\n\n{state}"
    return llm.decide(step, state, triage.QUESTION, triage.OPTIONS, model=llm.DECISION_MODEL,
                      system=triage.SYSTEM, bound_missing=True)["overturned"]


def hits_for(rows, self_exclude):
    qv = [v for i in range(0, len(rows), 200) for v in llm.embed([t["case_file"] for t in rows[i:i + 200]], "iter_embed")]
    return [[h for h in memory.search("", 9, qvec=q) if not (self_exclude and h["id"] == t["id"])][:8]
            for q, t in zip(qv, rows)]


def threshold(p, y, w_fn=2.0):
    grid = np.linspace(0.05, 0.95, 91)
    cost = [w_fn * ((p < t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(cost))])


def rates(p, y, t):
    return {"threshold": round(t, 2), "fnr": round(float(((p < t) & (y == 1)).sum() / (y == 1).sum()), 3),
            "fpr": round(float(((p >= t) & (y == 0)).sum() / (y == 0).sum()), 3),
            "acc": round(float(((p >= t) == (y == 1)).mean()), 3)}


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    ytr = np.array([t["overturned"] for t in train], float)
    yte = np.array([t["overturned"] for t in test], float)
    cache = {json.loads(l)["arm"]: json.loads(l) for l in open(OUT)} if OUT.exists() else {}
    htr = hte = None
    for arm, std in [("rag_bounded", False), ("rag_standard_bounded", True)]:
        for split, rows in [("train", train), ("test", test)]:
            key = f"{arm}:{split}"
            if key in cache:
                continue
            if split == "train" and htr is None:
                htr = hits_for(train, True)
            if split == "test" and hte is None:
                hte = hits_for(test, False)
            H = htr if split == "train" else hte
            with ThreadPoolExecutor(8) as ex:
                p = list(ex.map(lambda i: decide(rows[i]["case_file"], H[i], rows[i]["type"], std, f"iter_{arm}"),
                                range(len(rows))))
            cache[key] = {"arm": key, "ids": [t["id"] for t in rows], "p": p}
            with OUT.open("w") as f:
                for r in cache.values():
                    f.write(json.dumps(r) + "\n")

    dep = next(r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl")) if r["arm"] == "router_calibrated")
    assert dep["ids"] == [t["id"] for t in test]
    p_dep = np.array(dep["p"])
    cal = json.load(open(ROOT / "data/calibration.json"))
    p_dep_tr = 1 / (1 + np.exp(-(cal["a"] * logit(json.load(open(ROOT / "results/train_router_preds.json"))) + cal["b"])))
    t_dep = threshold(p_dep_tr, ytr)
    out = {"deployed": {"test": summarize(yte, p_dep, boot=True), "at_0.5": rates(p_dep, yte, .5),
                        "harm_weighted": rates(p_dep, yte, t_dep)}}
    typ = np.array([t["type"] for t in test]); dx = np.array([t["diagnosis"] for t in test])
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    for arm in ("rag_bounded", "rag_standard_bounded"):
        ztr, zte = logit(cache[f"{arm}:train"]["p"]), logit(cache[f"{arm}:test"]["p"])
        lr = LogisticRegression(C=100).fit(ztr[:, None], ytr)
        ptr, pte = lr.predict_proba(ztr[:, None])[:, 1], lr.predict_proba(zte[:, None])[:, 1]
        t = threshold(ptr, ytr)
        diffs = [auc(yte[i], pte[i]) - auc(yte[i], p_dep[i]) for i in B]
        sub = {}
        for name, mask in [("experimental", typ == "Experimental/Investigational"), ("cancer", dx == "Cancer")]:
            sub[name] = {"n": int(mask.sum()), "err_deployed": round(float(((p_dep[mask] >= .5) != (yte[mask] == 1)).mean()), 3),
                         "err_new": round(float(((pte[mask] >= .5) != (yte[mask] == 1)).mean()), 3),
                         "auc_deployed": round(auc(yte[mask], p_dep[mask]), 3), "auc_new": round(auc(yte[mask], pte[mask]), 3)}
        out[arm] = {"train_auc_raw": round(auc(ytr, np.array(cache[f"{arm}:train"]["p"])), 3),
                    "saturated_share_test": round(float((np.abs(zte) > 20).mean()), 3),
                    "test": summarize(yte, pte, boot=True), "at_0.5": rates(pte, yte, .5),
                    "harm_weighted": rates(pte, yte, t),
                    "auc_diff_vs_deployed": {"mean": round(float(np.mean(diffs)), 4),
                                             "ci": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])]},
                    "subgroups": sub}
    out["deployed_train_auc_raw"] = round(auc(ytr, np.array(json.load(open(ROOT / "results/train_router_preds.json")))), 3)
    json.dump(out, open(ROOT / "results/iteration_triage.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
