"""Gap 4 (Lecture 4b): bias mitigation by reweighting / resampling, beyond moving the threshold.

Pre-training imbalance metrics (4b.16) on the training data: class imbalance CI = (n_a - n_d)/(n_a + n_d)
and difference in proportions of labels DPL = q_a - q_d, for age (<65 vs 65+) and sex.

Two models, each trained three ways, then evaluated on the 388 leak-free 2024-25 test cases:
  M1 metadata LR   one-hot (type, diagnosis, treatment, age, sex), trained on all 2001-2023 decisions;
                   the most biased arm (age four-fifths 0.38 in results/stats_extra.json)
  M2 stacked LR    [logit of the deployed router's p (clipped +-20), age one-hot, sex one-hot], trained on
                   the 777 leak-free 2022-23 cases (results/train_router_preds.json); a group-aware
                   recalibration of the deployed LLM triage
Training schemes:
  none        unweighted
  reweigh     Kamiran & Calders reweighing: w(a, y) = P(a) P(y) / P(a, y), a = age group x sex, so the
              label is independent of the protected attributes in the weighted training set
  resample    oversample every (a, y) cell to its expected size P(a) P(y) N (with replacement, seed 0)
Fairness on the test set (same definitions as scripts/stats_extra.py): selection = p >= 0.5;
four-fifths ratio = min/max group selection rate; equal-opportunity ratio = min/max TPR; groups with
n >= 15 (TPR: >= 10 positives). Bootstrap 95% CIs for AUC and both ratios (1000 resamples).
$0 (cached predictions). Writes results/gap_bias_mitigation.json.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
from sys import path  # noqa: E402
path.insert(0, str(ROOT))
from appealio.metrics import auc, ece  # noqa: E402

AGE_GROUPS = ["11 to 20", "21 to 30", "31 to 40", "41 to 50", "51 to 64", "65+"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.clip(np.log(p / (1 - p)), -20, 20)


def kc_weights(a, y):
    a, y = np.asarray(a), np.asarray(y)
    w = np.ones(len(y))
    for g in sorted(set(a)):
        for c in (0, 1):
            m = (a == g) & (y == c)
            if m.any():
                w[m] = (a == g).mean() * (y == c).mean() / m.mean()
    return w


def resample_idx(a, y, seed=0):
    a, y = np.asarray(a), np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = []
    for g in sorted(set(a)):
        for c in (0, 1):
            m = np.where((a == g) & (y == c))[0]
            if len(m):
                n = int(round((a == g).mean() * (y == c).mean() * len(y)))
                idx.extend(rng.choice(m, max(n, 1), replace=True))
    return np.array(idx)


def fair(p, y, age, sex):
    out = {}
    for name, g, groups in [("age", age, AGE_GROUPS), ("sex", sex, ["Female", "Male"])]:
        sel = [float((p[g == k] >= .5).mean()) for k in groups if (g == k).sum() >= 15]
        tpr = [float((p[(g == k) & (y == 1)] >= .5).mean()) for k in groups if ((g == k) & (y == 1)).sum() >= 10]
        out[f"{name}_four_fifths"] = min(sel) / max(sel) if max(sel) else np.nan
        out[f"{name}_equal_opp"] = min(tpr) / max(tpr) if max(tpr) else np.nan
    return out


def evaluate(p, y, age, sex, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    point = {"auc": auc(y, p), "ece": ece(y, p), **fair(p, y, age, sex)}
    boots = {k: [] for k in point}
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        b = {"auc": auc(y[i], p[i]), "ece": ece(y[i], p[i]), **fair(p[i], y[i], age[i], sex[i])}
        for k, v in b.items():
            boots[k].append(v)
    return {k: {"value": round(float(v), 3),
                "ci95": [round(float(x), 3) for x in np.nanpercentile(boots[k], [2.5, 97.5])]} for k, v in point.items()}


def imbalance(age, sex, y):
    out = {}
    for name, adv in [("age_lt65_vs_65plus", np.isin(age, AGE_GROUPS[:-1])), ("sex_female_vs_male", sex == "Female")]:
        dis = (age == "65+") if name.startswith("age") else (sex == "Male")
        na, nd = adv.sum(), dis.sum()
        out[name] = {"CI": round(float((na - nd) / (na + nd)), 3),
                     "DPL": round(float(y[adv].mean() - y[dis].mean()), 3), "n_a": int(na), "n_d": int(nd)}
    return out


def main():
    test = {t["id"]: t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl"))}
    preds = {r["arm"]: r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl"))}
    ids = preds["router"]["ids"]
    T = [test[i] for i in ids]
    y = np.array([t["overturned"] for t in T], float)
    age = np.array([t["age"] for t in T]); sex = np.array([t["gender"] for t in T])
    out = {"n_test": len(y), "models": {}}

    # --- M1: metadata LR on 2001-2023
    rows = [r for r in csv.DictReader((ROOT / "data/raw/imr.csv").open(encoding="utf-8-sig")) if int(r["ReportYear"]) <= 2023]
    cols = ["Type", "DiagnosisCategory", "TreatmentCategory", "AgeRange", "PatientGender"]
    X = [[r[c] for c in cols] for r in rows]
    ytr = np.array([r["Determination"].startswith("Overturned") for r in rows], float)
    atr = np.array([f"{r['AgeRange']}|{r['PatientGender']}" for r in rows])
    out["pretraining_imbalance_2001_2023"] = imbalance(np.array([r["AgeRange"] for r in rows]),
                                                       np.array([r["PatientGender"] for r in rows]), ytr)
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(X)
    Xtr = enc.transform(X)
    Xte = enc.transform([[t["type"], t["diagnosis"], t["treatment"], t["age"], t["gender"]] for t in T])
    m1 = {}
    for scheme in ("none", "reweigh", "resample"):
        if scheme == "resample":
            ix = resample_idx(atr, ytr)
            clf = LogisticRegression(max_iter=2000).fit(Xtr[ix], ytr[ix])
        else:
            w = kc_weights(atr, ytr) if scheme == "reweigh" else None
            clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr, sample_weight=w)
        m1[scheme] = evaluate(clf.predict_proba(Xte)[:, 1], y, age, sex)
        print("M1", scheme, {k: v["value"] for k, v in m1[scheme].items()})
    out["models"]["M1_metadata_lr"] = m1

    # --- M2: stacked recalibration of the deployed router, group-aware, on 2022-23 train
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    ptr = json.load(open(ROOT / "results/train_router_preds.json"))
    assert len(ptr) == len(train)
    y2 = np.array([t["overturned"] for t in train], float)
    out["pretraining_imbalance_train_2022_2023"] = imbalance(np.array([t["age"] for t in train]),
                                                             np.array([t["gender"] for t in train]), y2)
    enc2 = OneHotEncoder(handle_unknown="ignore").fit([[t["age"], t["gender"]] for t in train])

    def feats(rows, p):
        return np.hstack([logit(p)[:, None], enc2.transform([[t["age"], t["gender"]] for t in rows]).toarray()])
    F2, Ft = feats(train, ptr), feats(T, preds["router"]["p"])
    a2 = np.array([f"{t['age']}|{t['gender']}" for t in train])
    m2 = {"deployed_router_calibrated": evaluate(np.array(preds["router_calibrated"]["p"]), y, age, sex)}
    for scheme in ("none", "reweigh", "resample"):
        if scheme == "resample":
            ix = resample_idx(a2, y2)
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(F2[ix], y2[ix])
        else:
            w = kc_weights(a2, y2) if scheme == "reweigh" else None
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(F2, y2, sample_weight=w)
        m2[scheme] = evaluate(clf.predict_proba(Ft)[:, 1], y, age, sex)
        print("M2", scheme, {k: v["value"] for k, v in m2[scheme].items()})
    out["models"]["M2_stacked_router"] = m2
    gt = fair(y, y, age, sex)
    out["ground_truth_ratios_test"] = {k: round(float(v), 3) for k, v in gt.items() if "four_fifths" in k}
    json.dump(out, open(ROOT / "results/gap_bias_mitigation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
