"""Calibration methods compared (Lecture 2: softmax temperature and cross-entropy).

The decision model's probability is a softmax over the option tokens A/B. Dividing
the logit by a temperature T (T > 1 softens) is exactly softmax-temperature
scaling (Guo et al. 2017). Compared, all fitted on 2022-23 train predictions of the
deployed router and applied to the 2024-25 test predictions (no API calls):
  raw          as emitted
  temperature  sigmoid(logit / T), one parameter, keeps the ranking
  platt        sigmoid(a * logit + b), adds a bias (the deployed choice)
  isotonic     monotone non-parametric map
Writes results/calibration_compare.json.  Usage: python scripts/calibration_compare.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from appealio.metrics import ece, log_loss, summarize  # noqa: E402


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    y_tr = np.array([t["overturned"] for t in train], float)
    z_tr = logit(json.load(open(ROOT / "results/train_router_preds.json")))
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    r = next(p for p in map(json.loads, open(ROOT / "results/triage_preds.jsonl")) if p["arm"] == "router")
    y = np.array([test[i]["overturned"] for i in r["ids"]], float)
    z = logit(r["p"])

    T = minimize_scalar(lambda t: log_loss(y_tr, sig(z_tr / t)), bounds=(0.05, 200), method="bounded").x
    lr = LogisticRegression(C=100).fit(z_tr[:, None], y_tr)
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(z_tr, y_tr)
    methods = {"raw": sig(z), "temperature": sig(z / T), "platt": sig(a * z + b), "isotonic": iso.predict(z)}
    out = {"fit": {"T": round(float(T), 2), "platt_a": round(a, 4), "platt_b": round(b, 3),
                   "share_saturated_logits_train": round(float((np.abs(z_tr) > 20).mean()), 3)}, "test": {}}
    for k, p in methods.items():
        m = summarize(y, p, boot=True)
        m["ece_15bins"] = round(ece(y, p, 15), 3)
        out["test"][k] = m
        print(f"{k:12s}", m)
    print(out["fit"])
    json.dump(out, open(ROOT / "results/calibration_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
