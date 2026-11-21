"""Gap 5b (Lecture 4b): drift monitoring. Applies the rule in appealio/monitor.py to the deployed
(Platt-calibrated router) triage on yearly windows of new labels, as if deployed at the end of 2023:

  window 2024   labels arrive -> check the rule
  window 2025   check the rule with the 2022-23 calibration; then with a calibration refitted on the
                2024 window (the rule's remedy) to show whether recalibration fixes it
Also checks logs/feedback.jsonl (the app's contest form) if it has reported outcomes.
$0 (cached predictions). Writes results/gap_drift.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from appealio import monitor  # noqa: E402


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def main():
    test = {t["id"]: t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl"))}
    preds = {r["arm"]: r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl"))}
    raw, cal = preds["router"], preds["router_calibrated"]
    assert raw["ids"] == cal["ids"]
    yr = np.array([test[i]["year"] for i in raw["ids"]])
    y = np.array([test[i]["overturned"] for i in raw["ids"]], float)
    z, pc = logit(raw["p"]), np.array(cal["p"])
    out = {"rule": {"MIN_N": monitor.MIN_N, "ECE_MAX": monitor.ECE_MAX, "CITL_MAX": monitor.CITL_MAX,
                    "AUC_MIN": monitor.AUC_MIN, "source": "appealio/monitor.py"},
           "windows": {}}
    for w in (2024, 2025):
        out["windows"][f"{w}_deployed_calibration_2022_23"] = monitor.check(y[yr == w], pc[yr == w])
    # remedy: refit Platt on the 2024 window, apply to 2025
    lr = LogisticRegression(C=100).fit(z[yr == 2024][:, None], y[yr == 2024])
    p25 = lr.predict_proba(z[yr == 2025][:, None])[:, 1]
    out["windows"]["2025_recalibrated_on_2024"] = monitor.check(y[yr == 2025], p25)
    out["recalibration_2024"] = {"a": round(float(lr.coef_[0][0]), 4), "b": round(float(lr.intercept_[0]), 3)}
    # small-window sensitivity: half-year-sized random windows of 100 from 2025
    rng = np.random.default_rng(0)
    idx25 = np.where(yr == 2025)[0]
    trig = [monitor.check(y[i], pc[i])["action"] != "OK" for i in (rng.choice(idx25, 100, replace=False) for _ in range(500))]
    out["2025_trigger_rate_random_windows_of_100"] = round(float(np.mean(trig)), 3)
    idx24 = np.where(yr == 2024)[0]
    trig24 = [monitor.check(y[i], pc[i])["action"] != "OK" for i in (rng.choice(idx24, 100, replace=False) for _ in range(500))]
    out["2024_trigger_rate_random_windows_of_100"] = round(float(np.mean(trig24)), 3)
    fb = ROOT / "logs" / "feedback.jsonl"
    rows = [json.loads(l) for l in fb.open()] if fb.exists() else []
    lab = [r for r in rows if r.get("reported_outcome") in ("overturned", "upheld")]
    out["feedback_log"] = {"rows": len(rows), "with_reported_outcome": len(lab),
                           "check": monitor.check([r["reported_outcome"] == "overturned" for r in lab],
                                                  [r["p_overturn"] for r in lab]) if lab else None}
    json.dump(out, open(ROOT / "results/gap_drift.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
