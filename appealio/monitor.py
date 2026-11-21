"""Drift monitoring rule for the deployed triage (Lecture 4b: monitor after deployment).

The rule, applied to every window of newly labelled cases (real IMR outcomes as they are published by
DMHC each year, plus outcomes users report through the app's contest/feedback form, logs/feedback.jsonl):

  window      the most recent >= MIN_N labelled cases (a calendar year of DMHC decisions, or feedback rows)
  RECALIBRATE if ECE(calibrated p, outcomes) > ECE_MAX                      (calibration drift)
              or |mean(p) - observed overturn rate| > CITL_MAX              (calibration-in-the-large / base-rate drift)
  REVIEW      if AUC < AUC_MIN                                              (discrimination drift: recalibration
                                                                             cannot fix ranking; rerun the evaluation,
                                                                             consider a new model or prompt)
  action      recalibrate = refit the Platt map (scripts/calibrate.py) on the window, check on the next window

ECE_MAX = 0.10 is the deployed model's test ECE (0.098 on 2024-25) rounded up: anything worse is outside
what was validated. CITL_MAX = 0.08 is ~one-third of the 0.25 swing in yearly overturn rates (2001-2025).
AUC_MIN = 0.80 is below the bootstrap lower bound of the deployed triage (0.866).
"""
import numpy as np

from .metrics import auc, ece

MIN_N = 100
ECE_MAX = 0.10
CITL_MAX = 0.08
AUC_MIN = 0.80


def check(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = {"n": int(len(y)), "ece": round(ece(y, p), 3), "auc": round(auc(y, p), 3),
         "mean_p": round(float(p.mean()), 3), "observed_rate": round(float(y.mean()), 3)}
    m["citl_gap"] = round(m["mean_p"] - m["observed_rate"], 3)
    if len(y) < MIN_N:
        m["action"] = "WAIT (fewer than MIN_N labels)"
        return m
    reasons = []
    if m["ece"] > ECE_MAX:
        reasons.append(f"ECE {m['ece']} > {ECE_MAX}")
    if abs(m["citl_gap"]) > CITL_MAX:
        reasons.append(f"|mean p - rate| {abs(m['citl_gap'])} > {CITL_MAX}")
    action = "RECALIBRATE" if reasons else "OK"
    if m["auc"] < AUC_MIN:
        reasons.append(f"AUC {m['auc']} < {AUC_MIN}")
        action = "REVIEW" if action == "OK" else action + "+REVIEW"
    m["action"], m["reasons"] = action, reasons
    return m
