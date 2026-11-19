"""Explainability (Lecture 4b: "can a simple interpretable rule-based system achieve the same?").

gpt-5-mini extracts 10 human-readable criteria from each outcome-blind case file
(train 2022-23 and test 2024-25). A logistic regression and a depth-3 decision tree
trained on those criteria are compared with the LLM decision model. If they come close,
the criteria and coefficients explain what drives the prediction.
Writes results/interpretable.json.  Usage: python scripts/interpretable.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_interpretable.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402

from appealio import llm  # noqa: E402
from appealio.metrics import summarize  # noqa: E402

YN = Literal["yes", "no", "unclear"]


class Criteria(BaseModel):
    guideline_supports_request: YN
    prior_treatments_tried_and_failed: YN
    fda_approved_for_this_use: YN
    standard_of_care_not_experimental: YN
    documentation_meets_plan_criteria: YN
    treating_specialist_recommends: YN
    less_costly_alternative_available: YN
    serious_or_progressive_condition: YN
    plan_cites_missing_records: YN
    request_matches_patient_diagnosis: YN


SYS = ("Read this outcome-blind case file of a health-plan denial. Answer each criterion strictly from "
       "what the file states; use 'unclear' when it does not say.")
CACHE = ROOT / "data" / "interpretable_criteria.jsonl"


def featurize(c: dict) -> list[float]:
    return [v for k in Criteria.model_fields for v in ((c[k] == "yes") * 1.0, (c[k] == "no") * 1.0)]


def main():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    cache = {json.loads(l)["id"]: json.loads(l)["c"] for l in open(CACHE)} if CACHE.exists() else {}
    todo = [t for t in train + test if t["id"] not in cache]
    ex_ = lambda t: (t["id"], llm.parse("interp_extract", SYS, t["case_file"], Criteria,
                                        model=llm.CHEAP_MODEL, effort="low").model_dump())
    with ThreadPoolExecutor(10) as ex, CACHE.open("a") as f:
        for i, c in ex.map(ex_, todo):
            cache[i] = c
            f.write(json.dumps({"id": i, "c": c}) + "\n")
    Xtr = np.array([featurize(cache[t["id"]]) for t in train]); ytr = np.array([t["overturned"] for t in train], float)
    Xte = np.array([featurize(cache[t["id"]]) for t in test]); yte = np.array([t["overturned"] for t in test], float)
    names = [f"{k}={v}" for k in Criteria.model_fields for v in ("yes", "no")]
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    out = {"n_train": len(train), "n_test": len(test),
           "logistic_on_criteria": summarize(yte, lr.predict_proba(Xte)[:, 1], boot=True),
           "tree_depth3_on_criteria": summarize(yte, tree.predict_proba(Xte)[:, 1], boot=True),
           "coefficients": sorted([{"feature": n, "coef": round(float(c), 3)} for n, c in zip(names, lr.coef_[0])],
                                  key=lambda d: -abs(d["coef"])),
           "tree_rules": export_text(tree, feature_names=names),
           "criterion_prevalence_test": {k: {v: round(float(np.mean([cache[t["id"]][k] == v for t in test])), 3)
                                             for v in ("yes", "no", "unclear")} for k in Criteria.model_fields}}
    json.dump(out, open(ROOT / "results/interpretable.json", "w"), indent=1)
    print("logistic", out["logistic_on_criteria"]); print("tree", out["tree_depth3_on_criteria"])
    for c in out["coefficients"][:8]:
        print(c)
    print(out["tree_rules"])


if __name__ == "__main__":
    main()
