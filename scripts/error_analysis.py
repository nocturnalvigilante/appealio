"""Error analysis of the deployed triage (router + Platt) on the 2024-25 test set.

1. Error rates by denial type, treatment category, diagnosis category (groups n >= 15).
2. The 30 most confident errors are read by gpt-5-mini next to the reviewer's findings
   (which the triage never saw) and assigned one primary cause, to see *why* it fails.
Writes results/error_analysis.json.  Usage: python scripts/error_analysis.py
"""
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_errors.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm  # noqa: E402
from appealio.metrics import summarize  # noqa: E402

CAUSES = Literal["case_file_missing_decisive_fact", "reviewer_weighed_same_facts_differently",
                 "guideline_or_criteria_nuance", "plan_procedural_or_coverage_issue",
                 "model_misread_case_file", "label_or_data_error"]


class Cause(BaseModel):
    cause: CAUSES
    decisive_point: str = Field(description="one sentence: what decided the case, per the reviewer's findings")
    in_case_file: bool = Field(description="was that decisive point stated in the case file the model saw?")


SYS = ("A model predicted the outcome of an Independent Medical Review from the CASE FILE only and got it wrong. "
       "Using the REVIEWER'S FINDINGS (which the model never saw), identify the primary cause of the error.")


def main():
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    r = next(p for p in map(json.loads, open(ROOT / "results/triage_preds.jsonl")) if p["arm"] == "router_calibrated")
    rows = [test[i] for i in r["ids"]]
    p = np.array(r["p"])
    y = np.array([t["overturned"] for t in rows], float)
    wrong = (p >= .5) != (y == 1)
    out = {"overall": {"n": len(y), "error_rate": round(float(wrong.mean()), 3),
                       "false_negatives": int(((p < .5) & (y == 1)).sum()),
                       "false_positives": int(((p >= .5) & (y == 0)).sum())}, "by": {}}
    for attr in ("type", "treatment", "diagnosis"):
        g = np.array([t[attr] for t in rows])
        out["by"][attr] = sorted([{"group": k, "n": int((g == k).sum()), "base_rate": round(float(y[g == k].mean()), 3),
                                   "error_rate": round(float(wrong[g == k].mean()), 3),
                                   **{m: summarize(y[g == k], p[g == k])[m] for m in ("auc", "ece")}}
                                  for k in set(g) if (g == k).sum() >= 15], key=lambda d: -d["error_rate"])
    conf = np.abs(p - .5)
    idx = [i for i in np.argsort(-conf) if wrong[i]][:30]

    def explain(i):
        t = rows[i]
        c = llm.parse("err_cause", SYS, f"PREDICTED: {'overturned' if p[i] >= .5 else 'upheld'} (p={p[i]:.2f})\n"
                      f"ACTUAL: {'overturned' if y[i] else 'upheld'}\n\nCASE FILE:\n{t['case_file']}\n\n"
                      f"REVIEWER'S FINDINGS:\n{t['findings'][:4000]}", Cause, model=llm.CHEAP_MODEL, effort="low")
        return {"id": t["id"], "type": t["type"], "treatment": t["treatment"], "p": round(float(p[i]), 3),
                "actual": "overturned" if y[i] else "upheld", **c.model_dump()}
    with ThreadPoolExecutor(8) as ex:
        E = list(ex.map(explain, idx))
    out["confident_errors"] = {"n": len(E), "cause_counts": dict(Counter(e["cause"] for e in E)),
                               "decisive_point_in_case_file": sum(e["in_case_file"] for e in E),
                               "direction": dict(Counter(e["actual"] for e in E)), "rows": E}
    json.dump(out, open(ROOT / "results/error_analysis.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "confident_errors"}, indent=1))
    print(json.dumps({k: v for k, v in out["confident_errors"].items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
