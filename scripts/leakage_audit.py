"""Threat-to-validity audit: is the triage accuracy real, or residual leakage?

The case files are derived from reviewer findings, which select and phrase facts
with the outcome in mind. Two probes:
 (a) lexical probe: TF-IDF + logistic regression trained on 2022-2023 case files.
     High AUC from word counts alone indicates surface artifacts.
 (b) strict re-extraction: rewrite each test case as a fixed schema of atomic
     facts (no narrative, no statements about documentation), then re-score the
     decision models. The drop in AUC estimates how much of the signal was phrasing.

Usage: python scripts/leakage_audit.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_leakage.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import summarize  # noqa: E402

STRICT = ROOT / "data/processed/test_strict.jsonl"


class Strict(BaseModel):
    age_and_sex: str
    diagnosis: str
    requested_service: str = Field(description="generic name of the drug/procedure/service only")
    prior_treatments: list[str] = Field(description="treatments the patient has had, names only")
    clinical_findings: list[str] = Field(description="objective facts: measurements, scores, imaging, symptoms")
    denial_category: str = Field(description="Medical Necessity, Experimental/Investigational, or Urgent Care")


STRICT_SYS = ("Re-extract this case into atomic facts ONLY. Never include statements about what records or "
              "documentation show or lack, whether criteria or guidelines are met, what was tried 'without "
              "success' unless that is an explicit clinical fact, or any evaluative words (appropriate, "
              "adequate, insufficient, failed criteria, supported). If unsure whether a fact is evaluative, drop it.")


def strict_text(s: Strict) -> str:
    return (f"Patient: {s.age_and_sex}. Diagnosis: {s.diagnosis}.\nRequested: {s.requested_service}\n"
            f"Prior treatments: {'; '.join(s.prior_treatments) or 'none listed'}\n"
            f"Clinical findings: {'; '.join(s.clinical_findings) or 'none listed'}\nDenial: {s.denial_category}")


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    load = lambda p: [json.loads(l) for l in open(p)]
    train = [t for t in load(ROOT / "data/processed/train.jsonl") if not t["leak"]]
    test = [t for t in load(ROOT / "data/processed/test.jsonl") if not t["leak"]]
    y = np.array([t["overturned"] for t in test], float)
    out = {}

    # (a) lexical probe
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    Xtr = vec.fit_transform([t["case_file"] for t in train])
    clf = LogisticRegression(max_iter=3000, C=2.0).fit(Xtr, [t["overturned"] for t in train])
    p_lex = clf.predict_proba(vec.transform([t["case_file"] for t in test]))[:, 1]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    out["lexical_probe"] = {**summarize(y, p_lex, boot=True),
                            "top_upheld_terms": names[order[:15]].tolist(),
                            "top_overturned_terms": names[order[-15:]][::-1].tolist()}
    print("lexical", out["lexical_probe"])

    # (b) strict re-extraction + re-score
    if STRICT.exists():
        strict = {r["id"]: r["strict"] for r in load(STRICT)}
    else:
        def ex(t):
            return {"id": t["id"], "strict": strict_text(llm.parse("strict_extract", STRICT_SYS, t["case_file"],
                                                                 Strict, model=llm.CHEAP_MODEL))}
        with ThreadPoolExecutor(12) as pool:
            rows = list(pool.map(ex, test))
        with STRICT.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        strict = {r["id"]: r["strict"] for r in rows}
    st = [strict[t["id"]] for t in test]
    qv = [v for i in range(0, len(st), 200) for v in llm.embed(st[i:i + 200], "strict_embed")]
    hits = [memory.search("", 8, qvec=q) for q in qv]
    lens = np.array([len(s) for s in st])
    from appealio.metrics import auc
    out["strict_length_auc"] = round(max(auc(y, lens), 1 - auc(y, lens)), 3)
    with ThreadPoolExecutor(8) as pool:
        arms = {
            "knn_retrieval": [memory.knn_prob(h) for h in hits],
            "zero_4.1mini": list(pool.map(lambda s: triage.zero_shot(s, step="strict_zero"), st)),
            "rag_4.1mini": list(pool.map(lambda i: triage.rag(st[i], hits[i], step="strict_rag"), range(len(st)))),
            "rag_4.1": list(pool.map(lambda i: triage.rag(st[i], hits[i], model=llm.DECISION_STRONG,
                                                          step="strict_rag_strong"), range(len(st)))),
        }
    arms["lexical_probe_on_strict"] = list(clf.predict_proba(vec.transform(st))[:, 1])
    out["strict"] = {k: summarize(y, np.array(v), boot=True) for k, v in arms.items()}
    for k, v in out["strict"].items():
        print("strict", k, v)
    json.dump({"summary": out, "strict_preds": {k: [float(x) for x in v] for k, v in arms.items()},
               "ids": [t["id"] for t in test]}, (ROOT / "results/leakage.json").open("w"), indent=1)


if __name__ == "__main__":
    main()
