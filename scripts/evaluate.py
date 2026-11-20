"""Experiment 1: predicting IMR outcomes (does the denial get overturned?).

Compares baselines, prompting strategies, RAG, a fine-tuned decision model, a
local SemIf decision model, and the cost-aware router on the held-out
2024-2025 outcome-blind test set. Predictions are cached per arm in
results/triage_preds.jsonl so the script can be re-run incrementally.

Usage: python scripts/evaluate.py [--arms zero rag ...] [--n 400]
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_triage.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import summarize  # noqa: E402

RES = ROOT / "results"
PREDS = RES / "triage_preds.jsonl"
FT = ROOT / "data" / "ft_model.txt"
META = ["Type", "DiagnosisCategory", "TreatmentCategory", "AgeRange", "PatientGender"]


def load(path):
    return [json.loads(l) for l in open(path)]


def metadata_lr(test, use_demo=True):
    """Logistic regression on structured fields, trained on all 2001-2023 decisions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    cols = META if use_demo else META[:3]
    rows = [r for r in csv.DictReader((ROOT / "data/raw/imr.csv").open(encoding="utf-8-sig"))
            if int(r["ReportYear"]) <= memory.LAST_MEMORY_YEAR]
    X = [[r[c] for c in cols] for r in rows]
    y = [r["Determination"].startswith("Overturned") for r in rows]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    clf = LogisticRegression(max_iter=2000).fit(enc.fit_transform(X), y)
    key = {"Type": "type", "DiagnosisCategory": "diagnosis", "TreatmentCategory": "treatment",
           "AgeRange": "age", "PatientGender": "gender"}
    Xt = [[t[key[c]] for c in cols] for t in test]
    return list(clf.predict_proba(enc.transform(Xt))[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()

    test = [t for t in load(ROOT / "data/processed/test.jsonl") if not t["leak"]][:a.n]
    train = [t for t in load(ROOT / "data/processed/train.jsonl") if not t["leak"]]
    print(f"test cases (leak-free): {len(test)}; train: {len(train)}")
    y = np.array([t["overturned"] for t in test], dtype=float)

    # Embed test (and train) case files once; reuse for kNN, RAG and few-shot retrieval.
    qv = np.array([v for i in range(0, len(test), 200)
                   for v in llm.embed([t["case_file"] for t in test[i:i + 200]], "eval_embed")])
    hits = [memory.search("", 8, qvec=q) for q in qv]
    tv = np.array([v for i in range(0, len(train), 200)
                   for v in llm.embed([t["case_file"] for t in train[i:i + 200]], "eval_embed")])
    tv /= np.linalg.norm(tv, axis=1, keepdims=True)

    def shots(i, k=6):
        q = qv[i] / np.linalg.norm(qv[i])
        return [train[j] for j in np.argsort(-(tv @ q))[:k]]

    ft_model = FT.read_text().strip() if FT.exists() else None
    arms = {
        "majority": lambda i: float(np.mean([t["overturned"] for t in train])),
        "knn_retrieval": lambda i: triage.knn(hits[i]),
        "zero_4.1mini": lambda i: triage.zero_shot(test[i]["case_file"], step="eval_zero"),
        "fewshot_4.1mini": lambda i: triage.few_shot(test[i]["case_file"], shots(i)),
        "rag_4.1mini": lambda i: triage.rag(test[i]["case_file"], hits[i], step="eval_rag_mini"),
        "rag_4.1": lambda i: triage.rag(test[i]["case_file"], hits[i], model=llm.DECISION_STRONG,
                                        step="eval_rag_strong"),
        "cot_rag_gpt5mini": lambda i: triage.chain_of_thought(test[i]["case_file"], hits[i]),
        "router": lambda i: triage.routed(test[i]["case_file"], hits[i])[0],
    }
    if ft_model:
        arms["finetuned_4.1mini"] = lambda i: llm.decide(
            "eval_ft", test[i]["case_file"], triage.QUESTION, triage.OPTIONS, model=ft_model,
            system=triage.SYSTEM)["overturned"]

    done = {}
    if PREDS.exists():
        for l in PREDS.open():
            r = json.loads(l)
            done[r["arm"]] = r
    RES.mkdir(exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    lr_len = LogisticRegression().fit([[np.log(len(t["case_file"]))] for t in train],
                                      [t["overturned"] for t in train])
    meta_preds = {"metadata_lr": metadata_lr(test), "metadata_lr_no_demo": metadata_lr(test, False),
                  # spurious-cue control: case-file length alone (see report, threats to validity)
                  "length_only": list(lr_len.predict_proba([[np.log(len(t["case_file"]))] for t in test])[:, 1])}

    for name, fn in list(meta_preds.items()) + list(arms.items()):
        if a.arms and name not in a.arms:
            continue
        if name in done and len(done[name]["p"]) == len(test):
            continue
        t0 = time.time()
        if isinstance(fn, list):
            p = fn
        else:
            with ThreadPoolExecutor(8) as ex:
                p = list(ex.map(fn, range(len(test))))
        rec = {"arm": name, "ids": [t["id"] for t in test], "p": [float(x) for x in p],
               "secs": round(time.time() - t0, 1)}
        done[name] = rec
        print(name, summarize(y, np.array(p)))
        with PREDS.open("w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")

    # Cost per case for each arm, from the call log.
    cost = {}
    logs = [Path(os.environ["APPEALIO_LOG"]), ROOT / "logs" / "eval_graphrag.jsonl",  # GraphRAG arms log separately
            ROOT / "logs" / "eval_cross_model.jsonl"]  # OpenRouter cross-model arms (scripts/cross_model.py)
    for lf in dict.fromkeys(lg for lg in logs if lg.exists()):
        for l in lf.open():
            r = json.loads(l)
            cost[r["step"]] = cost.get(r["step"], 0) + r["usd"]
    step_of = {"zero_4.1mini": ["eval_zero"], "fewshot_4.1mini": ["triage_fewshot"],
               "rag_4.1mini": ["eval_rag_mini"], "rag_4.1": ["eval_rag_strong"],
               "cot_rag_gpt5mini": ["triage_cot"], "finetuned_4.1mini": ["eval_ft"],
               # router arms: per case = one cheap call (+ strong only when escalated: 3/388 for "router",
               # 0 for router_v2); calibration is a free post-processing step. The router's own log steps
               # also include the calibration run on train, so test cost is taken from the identical
               # cheap-model call instead.
               "router": ["eval_rag_mini"], "router_calibrated": ["eval_rag_mini"], "router_v2": ["eval_rag_mini"],
               # GraphRAG arms (scripts/graphrag_eval.py): per-case entity extraction + linking + decision;
               # the one-off graph build is reported separately in results/graphrag.json
               "graphrag_4.1mini": ["graphrag_test_extract", "graphrag_test_link", "graphrag_test_embed",
                                    "eval_graphrag"],
               "graphrag_hybrid_4.1mini": ["graphrag_test_extract", "graphrag_test_link", "graphrag_test_embed",
                                           "eval_graphrag_hybrid"],
               # canonicalized graph (scripts/graphrag_canon.py): same extraction/linking, its own decision step
               "graphrag_canon_4.1mini": ["graphrag_test_extract", "graphrag_test_link", "graphrag_test_embed",
                                          "eval_graphrag_canon"]}
    # cross-model arms (scripts/cross_model.py): one call per case, step "xm_<arm>"
    from cross_model import ARMS as XM_ARMS  # noqa: E402
    step_of.update({arm: [f"xm_{arm}"] for arm in XM_ARMS})
    rows = []
    for name, r in done.items():
        if [t["id"] for t in test] != r["ids"]:
            continue
        m = summarize(y, np.array(r["p"]), boot=True)
        m["usd_per_1k"] = round(1000 * sum(cost.get(s, 0) for s in step_of.get(name, [])) / len(test), 3)
        rows.append({"arm": name, **m})
    rows.sort(key=lambda r: -r["auc"])
    with (RES / "triage_metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
