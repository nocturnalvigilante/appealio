"""Experiment: GraphRAG triage (Lecture 5) vs vector RAG on the 2024-2025 test set.

Builds (or loads) the knowledge graph from past decisions (<= 2023), then scores two arms:
  graphrag_4.1mini         case file + graph context (local subgraph + community reports)
  graphrag_hybrid_4.1mini  case file + vector hits (same as rag_4.1mini) + graph context
Same decision model, QUESTION, OPTIONS and SYSTEM as triage.rag. Appends the arms to
results/triage_preds.jsonl and writes results/graphrag.json.

Usage: python scripts/graphrag_eval.py [--n-build 3000]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_graphrag.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import graphrag, llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

RES = ROOT / "results"
PREDS = RES / "triage_preds.jsonl"
D = graphrag.DIR
BUILD_STEPS = ["graphrag_extract", "graphrag_node_embed", "graphrag_community", "graphrag_report_embed"]
CASE_STEPS = {"graphrag_4.1mini": ["graphrag_test_extract", "graphrag_test_link", "graphrag_test_embed",
                                   "eval_graphrag"],
              "graphrag_hybrid_4.1mini": ["graphrag_test_extract", "graphrag_test_link",
                                          "graphrag_test_embed", "eval_graphrag_hybrid"]}


def load(path):
    return [json.loads(l) for l in open(path)]


def cached_jsonl(path, items, fn, key="id", workers=8):
    done = {r[key]: r for r in load(path)} if path.exists() else {}
    todo = [x for x in items if x[key] not in done]
    if todo:
        with ThreadPoolExecutor(workers) as ex, path.open("a") as f:
            for r in ex.map(fn, todo):
                done[r[key]] = r
                f.write(json.dumps(r) + "\n")
    return done


def paired_auc_diff(y, p, q, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            d.append(auc(y[i], p[i]) - auc(y[i], q[i]))
    d = np.array(d)
    return {"diff": round(auc(y, p) - auc(y, q), 4), "lo": round(float(np.percentile(d, 2.5)), 4),
            "hi": round(float(np.percentile(d, 97.5)), 4),
            "p_two_sided": round(float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-build", type=int, default=3000)
    a = ap.parse_args()
    if not (D / "communities.json").exists():
        graphrag.build(a.n_build)

    test = [t for t in load(ROOT / "data/processed/test.jsonl") if not t["leak"]][:400]
    ids = [t["id"] for t in test]
    y = np.array([t["overturned"] for t in test], dtype=float)
    print("test cases:", len(test))

    # test case-file embeddings (same model/input as evaluate.py -> identical vector hits)
    ef = D / "test_emb.npy"
    if ef.exists() and json.loads((D / "test_emb_ids.json").read_text()) == ids:
        qv = np.load(ef)
    else:
        qv = np.array([v for i in range(0, len(test), 200)
                       for v in llm.embed([t["case_file"] for t in test[i:i + 200]], "graphrag_test_embed")],
                      dtype=np.float32)
        np.save(ef, qv)
        (D / "test_emb_ids.json").write_text(json.dumps(ids))
    hits = [memory.search("", 8, qvec=q) for q in qv]

    # entity extraction of the outcome-blind case files (same extractor, batches of 8)
    tf = D / "extract_test.jsonl"
    ext = {r["id"]: r for r in load(tf)} if tf.exists() else {}
    todo = [t for t in test if t["id"] not in ext]
    chunks = [todo[i:i + 8] for i in range(0, len(todo), 8)]

    def ex_one(ch):
        return [{"id": t["id"], **e} for t, e in
                zip(ch, graphrag.extract([t["case_file"] for t in ch], "graphrag_test_extract"))]

    with ThreadPoolExecutor(8) as ex, tf.open("a") as f:
        for recs in ex.map(ex_one, chunks):
            for r in recs:
                ext[r["id"]] = r
                f.write(json.dumps(r) + "\n")

    # graph context per case (cached; linking embeds the query entities once)
    ctx = cached_jsonl(D / "context_test.jsonl", [{"id": t["id"], "i": i} for i, t in enumerate(test)],
                       lambda x: {"id": x["id"], "ctx": graphrag.context(ext[x["id"]], qv[x["i"]])})
    print("example context:\n", ctx[ids[0]]["ctx"][:3000])

    def g_arm(i):
        state = f"{test[i]['case_file']}\n\nKNOWLEDGE-GRAPH CONTEXT FROM PAST DECISIONS (for reference):\n" \
                f"{ctx[ids[i]]['ctx']}"
        return llm.decide("eval_graphrag", state, triage.QUESTION, triage.OPTIONS,
                          system=triage.SYSTEM)["overturned"]

    def h_arm(i):
        state = (f"{test[i]['case_file']}\n\nSIMILAR PAST DECISIONS (for reference):\n"
                 f"{triage.similar_block(hits[i])}\n\nKNOWLEDGE-GRAPH CONTEXT FROM PAST DECISIONS "
                 f"(for reference):\n{ctx[ids[i]]['ctx']}")
        return llm.decide("eval_graphrag_hybrid", state, triage.QUESTION, triage.OPTIONS,
                          system=triage.SYSTEM)["overturned"]

    done = {}
    for l in PREDS.open():
        r = json.loads(l)
        done[r["arm"]] = r
    for name, fn in [("graphrag_4.1mini", g_arm), ("graphrag_hybrid_4.1mini", h_arm)]:
        if name in done and done[name]["ids"] == ids:
            continue
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            p = list(ex.map(fn, range(len(test))))
        done[name] = {"arm": name, "ids": ids, "p": [float(x) for x in p], "secs": round(time.time() - t0, 1)}
        print(name, summarize(y, np.array(p)))
        with PREDS.open("w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")

    cost = {}
    for l in open(os.environ["APPEALIO_LOG"]):
        r = json.loads(l)
        cost[r["step"]] = cost.get(r["step"], 0) + r["usd"]
    P = {k: np.array(done[k]["p"]) for k in done if done[k]["ids"] == ids}
    out = {"n": len(test), "graph": graphrag.stats(),
           "build_usd": round(sum(cost.get(s, 0) for s in BUILD_STEPS), 4),
           "build_usd_by_step": {s: round(cost.get(s, 0), 4) for s in BUILD_STEPS},
           "total_logged_usd": round(sum(cost.values()), 4),
           "linking": {"mean_matched_entities": round(float(np.mean(
               [c["ctx"].count(" -> ") for c in ctx.values()])), 2)},
           "arms": {}}
    for name in CASE_STEPS:
        m = summarize(y, P[name], boot=True)
        m["usd_per_case"] = round(sum(cost.get(s, 0) for s in CASE_STEPS[name]) / len(test), 6)
        m["vs_rag_4.1mini"] = paired_auc_diff(y, P[name], P["rag_4.1mini"])
        m["vs_zero_4.1mini"] = paired_auc_diff(y, P[name], P["zero_4.1mini"])
        out["arms"][name] = m
    # diagnostics: how well test treatments link to the graph, and the graph statistics alone
    import re
    ns, gp = [], []
    for t in test:
        m = re.search(r"-> treatment:[^(]*\(n=(\d+), overturned (\d+)%", ctx[t["id"]]["ctx"])
        n, r = (int(m[1]), int(m[2]) / 100) if m else (0, 0.53)
        ns.append(n)
        gp.append((r * n + 0.53 * 5) / (n + 5))  # treatment-node overturn rate, shrunk to base rate
    ns = np.array(ns)
    out["diagnostics"] = {
        "treatment_linked_frac": round(float((ns > 0).mean()), 3),
        "treatment_node_n_ge5_frac": round(float((ns >= 5).mean()), 3),
        "treatment_node_median_n": float(np.median(ns)),
        "graph_stat_only_auc": round(auc(y, np.array(gp)), 3),
        "mean_p": {k: round(float(P[k].mean()), 3) for k in ["graphrag_4.1mini", "graphrag_hybrid_4.1mini",
                                                           "rag_4.1mini", "zero_4.1mini"]},
        "base_rate_test": round(float(y.mean()), 3),
        "corr_graphrag_vs_rag": round(float(np.corrcoef(P["graphrag_4.1mini"], P["rag_4.1mini"])[0, 1]), 3),
    }
    out["reference"] ={k: summarize(y, P[k], boot=True) for k in ["rag_4.1mini", "zero_4.1mini", "knn_retrieval"]}
    (RES / "graphrag.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
