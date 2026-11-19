"""GraphRAG iteration: canonicalize entity strings before building the graph.

v1 graph (scripts/graphrag_eval.py) had 8,235 mostly one-off criterion nodes, so criteria links
rarely recurred. Here every node name is clustered within its type by embedding similarity
(greedy leader clustering, most frequent name first; cosine >= THRESH[type]) using the node
embeddings already computed, so the step costs $0 except the decision-model calls on test.
The graph is rebuilt from the same cached extractions with canonical names; v1 community
reports are reused, with membership mapped through the canonical names.
Writes data/graphrag_canon/, arm "graphrag_canon_4.1mini" in results/triage_preds.jsonl,
and results/graphrag_canon.json (before vs after).  Usage: python scripts/graphrag_canon.py
"""
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_graphrag.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import graphrag, llm, memory, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

SRC, DST = graphrag.DIR, ROOT / "data" / "graphrag_canon"
THRESH = {"treatment": 0.90, "condition": 0.90, "criterion": 0.82, "evidence": 0.85, "denial": 0.85}


def canon_map(G, names, E):
    m = {}
    types = np.array([n.split(":", 1)[0] for n in names])
    for t, th in THRESH.items():
        idx = [i for i in np.argsort([-G.nodes[n]["n"] for n in names]) if types[i] == t]
        leaders, L = [], np.zeros((0, E.shape[1]), np.float32)
        for i in idx:
            if len(leaders):
                s = L @ E[i]
                j = int(np.argmax(s))
                if s[j] >= th:
                    m[names[i]] = names[leaders[j]]
                    continue
            leaders.append(i)
            L = np.vstack([L, E[i]])
            m[names[i]] = names[i]
    return m


def paired(y, p, q, B=2000):
    rng = np.random.default_rng(0)
    d = np.array([auc(y[i], p[i]) - auc(y[i], q[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    return {"diff": round(auc(y, p) - auc(y, q), 4), "lo": round(float(np.percentile(d, 2.5)), 4),
            "hi": round(float(np.percentile(d, 97.5)), 4)}


def main():
    G1, names, E, reps, R, node2comm = graphrag.load()
    m = canon_map(G1, names, E)
    ext = {json.loads(l)["id"]: json.loads(l) for l in open(SRC / "extract_memory.jsonl")}
    _, meta = memory._load()
    y_of = {r["id"]: r["overturned"] for r in meta}
    G = nx.Graph()
    for did, e in ext.items():
        keys = list(dict.fromkeys(m.get(k, k) for k in graphrag.entity_keys(e)))
        o = int(y_of[did])
        for k in keys:
            if k not in G:
                G.add_node(k, type=k.split(":", 1)[0], n=0, over=0)
            G.nodes[k]["n"] += 1
            G.nodes[k]["over"] += o
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if G.has_edge(a, b):
                    G[a][b]["n"] += 1
                    G[a][b]["over"] += o
                else:
                    G.add_edge(a, b, n=1, over=o)
    DST.mkdir(exist_ok=True)
    cn = list(G.nodes)
    pos = {n: i for i, n in enumerate(names)}
    np.save(DST / "node_emb.npy", E[[pos[n] for n in cn]].astype(np.float16))
    (DST / "nodes.json").write_text(json.dumps(cn))
    (DST / "graph.json").write_text(json.dumps(nx.node_link_data(G, edges="edges")))
    comms = json.loads((SRC / "communities.json").read_text())
    for c in comms:
        c["nodes"] = list(dict.fromkeys(m.get(k, k) for k in c["nodes"]))
    (DST / "communities.json").write_text(json.dumps(comms))
    shutil.copy(SRC / "report_emb.npy", DST / "report_emb.npy")

    def recur(H, t):
        ns = [d["n"] for k, d in H.nodes(data=True) if d["type"] == t]
        return {"nodes": len(ns), "share_seen_in_5plus_decisions": round(float(np.mean(np.array(ns) >= 5)), 3)}
    stats = {"before": {t: recur(G1, t) for t in THRESH}, "after": {t: recur(G, t) for t in THRESH},
             "edges_before": G1.number_of_edges(), "edges_after": G.number_of_edges()}
    print(json.dumps(stats, indent=1))

    graphrag.DIR = DST
    graphrag.load.cache_clear()
    test = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")]
    test = [t for t in test if not t["leak"]][:400]
    ids = [t["id"] for t in test]
    y = np.array([t["overturned"] for t in test], float)
    qv = np.load(SRC / "test_emb.npy")
    tx = {json.loads(l)["id"]: json.loads(l) for l in open(SRC / "extract_test.jsonl")}
    cf = DST / "context_test.jsonl"
    ctx = {json.loads(l)["id"]: json.loads(l)["ctx"] for l in open(cf)} if cf.exists() else {}
    todo = [i for i, t in enumerate(test) if t["id"] not in ctx]
    with ThreadPoolExecutor(8) as ex, cf.open("a") as f:
        for i, c in ex.map(lambda i: (i, graphrag.context(tx[ids[i]], qv[i])), todo):
            ctx[ids[i]] = c
            f.write(json.dumps({"id": ids[i], "ctx": c}) + "\n")

    def arm(i):
        state = f"{test[i]['case_file']}\n\nKNOWLEDGE-GRAPH CONTEXT FROM PAST DECISIONS (for reference):\n{ctx[ids[i]]}"
        return llm.decide("eval_graphrag_canon", state, triage.QUESTION, triage.OPTIONS, system=triage.SYSTEM)["overturned"]
    P = ROOT / "results/triage_preds.jsonl"
    done = {json.loads(l)["arm"]: json.loads(l) for l in open(P)}
    if "graphrag_canon_4.1mini" not in done:
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            p = list(ex.map(arm, range(len(test))))
        done["graphrag_canon_4.1mini"] = {"arm": "graphrag_canon_4.1mini", "ids": ids, "p": p,
                                          "secs": round(time.time() - t0, 1)}
        with P.open("w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")
    pc = np.array(done["graphrag_canon_4.1mini"]["p"])
    p1, pr = np.array(done["graphrag_4.1mini"]["p"]), np.array(done["rag_4.1mini"]["p"])
    out = {"graph": stats, "test": {"graphrag_v1": summarize(y, p1, boot=True),
                                    "graphrag_canon": summarize(y, pc, boot=True),
                                    "rag_4.1mini": summarize(y, pr, boot=True)},
           "canon_vs_v1": paired(y, pc, p1), "canon_vs_rag": paired(y, pc, pr),
           "mean_matched_entities": {"v1": round(float(np.mean([c.count(" -> ") for c in
                                     (json.loads(l)["ctx"] for l in open(SRC / "context_test.jsonl"))])), 2),
                                     "canon": round(float(np.mean([c.count(" -> ") for c in ctx.values()])), 2)}}
    json.dump(out, open(ROOT / "results/graphrag_canon.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
