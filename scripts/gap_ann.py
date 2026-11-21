"""Gap 12 (Lecture 5, vector DBs / ANN / similarity measures): FAISS HNSW vs exact brute-force search
on the case-memory embeddings, and cosine vs dot product vs L2.

Index: data/memory/emb.npy (36,758 x 1536, unit-normalised, text-embedding-3-small); rebuilt with
memory.build() if missing. Queries: the 388 leak-free test case-file embeddings
(data/graphrag/test_emb.npy, cached, no API).
  exact     numpy brute force (what appealio/memory.py does) and faiss.IndexFlatIP
  HNSW      faiss.IndexHNSWFlat (M=32, inner product), efSearch in {16, 32, 64, 128, 256}
  IVF-PQ    faiss.IndexIVFPQ (nlist 256, 64 sub-quantisers x 8 bits) as the compressed alternative
Metrics: recall@8 vs exact, mean query latency (single-threaded, one query at a time), build time,
memory. Similarity: since memory vectors are unit-norm, cosine = dot and L2 gives the same ranking;
the raw (un-normalised) query vectors are also scored to show that, plus a BM25 lexical retriever for a
genuinely different measure; each is compared by the kNN-triage AUC of its top-8 neighbours.
$0. Writes results/gap_ann.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")


def recall(I, G, k):
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(I, G)]))


def main():
    import faiss
    faiss.omp_set_num_threads(2)
    from appealio import memory
    from appealio.metrics import auc
    if not (memory.DIR / "emb.npy").exists():
        memory.build()
    E = np.load(memory.DIR / "emb.npy").astype(np.float32)
    meta = [json.loads(l) for l in (memory.DIR / "meta.jsonl").open()]
    yv = np.array([m["overturned"] for m in meta], float)
    Q_raw = np.load(ROOT / "data/graphrag/test_emb.npy").astype(np.float32)
    Q = Q_raw / np.linalg.norm(Q_raw, axis=1, keepdims=True)
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    y = np.array([t["overturned"] for t in test], float)
    K = 8
    out = {"n_index": int(E.shape[0]), "dim": int(E.shape[1]), "n_queries": int(Q.shape[0]), "k": K}

    t0 = time.perf_counter()
    G = []
    for q in Q:
        s = E @ q
        i = np.argpartition(-s, K)[:K]
        G.append(i[np.argsort(-s[i])])
    G = np.array(G)
    out["exact_numpy"] = {"ms_per_query": round(1000 * (time.perf_counter() - t0) / len(Q), 3), "recall@8": 1.0}

    flat = faiss.IndexFlatIP(E.shape[1]); flat.add(E)
    t0 = time.perf_counter()
    If = np.array([flat.search(q[None], K)[1][0] for q in Q])
    out["faiss_flat_ip"] = {"ms_per_query": round(1000 * (time.perf_counter() - t0) / len(Q), 3),
                            "recall@8": round(recall(If, G, K), 4)}

    t0 = time.perf_counter()
    h = faiss.IndexHNSWFlat(E.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = 80
    h.add(E)
    out["hnsw_build_secs"] = round(time.perf_counter() - t0, 1)
    out["hnsw"] = {}
    for ef in (16, 32, 64, 128, 256):
        h.hnsw.efSearch = ef
        t0 = time.perf_counter()
        Ih = np.array([h.search(q[None], K)[1][0] for q in Q])
        out["hnsw"][f"efSearch={ef}"] = {"ms_per_query": round(1000 * (time.perf_counter() - t0) / len(Q), 3),
                                         "recall@8": round(recall(Ih, G, K), 4),
                                         "recall@1": round(recall(Ih, G, 1), 4)}
        print("hnsw", ef, out["hnsw"][f"efSearch={ef}"], flush=True)

    t0 = time.perf_counter()
    q_ = faiss.IndexFlatIP(E.shape[1])
    ivf = faiss.IndexIVFPQ(q_, E.shape[1], 256, 64, 8, faiss.METRIC_INNER_PRODUCT)
    ivf.train(E); ivf.add(E)
    out["ivfpq_build_secs"] = round(time.perf_counter() - t0, 1)
    out["ivfpq"] = {"bytes_per_vector": 64, "flat_bytes_per_vector": 4 * E.shape[1]}
    for npb in (4, 16, 64):
        ivf.nprobe = npb
        t0 = time.perf_counter()
        Ii = np.array([ivf.search(q[None], K)[1][0] for q in Q])
        out["ivfpq"][f"nprobe={npb}"] = {"ms_per_query": round(1000 * (time.perf_counter() - t0) / len(Q), 3),
                                         "recall@8": round(recall(Ii, G, K), 4)}
        print("ivfpq", npb, out["ivfpq"][f"nprobe={npb}"], flush=True)

    # ---- similarity measures: retrieval agreement and kNN-triage AUC of the top-8
    def knn_auc(I, S=None):
        p = []
        for row, srow in zip(I, S if S is not None else [None] * len(I)):
            hits = [{"sim": float(s), "overturned": bool(yv[j])} for j, s in zip(row, srow)] if srow is not None else None
            p.append(memory.knn_prob(hits) if hits else yv[row].mean())
        return round(auc(y, np.array(p)), 3)

    def topk(scores):
        i = np.argpartition(-scores, K)[:K]
        return i[np.argsort(-scores[i])]
    sims = {"cosine": [], "dot_unnormalised_query": [], "neg_l2_unnormalised_query": []}
    for qr, qn in zip(Q_raw, Q):
        sims["cosine"].append(topk(E @ qn))
        sims["dot_unnormalised_query"].append(topk(E @ qr))
        sims["neg_l2_unnormalised_query"].append(topk(-np.linalg.norm(E - qr, axis=1)))
    sim = {}
    for k, I in sims.items():
        I = np.array(I)
        sim[k] = {"recall@8_vs_cosine": round(recall(I, G, K), 4), "knn_auc_unweighted": knn_auc(I)}
    # BM25 on the memory findings vs case file
    from rank_bm25 import BM25Okapi
    import re
    tokn = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # noqa: E731
    t0 = time.perf_counter()
    bm = BM25Okapi([tokn(memory.doc_text({"Type": m["type"], "DiagnosisCategory": m["diagnosis"], "DiagnosisSubCategory": "",
                                          "TreatmentCategory": m["treatment"], "TreatmentSubCategory": m["treatment_sub"],
                                          "Findings": m["findings"][:2000]})) for m in meta])
    Ib = np.array([topk(bm.get_scores(tokn(t["case_file"]))) for t in test])
    sim["bm25"] = {"recall@8_vs_cosine": round(recall(Ib, G, K), 4), "knn_auc_unweighted": knn_auc(Ib),
                   "secs_total": round(time.perf_counter() - t0, 1)}
    out["similarity_measures"] = sim
    out["note"] = ("Memory vectors are unit-norm, so for a fixed query cosine and dot give the same ranking and L2 "
                   "ranks identically too (||e-q||^2 = 2 - 2 e.q when ||q|| is fixed): recall 1.0 is the expected "
                   "sanity result. BM25 is the genuinely different measure.")
    json.dump(out, open(ROOT / "results/gap_ann.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
