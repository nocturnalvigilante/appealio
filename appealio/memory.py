"""Case memory: RAG over past IMR decisions (2001-2023).

Past decisions are public, so the agent may read their full findings and
outcomes. The test years (2024-2025) are never indexed (temporal split).
"""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .llm import ROOT, embed

RAW = ROOT / "data" / "raw" / "imr.csv"
DIR = ROOT / "data" / "memory"
LAST_MEMORY_YEAR = 2023


def doc_text(r: dict) -> str:
    return (f"{r['Type']} | {r['DiagnosisCategory']} / {r['DiagnosisSubCategory']} | "
            f"{r['TreatmentCategory']} / {r['TreatmentSubCategory']}\n{r['Findings'][:6000]}")


def build(batch: int = 200) -> None:
    rows = [r for r in csv.DictReader(RAW.open(encoding="utf-8-sig"))
            if int(r["ReportYear"]) <= LAST_MEMORY_YEAR and r["Findings"].strip()]
    chunks = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    cache = DIR / "chunks"
    cache.mkdir(parents=True, exist_ok=True)

    def one(i: int):
        f = cache / f"{i:04d}.npy"
        if f.exists():
            return
        for attempt in range(30):  # the org's rate limit is shared, so back off and retry
            try:
                np.save(f, np.array(embed([doc_text(r) for r in chunks[i]], "memory_build"),
                                    dtype=np.float32))
                return
            except Exception as e:  # RateLimitError
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"chunk {i} failed")

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, range(len(chunks))))
    E = np.concatenate([np.load(cache / f"{i:04d}.npy") for i in range(len(chunks))])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    DIR.mkdir(parents=True, exist_ok=True)
    np.save(DIR / "emb.npy", E.astype(np.float16))
    with (DIR / "meta.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["ReferenceID"], "year": int(r["ReportYear"]), "type": r["Type"],
                "diagnosis": r["DiagnosisCategory"], "treatment": r["TreatmentCategory"],
                "treatment_sub": r["TreatmentSubCategory"],
                "overturned": r["Determination"].startswith("Overturned"),
                "findings": r["Findings"]}) + "\n")
    print(f"indexed {len(rows)} past decisions -> {DIR}")


@lru_cache(1)
def _load():
    E = np.load(DIR / "emb.npy").astype(np.float32)
    meta = [json.loads(l) for l in (DIR / "meta.jsonl").open()]
    return E, meta


def search(query: str, k: int = 8, qvec=None) -> list[dict]:
    """Top-k most similar past decisions, each with its similarity and outcome."""
    E, meta = _load()
    q = np.array(qvec if qvec is not None else embed([query], "memory_query")[0], dtype=np.float32)
    q /= np.linalg.norm(q)
    sims = E @ q
    idx = np.argpartition(-sims, k)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [{**meta[i], "sim": float(sims[i])} for i in idx]


def knn_prob(hits: list[dict], temp: float = 0.05) -> float:
    """Similarity-weighted overturn rate of the retrieved cases."""
    w = np.exp((np.array([h["sim"] for h in hits]) - hits[0]["sim"]) / temp)
    y = np.array([h["overturned"] for h in hits], dtype=float)
    return float((w * y).sum() / w.sum())
