"""Shared loaders for the project-page build (docs/build). Reads results/ only; makes no API calls."""
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "scripts"))
from coverage_audit import PH, match  # pure functions, no API  # noqa: E402

SEED = 57200  # scripts/coverage_audit_study.py
SYSTEMS_Q2 = ["baseline", "rag", "v2", "g8c", "rv"]


def rows(p):
    return [json.loads(l) for l in open(p)]


def bench():
    ref = {r["id"]: r for r in rows(ROOT / "data/benchmark/imr_appeal_reference.jsonl")}
    cases = {r["id"]: r for r in rows(ROOT / "data/benchmark/imr_appeal.jsonl")}
    test = sorted(i for i, r in ref.items() if r["split"] == "test")
    return ref, cases, test


def scores(test):
    S = {}
    for r in rows(RES / "benchmark_scores.jsonl"):
        if r["id"] in set(test) and r.get("judge") == "gpt-5-mini":
            S[(r["system"], r["id"])] = r
    return S


def letters(systems, ids):
    L = {}
    for r in rows(RES / "grounded_letters.jsonl"):
        if r["system"] in systems and r["id"] in ids:
            L[(r["system"], r["id"])] = r["body"]
    return L


def docked(r):
    out = []
    for k, h in enumerate(r["reason_hits"]):
        q = h["letter_quote"] or ""
        if not h["argued"] or PH.search(q):
            continue
        m = [c for c in match(q, r["claims"]) if c["label"] == "unsupported"]
        if m:
            out.append((k, q, m))
    return out


def q2_frames(S, test):
    """Exact re-implementation of scripts/coverage_audit_study.py q2_frames (claim ids c000..)."""
    out, seen = [], set()
    for s in SYSTEMS_Q2:
        for i in test:
            for k, q, m in docked(S[(s, i)]):
                for c in m:
                    key = (s, i, c["text"])
                    if key not in seen:
                        seen.add(key)
                        out.append({"system": s, "id": i, "text": c["text"], "kind": c["kind"], "frame": "A"})
    rnd = random.Random(SEED)
    for pool_sys, n in ((["baseline"], 40), (["v2", "rv", "g8c", "rag"], 20)):
        pool = [(s, i, c) for s in pool_sys for i in test for c in S[(s, i)]["claims"]
                if c["label"] == "unsupported" and (s, i, c["text"]) not in seen]
        for s, i, c in rnd.sample(pool, n):
            out.append({"system": s, "id": i, "text": c["text"], "kind": c["kind"], "frame": "B"})
    for j, r in enumerate(out):
        r["cid"] = f"c{j:03d}"
    return out


def collapse(lbl):  # scripts/coverage_audit_study.py collapse()
    if lbl in ("in_case_file", "true"):
        return "TRUE"
    if lbl == "overstated":
        return "OVERSTATED"
    if lbl == "cannot_judge" or lbl is None:
        return "CANNOT"
    return "FALSE/FAB"


def truth_labels(S, test, labeller="anthropic/claude-sonnet-5.5"):
    """{(system, id, claim text): collapsed L1 label} for the 223 audited claims."""
    fr = q2_frames(S, test)
    assert len(fr) == 223, len(fr)
    by_cid = {r["cid"]: r for r in fr}
    out = {}
    for r in rows(RES / "coverage_audit_truth.jsonl"):
        lab, sysname, cid_case = r["key"]
        if lab != labeller:
            continue
        for cid, v in r["labels"].items():
            f = by_cid.get(cid)
            if f and f["system"] == sysname and f["id"] == cid_case:
                out[(f["system"], f["id"], f["text"])] = (collapse(v["label"]), v["label"], v.get("rationale", ""))
    return out
