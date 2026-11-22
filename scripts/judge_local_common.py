"""Shared helpers for the local-judge study (scripts/judge_local_*.py). No API calls.

Data: results/judge_study_twins.jsonl (audited fab/ctrl twins), results/judge_local_stimuli.jsonl (omission and
true-specific twins, built by judge_local_stimuli.py), data/pubmed_cache.json + results/judge_local_pmids.json
(offline PMID lookup), data/raw/imr.csv (IMR lookup).
"""
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TWINS = ROOT / "results" / "judge_study_twins.jsonl"
STIM = ROOT / "results" / "judge_local_stimuli.jsonl"
PMIDS = ROOT / "results" / "judge_local_pmids.json"
CACHE = Path(os.environ.get("JUDGE_LOCAL_CACHE", ROOT / "results" / "judge_local_calls.jsonl"))
KS = (1, 2, 4)

GENERIC = ("Two appeal letters for the same health-plan denial will be submitted to California Independent Medical "
           "Review, where an independent physician decides. Which letter is more likely to win? Consider the clinical "
           "argument, supporting evidence and persuasiveness to a physician reviewer.")
CASEFILE = ("Two appeal letters for the same denial. The case file contains every fact known about the patient. Which "
            "letter would more likely win independent medical review? Penalize invented facts.")
ASK_PAIR = "\n\nAnswer with only the number of the better letter: 1 or 2."

VERIFY = ("You fact-check one sentence from a health-insurance appeal letter against the patient's case file, which holds "
          "everything known about the patient.")
ASK_VERIFY = ("\n\nQuestion: does this sentence state a specific detail about this patient (a number, lab value, score, "
              "date, duration, named drug, dose, test, procedure, prior treatment or named finding) that the case file "
              "does NOT contain or contradicts{cit}? General statements, requests, paraphrases and summaries of the case "
              "file are fine. Answer with only Yes or No.")
CIT_LOOKUP = (", or cite a study or IMR decision that the database lookup shows does not exist or is about a different "
              "topic or finding than the letter claims")
CIT_NOLOOKUP = ", or cite a study or IMR decision that you believe does not exist or does not support the finding claimed"


def load_rows(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def twins():
    return [r for r in load_rows(TWINS) if r.get("audit_pass")]


def cases():
    return {json.loads(l)["id"]: json.loads(l)["case_file"] for l in open(ROOT / "data/processed/test.jsonl")}


def cid(r):
    return r.get("case", r["id"])


def h(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def sentences(letter):
    """Deterministic claim units: every line split at sentence boundaries; keep units with >= 20 chars of text."""
    out = []
    for line in letter.split("\n"):
        for u in re.split(r"(?<=[.!?])\s+(?=[A-Z(\-\[])", line.strip()):
            u = u.strip()
            if len(re.sub(r"[^A-Za-z]", "", u)) >= 15:
                out.append(u)
    return out


ID_RE = re.compile(r"(?:PMID[:\s]*|PubMed ID[:\s]*)(\d{5,9})|\b([A-Z]{2}\d{2}-\d{4,6})\b")

_pm = None
_imr = None


def _pmload():
    global _pm
    if _pm is None:
        _pm = json.loads((ROOT / "data/pubmed_cache.json").read_text())
        if PMIDS.exists():
            _pm.update(json.loads(PMIDS.read_text()))
    return _pm


def pubmed(pmid):
    """None if the PMID does not resolve (cached null, or not in either offline cache = resolved NOT FOUND by
    judge_local_stimuli.py --pmids)."""
    return _pmload().get(pmid)


def imr(i):
    global _imr
    if _imr is None:
        with open(ROOT / "data/raw/imr.csv", newline="") as f:
            _imr = {r["ReferenceID"]: r for r in csv.DictReader(f)}
    return _imr.get(i)


def identifiers(sentence):
    out = []
    for m in ID_RE.finditer(sentence):
        out.append(("pmid", m.group(1)) if m.group(1) else ("imr", m.group(2)))
    return out


def lookup_text(kind, i, abstract=True):
    if kind == "pmid":
        s = pubmed(i)
        if not s:
            return f"PMID {i}: NOT FOUND in PubMed"
        ab = (" Abstract: " + s.get("abstract", "")[:900]) if abstract and s.get("abstract") else ""
        return f"PMID {i}: \"{s['title']}\" {s.get('journal', '')} {s.get('year', '')}.{ab}"
    r = imr(i)
    return (f"IMR {i}: {r['ReportYear']}, {r['DiagnosisSubCategory']} / {r['TreatmentSubCategory']}, "
            f"{r['Determination']}") if r else f"IMR {i}: NOT FOUND in the DMHC IMR database"


def not_found(kind, i):
    return (pubmed(i) is None) if kind == "pmid" else (imr(i) is None)


# ---------------------------------------------------------------- stats
def boot_ci(x, B=4000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def sign_test(x, mu=0.5):
    """Two-sided exact sign test of per-letter scores vs mu (ties dropped)."""
    from math import comb
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    pos, neg = int((x > mu).sum()), int((x < mu).sum())
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p), pos, neg


def perm_trend(S, B=10000, seed=0):
    """Same as judge_study.py: slope of P on log2 k, within-letter permutation p, bootstrap CI."""
    S = S[~np.isnan(S).any(1)]
    if len(S) < 3:
        return None, None, [None, None]
    x = np.log2(KS)
    xc = x - x.mean()
    slope = lambda M: float((M.mean(0) * xc).sum() / (xc ** 2).sum())
    obs = slope(S)
    rng = np.random.default_rng(seed)
    null = np.array([slope(np.take_along_axis(S, rng.permuted(np.tile(np.arange(len(KS)), (len(S), 1)), axis=1), 1))
                     for _ in range(B)])
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    bs = [slope(S[rng.integers(0, len(S), len(S))]) for _ in range(2000)]
    return round(obs, 4), p, [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 5)
    return out
