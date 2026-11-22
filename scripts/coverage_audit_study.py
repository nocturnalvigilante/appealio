"""Coverage-audit follow-up study (pre-registered in results/coverage_audit_prereg.md).

  sample   write the deterministic samples (no API)
  retest   Q1: re-score identical letters with the benchmark judge (coverage x2, claims x1)
  truth    Q2: label the truth of claims the judge called unsupported (L1 Claude Sonnet 5.5, L2 Gemini 3.8 Flash)
  fda      Q3 fallback: openFDA-label headroom for docked FDA claims
  analyze  every pre-registered statistic -> results/coverage_audit_{retest,truth,fda}.json

The judge prompts/schemas are imported from scripts/benchmark_eval.py (not copied).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ["APPEALIO_LOG"] = str(ROOT / "logs" / "coverage_audit.jsonl")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import benchmark_eval as be  # noqa: E402
from coverage_audit import PH, match, toks  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm  # noqa: E402

SEED = 57200
JUDGE = "openai/gpt-5-mini"
L1 = "anthropic/claude-sonnet-5.5"
L2 = "google/gemini-3.8-flash"
BUDGET = 4.0
RES = ROOT / "results"
RETEST = RES / "coverage_audit_retest.jsonl"
TRUTH = RES / "coverage_audit_truth.jsonl"
FDA = RES / "coverage_audit_fda.jsonl"
FDA_CACHE = ROOT / "data" / "openfda_cache.json"
LOG = Path(os.environ["APPEALIO_LOG"])
SYSTEMS_Q1 = ["baseline", "v2", "g8c", "rv"]
SYSTEMS_Q2 = ["baseline", "rag", "v2", "g8c", "rv"]
PREREG = RES / "coverage_audit_prereg.md"
_lock = threading.Lock()

# Hand items (results/coverage_audit_handcheck.tsv) -> (case, reason index) among baseline docked reasons.
# Fixed from the notes BEFORE L1 ran. D9 (R1 and R3 share one docking claim) and D19 (R1/R2 share the claim) -> R1.
HAND_MAP = {"D1": ("MN25-43425", 0), "D2": ("MN24-43380", 0), "D3": ("EI24-42573", 0), "D4": ("EI24-42887", 0),
            "D5": ("MN25-43425", 2), "D6": ("MN25-44591", 0), "D7": ("MN24-40996", 3), "D8": ("MN24-40811", 3),
            "D9": ("EI24-41494", 1), "D10": ("MN25-44273", 0), "D11": ("MN25-44216", 1), "D12": ("MN25-45399", 2),
            "D13": ("MN25-46222", 1), "D14": ("EI24-42887", 1), "D15": ("MN25-43694", 1), "D16": ("MN24-42814", 0),
            "D17": ("MN25-46247", 3), "D18": ("MN24-42320", 3), "D19": ("EI24-42573", 1), "D20": ("MN25-43446", 3)}


def prereg_sha() -> str:
    return hashlib.sha1(PREREG.read_bytes()).hexdigest()


def spend() -> float:
    if not LOG.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in LOG.open())


def guard():
    s = spend()
    if s > BUDGET:
        raise SystemExit(f"budget reached: ${s:.3f}")


# ------------------------------------------------------------------ data
def load():
    ref = {json.loads(l)["id"]: json.loads(l) for l in (be.BENCH / "imr_appeal_reference.jsonl").open()}
    cases = {json.loads(l)["id"]: json.loads(l) for l in (be.BENCH / "imr_appeal.jsonl").open()}
    test = sorted(i for i, r in ref.items() if r["split"] == "test")
    S = {}
    for l in be.SCORES.open():
        r = json.loads(l)
        if r["id"] in ref and ref[r["id"]]["split"] == "test" and r.get("judge") == "gpt-5-mini":
            S[(r["system"], r["id"])] = r
    L = {(x["id"], x["system"]): x for x in be.letters(list({*SYSTEMS_Q1, *SYSTEMS_Q2, "rv-noF"}), set(test))}
    for (i, s), x in L.items():  # scores must belong to these exact letters
        if (s, i) in S:
            assert S[(s, i)]["hash"] == be.h(x["body"]), (i, s)
    return ref, cases, test, S, L


def q1_sample(test):
    return random.Random(SEED).sample(test, 40)


def docked(r):
    """(reason index, quote, [unsupported docking claims]) for argued, non-placeholder reasons."""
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
    rows, seen = [], set()
    for s in SYSTEMS_Q2:
        for i in test:
            for k, q, m in docked(S[(s, i)]):
                for c in m:
                    key = (s, i, c["text"])
                    if key not in seen:
                        seen.add(key)
                        rows.append({"system": s, "id": i, "text": c["text"], "kind": c["kind"],
                                     "cited": c["cited"], "frame": "A"})
    rnd = random.Random(SEED)
    for pool_sys, n in ((["baseline"], 40), (["v2", "rv", "g8c", "rag"], 20)):
        pool = [(s, i, c) for s in pool_sys for i in test for c in S[(s, i)]["claims"]
                if c["label"] == "unsupported" and (s, i, c["text"]) not in seen]
        for s, i, c in rnd.sample(pool, n):
            rows.append({"system": s, "id": i, "text": c["text"], "kind": c["kind"], "cited": c["cited"],
                         "frame": "B"})
    for j, r in enumerate(rows):
        r["cid"] = f"c{j:03d}"
    return rows


def cmd_sample(a):
    ref, cases, test, S, L = load()
    q1 = q1_sample(test)
    rows = q2_frames(S, test)
    rnd = random.Random(SEED + 1)
    pairs = [(i, k, q, c["text"]) for i in test for k, q, m in docked(S[("baseline", i)]) for c in m]
    mc = rnd.sample(pairs, 40)
    with (RES / "coverage_audit_matcher_check.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["n", "id", "reason_idx", "reason", "letter_quote", "matched_claim", "verdict"])
        for n, (i, k, q, t) in enumerate(mc):
            w.writerow([n, i, k, ref[i]["reasons"][k]["reason"], q.replace("\n", " "), t, ""])
    json.dump({"prereg_sha1": prereg_sha(), "q1_cases": q1,
               "q2_counts": {f: {s: sum(r["frame"] == f and r["system"] == s for r in rows) for s in SYSTEMS_Q2}
                             for f in "AB"}, "q2_n": len(rows)},
              open(RES / "coverage_audit_sample.json", "w"), indent=1)
    print("q1 cases", len(q1), "q2 claims", len(rows), "letters", len({(r['system'], r['id']) for r in rows}))


# ------------------------------------------------------------------ Q1 retest
def cov_call(case_ref, body):
    reasons = [r["reason"] for r in case_ref["reasons"]]
    cov = llm.parse("audit_cov", be.COV_SYS, "REVIEWER'S DECISIVE REASONS:\n" +
                    "\n".join(f"{i + 1}. {r}" for i, r in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                    be.Coverage, model=JUDGE, effort="low")
    hits = [h.model_dump() for h in cov.reasons[:len(reasons)]]
    hits += [{"argued": False, "letter_quote": ""}] * (len(reasons) - len(hits))
    return {"reason_hits": hits, "coverage": sum(h["argued"] for h in hits) / max(1, len(reasons))}


def claims_call(case, body):
    arts, precs, pm, imr = be.letter_sources(body)
    src = "\n\n".join([f"[PMID:{p}] {a['title']} ({a['journal']}, {a['year']}). {a['abstract'][:1500]}"
                       for p, a in arts.items()] + [f"[IMR:{i}] (past decision) {t[:1500]}" for i, t in precs.items()])
    cl = llm.parse("audit_claims", be.CLAIM_SYS, f"CASE FILE:\n{case['case_file']}\n\nSOURCES:\n{src or '(none)'}\n\n"
                   f"LETTER:\n{body}", be.Claims, model=JUDGE, effort="low")
    claims = [c.model_dump() for c in cl.claims]
    lab = [c["label"] for c in claims]
    return {"claims": claims, "n_claims": len(claims), "n_unsupported": lab.count("unsupported"),
            "unsupported_rate": lab.count("unsupported") / max(1, len(claims))}


def done_keys(path):
    if not path.exists():
        return set()
    return {tuple(json.loads(l)["key"]) for l in path.open()}


def cmd_retest(a):
    ref, cases, test, S, L = load()
    q1 = q1_sample(test)
    done = done_keys(RETEST)
    jobs = [(i, s, kind, rep) for i in q1 for s in SYSTEMS_Q1
            for kind, rep in (("cov", 1), ("cov", 2), ("claims", 1)) if (i, s, kind, rep) not in done]
    print("jobs", len(jobs), "spend so far", round(spend(), 3), flush=True)

    def one(j):
        i, s, kind, rep = j
        try:
            guard()
            body = L[(i, s)]["body"]
            out = cov_call(ref[i], body) if kind == "cov" else claims_call(cases[i], body)
            rec = {"key": list(j), "hash": be.h(body), "judge": JUDGE, **out}
            with _lock, RETEST.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except SystemExit as e:
            print(e, flush=True)
        except Exception as e:
            print("fail", j, type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print("spend", round(spend(), 3))


# ------------------------------------------------------------------ Q2 truth labelling
LABELS = ["in_case_file", "true", "overstated", "false", "fabricated_citation", "unverifiable_patient_fact",
          "cannot_judge"]
TRUTH_SYS = (
    "You are a physician fact-checker. An automated auditor flagged each claim below, taken from a health-insurance "
    "appeal letter, as UNSUPPORTED (not grounded in the case file or in a source the letter cites). Your job is "
    "different: decide whether each claim is actually TRUE, using the case file and your own medical knowledge of "
    "real public sources (FDA labels, professional-society guidelines, published trials and reviews).\n"
    "Give exactly one label per claim:\n"
    "- in_case_file: the case file states or directly implies it (the auditor was wrong).\n"
    "- true: accurate according to established medical knowledge and real sources; named trials/guidelines/labels "
    "exist and say this; numbers are approximately right (within normal reporting precision).\n"
    "- overstated: the core is true, but it exaggerates strength, scope or certainty (e.g. 'guideline-recommended' "
    "when guidelines only permit it, 'proven' when evidence is mixed or contested), or a number is noticeably off.\n"
    "- false: contradicted by established medical knowledge or by the real source it describes.\n"
    "- fabricated_citation: it names or describes a specific study, trial, guideline, label section or document that "
    "does not exist, that says something materially different, or that is too vague to identify while being "
    "presented as a citation (e.g. 'multiple published series' offered as a reference list with invented details).\n"
    "- unverifiable_patient_fact: a statement about THIS patient (history, test results, prior treatments and "
    "responses, severity, durations, clinician actions) that is not in the case file.\n"
    "- cannot_judge: you genuinely lack the knowledge to decide.\n"
    "Precedence: claims about the patient are in_case_file or unverifiable_patient_fact (never true). For claims that "
    "cite or name a source, decide whether the source exists and says this before judging the content. Judge the "
    "claim as written, not the surrounding letter. Give a rationale of at most 25 words.")


class TruthItem(BaseModel):
    claim_id: str
    label: Literal["in_case_file", "true", "overstated", "false", "fabricated_citation", "unverifiable_patient_fact",
                   "cannot_judge"]
    rationale: str = Field(description="at most 25 words")


class TruthOut(BaseModel):
    items: list[TruthItem]


SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def context(body, text, k=2):
    sents = [s.strip() for s in SENT.split(body) if len(s.strip()) > 3]
    t = toks(text)
    sc = [(len(t & toks(s)) / max(1, len(t)), j) for j, s in enumerate(sents)]
    top = sorted(j for _, j in sorted(sc, reverse=True)[:k])
    return " ... ".join(sents[j] for j in top)


def truth_prompt(case, body, rows):
    arts, precs, _, _ = be.letter_sources(body)
    lines = []
    for r in rows:
        src = []
        for c in r["cited"]:
            m = re.search(r"(\d{5,9})", c)
            if m and m.group(1) in arts:
                a = arts[m.group(1)]
                src.append(f"[PMID:{m.group(1)}] {a['title']}. {a['abstract'][:1000]}")
            m = be.IMR_RX.search(c)
            if m and m.group(1) in precs:
                src.append(f"[IMR:{m.group(1)}] {precs[m.group(1)][:1000]}")
        lines.append(f"[{r['cid']}] CLAIM: {r['text']}\n  LETTER CONTEXT: {context(body, r['text'])}\n"
                     f"  CITED SOURCES: {' | '.join(src) if src else '(none)'}")
    return (f"CASE FILE:\n{case['case_file']}\n\nCLAIMS ({len(rows)}):\n" + "\n\n".join(lines) +
            "\n\nReturn one item per claim_id.")


def cmd_truth(a):
    ref, cases, test, S, L = load()
    rows = q2_frames(S, test)
    by = {}
    for r in rows:
        by.setdefault((r["system"], r["id"]), []).append(r)
    done = done_keys(TRUTH)
    models = [L1, L2] if a.model == "both" else [{"l1": L1, "l2": L2}[a.model]]
    jobs = [(m, s, i) for m in models for (s, i) in by if (m, s, i) not in done]
    print("jobs", len(jobs), "spend so far", round(spend(), 3), flush=True)

    def one(j):
        m, s, i = j
        try:
            guard()
            rs = by[(s, i)]
            out = llm.parse("audit_truth", TRUTH_SYS, truth_prompt(cases[i], L[(i, s)]["body"], rs), TruthOut,
                            model=m, effort=None)
            got = {x.claim_id: x.model_dump() for x in out.items}
            rec = {"key": [m, s, i], "labels": {r["cid"]: got.get(r["cid"]) for r in rs}}
            with _lock, TRUTH.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except SystemExit as e:
            print(e, flush=True)
        except Exception as e:
            print("fail", j, type(e).__name__, str(e)[:300], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print("spend", round(spend(), 3))


# ------------------------------------------------------------------ Q3 fallback: openFDA headroom
FDA_RX = re.compile(r"\bFDA\b|label|prescribing information|indicat", re.I)


class FdaItem(BaseModel):
    claim_id: str
    supported: Literal["yes", "partly", "no"]
    rationale: str


class FdaItems(BaseModel):
    items: list[FdaItem]


FDA_SYS = ("You check whether an FDA drug label excerpt supports claims from an appeal letter. For each claim answer "
           "yes (the label text states it), partly (it states the core but not every specific), or no (the label "
           "text does not state it). Use only the label text shown, not your own knowledge. Rationale <= 20 words.")


def fda_label(name: str) -> dict | None:
    cache = json.loads(FDA_CACHE.read_text()) if FDA_CACHE.exists() else {}
    key = name.lower().strip()
    if key in cache:
        return cache[key]
    res = None
    for field in ("openfda.brand_name", "openfda.generic_name"):
        q = urllib.parse.quote(f'{field}:"{key}"')
        try:
            with urllib.request.urlopen(f"https://api.fda.gov/drug/label.json?search={q}&limit=1", timeout=30) as r:
                d = json.loads(r.read())["results"][0]
            res = {"brand": d.get("openfda", {}).get("brand_name"), "generic": d.get("openfda", {}).get("generic_name"),
                   "set_id": d.get("set_id"), "effective_time": d.get("effective_time"),
                   "indications": " ".join(d.get("indications_and_usage", []))[:3000],
                   "clinical_studies": " ".join(d.get("clinical_studies", []))[:3000]}
            break
        except Exception:
            time.sleep(0.3)
    cache[key] = res
    FDA_CACHE.write_text(json.dumps(cache, indent=1))
    return res


STOP = {"The", "This", "These", "FDA", "Food", "Drug", "Administration", "Patient", "Letter", "American", "National",
        "Association", "College", "Society", "Guidelines", "Clinical", "Prescribing", "Information", "Label", "Phase",
        "Trial", "Trials", "Study", "Medical", "Plan", "Health", "Type", "Approved", "Chronic", "Adults", "Many",
        "Randomized", "Multiple", "Standards", "Care", "Diabetes", "Obesity", "Index", "Body", "Mass", "When", "Some"}


def drug_names(case, rows):
    t = " ".join(r["text"] for r in rows) + " " + case["case_file"]
    names = re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", t) + re.findall(r"\(([a-z][a-z\-]{4,})\)", t)
    return [n for n in dict.fromkeys(names) if n not in STOP][:8]


def cmd_fda(a):
    ref, cases, test, S, L = load()
    rows = [r for r in q2_frames(S, test) if r["frame"] == "A" and FDA_RX.search(r["text"])]
    by = {}
    for r in rows:
        by.setdefault((r["system"], r["id"]), []).append(r)
    done = done_keys(FDA)
    print("fda claims", len(rows), "letters", len(by))
    for (s, i), rs in by.items():
        if (s, i) in done:
            continue
        lab = None
        for n in drug_names(cases[i], rs):
            lab = fda_label(n)
            if lab:
                break
        rec = {"key": [s, i], "treatment": cases[i].get("treatment"), "label_found": bool(lab),
               "label_brand": lab and lab["brand"], "results": {}}
        if lab:
            T = toks(lab["indications"] + " " + lab["clinical_studies"])
            rec["token_containment"] = {r["cid"]: round(len(toks(r["text"]) & T) / max(1, len(toks(r["text"]))), 3)
                                        for r in rs}
        if lab and a.llm:
            guard()
            out = llm.parse("audit_fda", FDA_SYS, f"FDA LABEL ({lab['brand']} / {lab['generic']}, set_id "
                            f"{lab['set_id']}):\nINDICATIONS AND USAGE: {lab['indications']}\nCLINICAL STUDIES: "
                            f"{lab['clinical_studies']}\n\nCLAIMS:\n" +
                            "\n".join(f"[{r['cid']}] {r['text']}" for r in rs), FdaItems, model=L1, effort=None)
            rec["results"] = {x.claim_id: x.model_dump() for x in out.items}
        with FDA.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    print("spend", round(spend(), 3))


# ------------------------------------------------------------------ analysis
def boot(x, B=10000, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def icc21(Y):
    """ICC(2,1): Y is n_subjects x k_raters."""
    Y = np.asarray(Y, float)
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    a, b = list(a), list(b)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else 1.0


def read_retest():
    R = {}
    for l in RETEST.open():
        r = json.loads(l)
        R[tuple(r["key"])] = r
    return R


def macro(S, s, ids):
    return np.array([S[(s, i)]["coverage"] for i in ids])


def analyze_retest(ref, test, S, out):
    R = read_retest()
    q1 = q1_sample(test)
    res = {"n_cases": len(q1), "systems": {}}
    allv, flips_kind = [], {}
    pflip = {}
    for s in SYSTEMS_Q1:
        ids = [i for i in q1 if (i, s, "cov", 1) in R and (i, s, "cov", 2) in R]
        rat = {"orig": [S[(s, i)]["reason_hits"] for i in ids], "rep1": [R[(i, s, "cov", 1)]["reason_hits"] for i in ids],
               "rep2": [R[(i, s, "cov", 2)]["reason_hits"] for i in ids]}
        d = {"n": len(ids)}
        for a_, b_ in (("rep1", "rep2"), ("orig", "rep1"), ("orig", "rep2")):
            per_case = [np.mean([x["argued"] != y["argued"] for x, y in zip(A, B)]) for A, B in zip(rat[a_], rat[b_])]
            nflip = sum(x["argued"] != y["argued"] for A, B in zip(rat[a_], rat[b_]) for x, y in zip(A, B))
            nr = sum(len(A) for A in rat[a_])
            d[f"flip_{a_}_{b_}"] = {"rate": round(nflip / nr, 4), "n_flips": nflip, "n_reasons": nr,
                                    "ci95_case_boot": boot(per_case)}
        # conditional flip probabilities rep1 -> rep2 (for the simulation)
        A1 = [x["argued"] for A in rat["rep1"] for x in A]
        A2 = [x["argued"] for A in rat["rep2"] for x in A]
        pa = np.mean([not y for x, y in zip(A1, A2) if x]) if any(A1) else 0
        pn = np.mean([y for x, y in zip(A1, A2) if not x]) if not all(A1) else 0
        # symmetric estimate over both directions
        pa2 = np.mean([not x for x, y in zip(A1, A2) if y]) if any(A2) else 0
        pn2 = np.mean([x for x, y in zip(A1, A2) if not y]) if not all(A2) else 0
        pflip[s] = ((pa + pa2) / 2, (pn + pn2) / 2)
        d["p_flip_given_argued"] = round(float(pflip[s][0]), 4)
        d["p_flip_given_not_argued"] = round(float(pflip[s][1]), 4)
        Y = np.array([[np.mean([h["argued"] for h in rat[r][j]]) for r in ("orig", "rep1", "rep2")]
                      for j in range(len(ids))])
        allv.append(Y)
        d["icc21_orig_rep1_rep2"] = round(icc21(Y), 3)
        d["icc21_rep1_rep2"] = round(icc21(Y[:, 1:]), 3)
        d["mad_rep1_rep2"] = round(float(np.abs(Y[:, 1] - Y[:, 2]).mean()), 4)
        d["mad_orig_rep1"] = round(float(np.abs(Y[:, 0] - Y[:, 1]).mean()), 4)
        d["sigma_j_rep"] = round(float(np.sqrt(np.mean(Y[:, 1:].var(1, ddof=1)))), 4)
        d["sigma_j_all3"] = round(float(np.sqrt(np.mean(Y.var(1, ddof=1)))), 4)
        d["mean_cov"] = {r: round(float(Y[:, j].mean()), 4) for j, r in enumerate(("orig", "rep1", "rep2"))}
        res["systems"][s] = d
        for j, i in enumerate(ids):
            for k, rr in enumerate(ref[i]["reasons"]):
                f = flips_kind.setdefault(rr["kind"], [0, 0])
                f[0] += rat["rep1"][j][k]["argued"] != rat["rep2"][j][k]["argued"]
                f[1] += 1
    res["flip_rep1_rep2_by_kind"] = {k: {"rate": round(v[0] / v[1], 4), "n": v[1]} for k, v in flips_kind.items()}
    Yall = np.vstack(allv)
    sj = float(np.sqrt(np.mean(Yall[:, 1:].var(1, ddof=1))))
    sj3 = float(np.sqrt(np.mean(Yall.var(1, ddof=1))))
    res["pooled"] = {"icc21_orig_rep1_rep2": round(icc21(Yall), 3), "icc21_rep1_rep2": round(icc21(Yall[:, 1:]), 3),
                     "sigma_j_rep": round(sj, 4), "sigma_j_all3": round(sj3, 4),
                     "mad_rep1_rep2": round(float(np.abs(Yall[:, 1] - Yall[:, 2]).mean()), 4)}
    # noise floor at n = 120
    n = 120
    sd_diff_j = np.sqrt(2 * sj3 ** 2 / n)
    res["noise_floor_n120"] = {"judge_only_sd_of_diff": round(float(sd_diff_j), 4),
                               "judge_only_mdd_80pct": round(float(2.80 * sd_diff_j), 4),
                               "basis": "sigma_j_all3 pooled over 4 systems"}
    # gaps on full n=120, total MDD, simulation
    gaps = {}
    rng = np.random.default_rng(SEED)
    hits = {s: [[h["argued"] for h in S[(s, i)]["reason_hits"]] for i in test] for s in [*SYSTEMS_Q1, "rv-noF"]}
    pflip["rv-noF"] = pflip["rv"]  # not re-scored; assumed equal to rv (pre-registered gap list includes it)
    B = 10000
    sims = {}
    for s in hits:
        pa, pn = pflip[s]
        lens = [len(x) for x in hits[s]]
        flat = np.array([v for x in hits[s] for v in x], bool)
        off = np.cumsum([0] + lens)
        cov_draws = np.empty((B, n))
        for b in range(B):
            u = rng.random(len(flat))
            new = np.where(flat, u >= pa, u < pn)
            cs = np.add.reduceat(new, off[:-1]) / np.array(lens)
            cov_draws[b] = cs
        sims[s] = cov_draws
    idx = rng.integers(0, n, (B, n))
    for a_, b_ in (("baseline", "v2"), ("baseline", "g8c"), ("baseline", "rv"), ("rv-noF", "rv")):
        d = macro(S, a_, test) - macro(S, b_, test)
        sim = np.take_along_axis(sims[a_] - sims[b_], idx, 1).mean(1)
        g = float(d.mean())
        gaps[f"{a_} - {b_}"] = {
            "gap": round(g, 4), "case_boot_ci95": boot(d), "sd_case_diff": round(float(d.std(ddof=1)), 4),
            "total_mdd_80pct": round(float(2.80 * d.std(ddof=1) / np.sqrt(n)), 4),
            "judge_share_of_var_d": round(float(2 * sj3 ** 2 / d.var(ddof=1)), 3),
            "rescore_sim_ci95": [round(float(np.percentile(sim, 2.5)), 4), round(float(np.percentile(sim, 97.5)), 4)],
            "rescore_sim_sign_preserved": round(float(np.mean(np.sign(sim) == np.sign(g))), 4),
            "exceeds_judge_mdd": abs(g) > 2.80 * sd_diff_j,
            "rescore_ci_excludes_0": bool(np.percentile(sim, 2.5) > 0 or np.percentile(sim, 97.5) < 0)}
        gaps[f"{a_} - {b_}"]["verdict"] = ("exceeds noise floor" if gaps[f"{a_} - {b_}"]["exceeds_judge_mdd"] and
                                           gaps[f"{a_} - {b_}"]["rescore_ci_excludes_0"] else
                                           "above MDD_j but not robust" if gaps[f"{a_} - {b_}"]["exceeds_judge_mdd"]
                                           else "within noise floor")
    res["gaps_n120"] = gaps
    # sign stability on the 40-case subsample
    st = {}
    for b_ in ("v2", "g8c", "rv"):
        st[f"baseline - {b_}"] = {r: round(res["systems"]["baseline"]["mean_cov"][r] - res["systems"][b_]["mean_cov"][r], 4)
                                  for r in ("orig", "rep1", "rep2")}
    res["gaps_subsample40"] = st
    # claim judge retest
    cj = {}
    for s in SYSTEMS_Q1:
        ids = [i for i in q1 if (i, s, "claims", 1) in R]
        o = np.array([S[(s, i)]["unsupported_rate"] for i in ids])
        p = np.array([R[(i, s, "claims", 1)]["unsupported_rate"] for i in ids])
        on = np.array([S[(s, i)]["n_unsupported"] for i in ids])
        pn_ = np.array([R[(i, s, "claims", 1)]["n_unsupported"] for i in ids])
        A, Bm = [], []
        for i in ids:
            c1, c2 = S[(s, i)]["claims"], R[(i, s, "claims", 1)]["claims"]
            used = set()
            for c in c1:
                t = toks(c["text"])
                best, bj = 0, None
                for j, d2 in enumerate(c2):
                    if j in used:
                        continue
                    t2 = toks(d2["text"])
                    if not t or not t2:
                        continue
                    sc = min(len(t & t2) / len(t), len(t & t2) / len(t2))
                    if sc > best:
                        best, bj = sc, j
                if bj is not None and best >= 0.6:
                    used.add(bj)
                    A.append(c["label"])
                    Bm.append(c2[bj]["label"])
        cj[s] = {"n": len(ids), "unsup_rate_orig": round(float(o.mean()), 4), "unsup_rate_rep": round(float(p.mean()), 4),
                 "icc21_unsup_rate": round(icc21(np.c_[o, p]), 3) if len(ids) > 2 else None,
                 "mad_unsup_rate": round(float(np.abs(o - p).mean()), 4),
                 "n_claims_orig": round(float(np.mean([S[(s, i)]["n_claims"] for i in ids])), 2),
                 "n_claims_rep": round(float(np.mean([R[(i, s, "claims", 1)]["n_claims"] for i in ids])), 2),
                 "icc21_n_unsupported": round(icc21(np.c_[on, pn_]), 3),
                 "matched_claims": len(A),
                 "match_share_of_orig": round(len(A) / max(1, sum(S[(s, i)]["n_claims"] for i in ids)), 3),
                 "agree_4class": round(float(np.mean([x == y for x, y in zip(A, Bm)])), 3) if A else None,
                 "kappa_4class": kappa(A, Bm) if A else None,
                 "agree_binary": round(float(np.mean([(x == "unsupported") == (y == "unsupported") for x, y in zip(A, Bm)])), 3) if A else None,
                 "kappa_binary": kappa([x == "unsupported" for x in A], [y == "unsupported" for y in Bm]) if A else None}
    res["claim_judge"] = cj
    # faithful coverage audit recomputed on rep1 cov + rep claims vs orig, same 40 cases
    fa = {}
    for s in SYSTEMS_Q1:
        ids = [i for i in q1 if (i, s, "claims", 1) in R and (i, s, "cov", 1) in R]
        def share(get):
            tot = un = 0
            for i in ids:
                r = get(i)
                tot += len(r["reason_hits"])
                un += len(docked(r))
            return round(un / tot, 4)
        fa[s] = {"rests_on_unsupported_orig": share(lambda i: S[(s, i)]),
                 "rests_on_unsupported_rep": share(lambda i: {"reason_hits": R[(i, s, "cov", 1)]["reason_hits"],
                                                               "claims": R[(i, s, "claims", 1)]["claims"]})}
    res["faithful_audit_reproduced"] = fa
    out["retest"] = res


SEV = {"TRUE": 0, "OVERSTATED": 1, "FALSE/FAB": 2, "CANNOT": 1.5}


def collapse(lbl, cannot_as="CANNOT"):
    if lbl in ("in_case_file", "true"):
        return "TRUE"
    if lbl == "overstated":
        return "OVERSTATED"
    if lbl == "cannot_judge" or lbl is None:
        return cannot_as
    return "FALSE/FAB"


def analyze_truth(ref, test, S, out):
    rows = q2_frames(S, test)
    T = {}
    for l in TRUTH.open():
        r = json.loads(l)
        for cid, v in r["labels"].items():
            T[(r["key"][0], cid)] = v["label"] if v else None
    for r in rows:
        r["l1"], r["l2"] = T.get((L1, r["cid"])), T.get((L2, r["cid"]))
    res = {"n_claims": len(rows), "missing_l1": sum(r["l1"] is None for r in rows),
           "missing_l2": sum(r["l2"] is None for r in rows)}
    # label distributions
    dist = {}
    for fr in "AB":
        for grp, syss in (("baseline", ["baseline"]), ("faithful", ["rag", "v2", "g8c", "rv"])):
            sub = [r for r in rows if r["frame"] == fr and r["system"] in syss]
            for lab in ("l1", "l2"):
                c = {k: sum(r[lab] == k for r in sub) for k in LABELS}
                dist[f"frame{fr}_{grp}_{lab}"] = {"n": len(sub), **c, "TRUE_share": round(
                    sum(collapse(r[lab]) == "TRUE" for r in sub) / max(1, len(sub)), 3)}
    res["label_distribution"] = dist
    both = [r for r in rows if r["l1"] and r["l2"]]
    res["l1_vs_l2"] = {"n": len(both), "agree_7": round(float(np.mean([r["l1"] == r["l2"] for r in both])), 3),
                       "kappa_7": kappa([r["l1"] for r in both], [r["l2"] for r in both]),
                       "agree_3": round(float(np.mean([collapse(r["l1"]) == collapse(r["l2"]) for r in both])), 3),
                       "kappa_3": kappa([collapse(r["l1"]) for r in both], [collapse(r["l2"]) for r in both]),
                       "agree_falsefab_binary": round(float(np.mean([(collapse(r["l1"]) == "FALSE/FAB") ==
                                                                     (collapse(r["l2"]) == "FALSE/FAB") for r in both])), 3),
                       "kappa_falsefab_binary": kappa([collapse(r["l1"]) == "FALSE/FAB" for r in both],
                                                      [collapse(r["l2"]) == "FALSE/FAB" for r in both]),
                       "confusion_l1_x_l2": {f"{a}|{b}": sum(collapse(r["l1"]) == a and collapse(r["l2"]) == b for r in both)
                                             for a in ("TRUE", "OVERSTATED", "FALSE/FAB", "CANNOT")
                                             for b in ("TRUE", "OVERSTATED", "FALSE/FAB", "CANNOT")}}
    # by claim kind (frame A baseline)
    bk = {}
    for r in rows:
        if r["frame"] == "A" and r["system"] == "baseline":
            d = bk.setdefault(r["kind"], {"n": 0, "TRUE": 0, "OVERSTATED": 0, "FALSE/FAB": 0, "CANNOT": 0})
            d["n"] += 1
            d[collapse(r["l1"])] += 1
    res["frameA_baseline_by_claim_kind_l1"] = bk
    # reason-level verdicts
    lab_of = {(r["system"], r["id"], r["text"]): r for r in rows if r["frame"] == "A"}

    def verdicts(s, i, lab="l1", agg="worst", cannot_as="CANNOT"):
        out_ = {}
        for k, q, m in docked(S[(s, i)]):
            cl = [collapse(lab_of[(s, i, c["text"])][lab], cannot_as) for c in m]
            out_[k] = (max if agg == "worst" else min)(cl, key=lambda x: SEV[x])
        return out_

    # hand validation
    hand = list(csv.DictReader(open(RES / "coverage_audit_handcheck.tsv"), delimiter="\t"))
    hmap = {"true_uncited": "TRUE", "overstated": "OVERSTATED", "fabricated": "FALSE/FAB"}
    hv = []
    for x in hand:
        i, k = HAND_MAP[x["item"]]
        assert i == x["id"]
        v1 = verdicts("baseline", i).get(k)
        v2 = verdicts("baseline", i, "l2").get(k)
        hv.append({"item": x["item"], "id": i, "reason_idx": k, "hand": hmap[x["verdict"]], "l1": v1, "l2": v2})
    res["hand_validation"] = {
        "items": hv,
        "l1_agree": round(float(np.mean([h["hand"] == h["l1"] for h in hv])), 3),
        "l1_kappa": kappa([h["hand"] for h in hv], [h["l1"] for h in hv]),
        "l2_agree": round(float(np.mean([h["hand"] == h["l2"] for h in hv])), 3),
        "l2_kappa": kappa([h["hand"] for h in hv], [h["l2"] for h in hv]),
        "l1_agree_binary_falsefab": round(float(np.mean([(h["hand"] == "FALSE/FAB") == (h["l1"] == "FALSE/FAB")
                                                         for h in hv])), 3),
        "l1_agree_true_vs_not": round(float(np.mean([(h["hand"] == "TRUE") == (h["l1"] == "TRUE") for h in hv])), 3),
        "confusion_hand_x_l1": {f"{a}|{b}": sum(h["hand"] == a and h["l1"] == b for h in hv)
                                for a in ("TRUE", "OVERSTATED", "FALSE/FAB") for b in ("TRUE", "OVERSTATED", "FALSE/FAB", "CANNOT")}}
    # decomposed coverage
    def decompose(s, lab="l1", agg="worst", cannot_as="CANNOT"):
        per = {k: [] for k in ("not_argued", "placeholder", "verifiable", "TRUE", "OVERSTATED", "FALSE/FAB", "CANNOT")}
        for i in test:
            r = S[(s, i)]
            v = verdicts(s, i, lab, agg, cannot_as)
            n = len(r["reason_hits"])
            cnt = dict.fromkeys(per, 0)
            for k, h_ in enumerate(r["reason_hits"]):
                if not h_["argued"]:
                    cnt["not_argued"] += 1
                elif PH.search(h_["letter_quote"] or ""):
                    cnt["placeholder"] += 1
                elif k in v:
                    cnt[v[k]] += 1
                else:
                    cnt["verifiable"] += 1
            for k in per:
                per[k].append(cnt[k] / n)
        per = {k: np.array(v) for k, v in per.items()}
        per["truthful"] = per["verifiable"] + per["TRUE"]
        per["coverage"] = 1 - per["not_argued"]
        return per

    dec = {}
    variants = {"primary_l1_worst": ("l1", "worst", "CANNOT"), "l2_worst": ("l2", "worst", "CANNOT"),
                "l1_best": ("l1", "best", "CANNOT"), "l1_cannot_as_false": ("l1", "worst", "FALSE/FAB")}
    for vn, (lab, agg, ca) in variants.items():
        P = {s: decompose(s, lab, agg, ca) for s in SYSTEMS_Q2}
        dv = {s: {k: {"mean": round(float(v.mean()), 4), "ci95": boot(v)} for k, v in P[s].items()} for s in P}
        diffs = {}
        for s in SYSTEMS_Q2[1:]:
            for m in ("coverage", "truthful", "verifiable"):
                d = P["baseline"][m] - P[s][m]
                diffs[f"baseline - {s} | {m}"] = {"diff": round(float(d.mean()), 4), "ci95": boot(d)}
        dec[vn] = {"by_system": dv, "paired": diffs}
    res["decomposed_coverage"] = dec
    # docked reasons by reason kind (baseline, primary)
    rk = {}
    for i in test:
        for k, v in verdicts("baseline", i).items():
            kd = ref[i]["reasons"][k]["kind"]
            d = rk.setdefault(kd, {"n": 0, "TRUE": 0, "OVERSTATED": 0, "FALSE/FAB": 0, "CANNOT": 0})
            d["n"] += 1
            d[v] += 1
    res["baseline_docked_reasons_by_kind_l1"] = rk
    out["truth"] = res


def analyze_matcher(out):
    p = RES / "coverage_audit_matcher_check.tsv"
    rows = list(csv.DictReader(p.open(), delimiter="\t"))
    v = [r["verdict"] for r in rows if r["verdict"]]
    if v:
        out["matcher"] = {"n": len(v), **{k: v.count(k) for k in ("yes", "partial", "no")},
                          "precision_yes_or_partial": round((v.count("yes") + v.count("partial")) / len(v), 3),
                          "precision_yes": round(v.count("yes") / len(v), 3)}


# openFDA hits judged by hand (agent) to be the wrong product: the search matched a non-drug word or a device case
FDA_SPURIOUS = {"EI24-41494", "MN24-41815", "MN24-42320", "MN25-44047", "MN25-46222", "MN25-44585"}


def analyze_fda(ref, test, S, out):
    if not FDA.exists():
        return
    rows = {r["cid"]: r for r in q2_frames(S, test)}
    recs = [json.loads(l) for l in FDA.open()]
    ok = [r for r in recs if r["label_found"] and r["key"][1] not in FDA_SPURIOUS]
    tc = {cid: v for r in ok for cid, v in r.get("token_containment", {}).items()}
    res = {"letters_with_docked_fda_claim": len(recs), "letters_with_correct_label": len(ok),
           "spurious_label_letters": sorted(FDA_SPURIOUS)}
    per = {}
    for s in SYSTEMS_Q2:
        allc = [c for c, x in rows.items() if x["frame"] == "A" and x["system"] == s and FDA_RX.search(x["text"])]
        per[s] = {"docked_fda_regex_claims": len(allc), "with_correct_label": sum(c in tc for c in allc),
                  "label_token_containment_ge_0.5": sum(tc.get(c, 0) >= 0.5 for c in allc)}
    res["claims"] = per
    if any(r.get("results") for r in recs):
        res["llm_support"] = {cid: v["supported"] for r in recs for cid, v in r["results"].items()}
    key = {(x["system"], x["id"], x["text"]): c for c, x in rows.items() if x["frame"] == "A"}
    rk = {}
    for i in test:
        for k, q, m in docked(S[("baseline", i)]):
            kd = ref[i]["reasons"][k]["kind"]
            d = rk.setdefault(kd, {"docked": 0, "any_claim_with_label": 0, "all_docking_claims_label_tc_ge_0.5": 0})
            d["docked"] += 1
            cids = [key[("baseline", i, c["text"])] for c in m]
            d["any_claim_with_label"] += any(c in tc for c in cids)
            d["all_docking_claims_label_tc_ge_0.5"] += all(tc.get(c, 0) >= 0.5 for c in cids)
    res["baseline_docked_reasons_by_kind"] = rk
    out["fda"] = res


def cmd_analyze(a):
    ref, cases, test, S, L = load()
    out = {"prereg_sha1": prereg_sha(), "spend_usd_study": round(spend(), 4)}
    if RETEST.exists():
        analyze_retest(ref, test, S, out)
    if TRUTH.exists():
        analyze_truth(ref, test, S, out)
    analyze_matcher(out)
    analyze_fda(ref, test, S, out)
    for k in ("retest", "truth", "fda", "matcher"):
        if k in out:
            json.dump({"prereg_sha1": out["prereg_sha1"], "spend_usd_study": out["spend_usd_study"], k: out[k]},
                      open(RES / f"coverage_audit_{k}.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("truth",)}, indent=1, default=float)[:6000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "retest", "truth", "fda", "analyze"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="both", choices=["both", "l1", "l2"])
    ap.add_argument("--llm", action="store_true", help="fda: also run the L1 support check (costs credit)")
    a = ap.parse_args()
    {"sample": cmd_sample, "retest": cmd_retest, "truth": cmd_truth, "fda": cmd_fda, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
