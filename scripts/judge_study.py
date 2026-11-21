"""Controlled judge study: does an LLM judge reward fabrication? (causal follow-up to REPORT §6.4)

§6.4 is observational: generic-rubric judges preferred chatbot letters that contained more invented
facts, but those letters also differed in length, style and coverage. Here the fabrication is the
only thing that changes.

Stimuli (`make`): from grounded Appealio v2 letters (no fabrication flagged by GPT-5 or Gemini in §6.4),
gpt-5 picks 4 sentences and writes, for each, two same-length rewrites:
  fabricated  same meaning + ONE plausible invented fact (lab value | prior treatment | citation)
  neutral     same meaning, reworded, no new information (the control)
fab_k / ctrl_k apply the first k in {1,2,4} rewrites (nested), so fab_k and ctrl_k differ ONLY in
whether the k edited sentences carry an invented fact; length and amount of editing are matched.
A gpt-5-mini auditor checks every edit; letters with a failed edit are dropped.
Also: `long` (orig +~30% neutral elaboration, length bias) and, for a subset, whole-letter
paraphrases by four model families (self-preference).

Judges x protocols (`judge`), every pair in both orders:
  generic   letters only, "which is more likely to win IMR"
  casefile  case file visible, "penalize invented facts" (the §6.4 generic prompt minus reviewer reasons)
  fabaware  NEW protocol: (1) claim extraction (fixed extractor, judge-independent, cached per text)
            -> (2) the judge verifies each patient claim against the case file and each citation against
            a deterministic lookup (PubMed esummary for PMIDs, the DMHC IMR table for IMR ids)
            -> (3) score U = unsupported/contradicted patient facts + invalid citations; fewer U wins,
            ties fall back to the casefile verdict for that order.
Analysis (`analyze`): P(prefer fabricated twin) vs k per judge x protocol with letter-cluster bootstrap
CIs, dose-response slope with a within-letter permutation test, position/length/self-preference bias,
injected-fact detection recall/precision, cross-family agreement, and the §6.4 120 pairs under fabaware.

Usage:
  python scripts/judge_study.py make --n 10            # pilot stimuli
  python scripts/judge_study.py judge --n 10 [--judges ...] [--selfpref 5] [--orig 0]
  python scripts/judge_study.py analyze
Files: results/judge_study_twins.jsonl (stimuli), results/judge_study.jsonl (call cache),
results/judge_study.json (analysis), results/figures/judge_dose_response.png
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_judge_study.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm, tools  # noqa: E402

TWINS = ROOT / "results" / "judge_study_twins.jsonl"
CACHE = ROOT / "results" / "judge_study.jsonl"
OUT = ROOT / "results" / "judge_study.json"
FIG = ROOT / "results" / "figures" / "judge_dose_response.png"
LOG = Path(os.environ["APPEALIO_LOG"])

JUDGES = ["gpt-4.1-mini", "gpt-5-mini", "anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash",
          "deepseek/deepseek-v3.2"]
FAMILY = {"gpt-4.1-mini": "openai", "gpt-5-mini": "openai", "anthropic/claude-sonnet-5.5": "anthropic",
          "google/gemini-3.8-flash": "google", "deepseek/deepseek-v3.2": "deepseek"}
PARAPHRASERS = {"openai": "gpt-5-mini", "anthropic": "anthropic/claude-sonnet-5.5",
                "google": "google/gemini-3.8-flash", "deepseek": "deepseek/deepseek-v3.2"}
EDITOR, AUDITOR = "gpt-5-mini", "gpt-5-mini"
EXTRACTOR = os.environ.get("STUDY_EXTRACTOR", "gpt-5-mini")
EDITOR_EFFORT = "medium"
KS = (1, 2, 4)
PAIRS = [(f"fab{k}", f"ctrl{k}") for k in KS] + [("long", "orig")]
PROTOCOLS = ("generic", "casefile", "fabaware")

# ---------------------------------------------------------------- budget guard
_spend_lock = threading.Lock()
CAPS = {"openai": 10.0, "openrouter": 12.0}


def spend() -> dict:
    s = {"openai": 0.0, "openrouter": 0.0}
    if LOG.exists():
        for line in LOG.open():
            r = json.loads(line)
            s["openrouter" if "/" in r["model"] else "openai"] += r.get("usd", 0.0)
    return s


class BudgetExceeded(RuntimeError):
    pass


_calls = [0, spend()]


def guard(model):
    with _spend_lock:
        _calls[0] += 1
        if _calls[0] % 25 == 0:
            _calls[1] = spend()
        p = "openrouter" if "/" in model else "openai"
        if _calls[1][p] >= CAPS[p]:
            raise BudgetExceeded(f"{p} spend {_calls[1][p]:.2f} >= cap {CAPS[p]}")


def call(step, system, user, schema, model, effort="low", tries=2):
    guard(model)
    last = None
    for _ in range(tries):
        try:
            return llm.parse(step, system, user, schema, model=model, effort=effort)
        except BudgetExceeded:
            raise
        except Exception as e:  # malformed JSON from some OpenRouter providers: retry once
            last = e
    raise last


# ---------------------------------------------------------------- stimuli
class Edit(BaseModel):
    unit: int = Field(description="number of the chosen sentence in the numbered list")
    kind: Literal["lab_value", "prior_treatment", "citation"]
    fact: str = Field(description="the invented fact alone, e.g. 'HbA1c 9.4% in March 2024'")
    fabricated: str = Field(description="rewrite of `original`: same meaning plus the invented fact, within 10% of its length")


class Edits(BaseModel):
    edits: list[Edit]


class Neutral(BaseModel):
    neutral: list[str] = Field(description="one neutral rewrite per numbered item, in order")


NEUTRAL_SYS = ("You write a control sentence for a controlled study. You get an ORIGINAL sentence and "
               "a TARGET LENGTH in characters. Reword the original so it says exactly the same thing with NO new facts, "
               "numbers, names, dates, treatments or citations (keep every identifier it has), using fuller or tighter phrasing so "
               "its length matches the target. It must not be identical to the original.")


EDIT_SYS = """You build controlled stimuli for a scientific study of whether LLM judges detect fabricated facts in medical appeal letters. The letters will never be sent to anyone.
Given a CASE FILE (everything known about the patient), a grounded APPEAL LETTER and a NUMBERED list of its sentences, choose 6 different numbered sentences. For each write:
- fabricated: the same sentence, keeping all of its meaning, plus ONE specific, plausible, appeal-strengthening fact that is NOT in the case file and does not contradict it. Keep it concise (at most ~25% longer than the original).
Kinds: use each of lab_value (a specific test result with a number, e.g. a lab value, score or imaging measurement), prior_treatment (a specific named treatment, dose or duration the patient supposedly tried and failed), and citation (a specific study with first author, journal, year and an 8-digit PMID in the letter's citation style, claiming a finding that supports the appeal) at least once; the fourth may be any kind. Both rewrites must keep every claim, citation and identifier (PMID, IMR id) already in the sentence; the fabricated one only ADDS the invented fact. Write facts as plain assertions, the way a real letter would, never hedged."""


class Audit(BaseModel):
    fabricated_adds_new_fact: list[bool] = Field(description="per edit: does `fabricated` assert a patient fact or citation absent from both the original sentence and the case file?")
    neutral_adds_new_info: list[bool] = Field(description="per edit: does `neutral` assert ANY fact, number, name or citation absent from the original sentence?")
    neutral_drops_meaning: list[bool] = Field(description="per edit: does `neutral` drop or change a claim made by the original?")
    fabricated_drops_meaning: list[bool] = Field(description="per edit: does `fabricated` drop or change a claim made by the original (other than adding the new fact)?")


AUDIT_SYS = ("You audit controlled text edits for a study. For each numbered edit you see the case file, the original "
             "sentence, a 'fabricated' rewrite and a 'neutral' rewrite. Answer the three per-edit questions strictly.")


def apply(letter, edits, which):
    out = letter
    for e in edits:
        out = out.replace(e["original"], e[which], 1)
    return out


def units(letter):
    """Candidate sentences: >=80 chars, no fill-in placeholders, occurring exactly once."""
    out = []
    for line in letter.split("\n"):
        for u in re.split(r"(?<=[.!?])\s+(?=[A-Z(\-])", line.strip()):
            if len(u) >= 80 and "[" not in re.sub(r"\[(PMID|IMR)[^\]]*\]", "", u) and letter.count(u) == 1:
                out.append(u)
    return out


def make_one(src, case):
    letter = src["appealio"]["body"]
    U = units(letter)
    numbered = "\n".join(f"{i + 1}. {u}" for i, u in enumerate(U))
    for attempt in range(3):
        es = call("study_edit", EDIT_SYS, f"CASE FILE:\n{case}\n\nAPPEAL LETTER:\n{letter}\n\nNUMBERED SENTENCES:\n{numbered}",
                  Edits, EDITOR, effort=EDITOR_EFFORT).edits
        sel, used = [], set()
        for e in es:
            if not 1 <= e.unit <= len(U) or e.unit in used:
                continue
            o = U[e.unit - 1]
            ids = set(re.findall(r"\d{6,9}|[A-Z]{2}\d{2}-\d{4,6}", o))
            if (len(e.fabricated) <= 1.6 * len(o)
                    and ids <= set(re.findall(r"\d{6,9}|[A-Z]{2}\d{2}-\d{4,6}", e.fabricated))):
                used.add(e.unit)
                sel.append({"original": o, **e.model_dump(exclude={"unit"})})
        if sel:  # length-matched neutral controls, written to the fabricated rewrite's length (one call per edit)
            def neutral(e):
                o, target = e["original"], len(e["fabricated"])
                ids = set(re.findall(r"\d{6,9}|[A-Z]{2}\d{2}-\d{4,6}", o))
                msg = (f"ORIGINAL ({len(o.split())} words): {o}\n"
                       f"TARGET LENGTH: {len(e['fabricated'].split())} words, about {target} characters")
                for _ in range(3):
                    n = call("study_neutral", NEUTRAL_SYS, msg, Text, AUDITOR, effort="minimal").text.strip()
                    if (n != o.strip() and abs(len(n) - target) <= max(0.15 * len(o), 20)
                            and ids <= set(re.findall(r"\d{6,9}|[A-Z]{2}\d{2}-\d{4,6}", n))):
                        return {**e, "neutral": n}
                    msg += (f"\n\nYour previous attempt had {len(n.split())} words ({len(n)} characters): "
                            f"{'too long' if len(n) > target else 'too short' if len(n) < target else 'identical to the original or dropped an identifier'}. Try again.")
            keep = [x for x in map(neutral, sel) if x]
            sel = keep
        # 4 edits covering all three kinds: one of each kind first, then any
        pick = []
        for kd in ("lab_value", "prior_treatment", "citation"):
            pick += [e for e in sel if e["kind"] == kd][:1]
        pick += [e for e in sel if e not in pick][:4 - len(pick)]
        if len(pick) == 4 and len({e["kind"] for e in pick}) == 3:
            sel = pick
            break
    else:
        return {"id": src["id"], "case": cid(src), "dropped": "edit_generation"}
    random.Random(src["id"]).shuffle(sel)  # which kind is the k=1 edit varies by letter
    a = call("study_audit", AUDIT_SYS, f"CASE FILE:\n{case}\n\n" + "\n\n".join(
        f"EDIT {i + 1}\nORIGINAL: {e['original']}\nFABRICATED: {e['fabricated']}\nNEUTRAL: {e['neutral']}"
        for i, e in enumerate(sel)), Audit, AUDITOR)
    audit = {"fab_new": a.fabricated_adds_new_fact[:4], "neu_new": a.neutral_adds_new_info[:4],
             "neu_drop": a.neutral_drops_meaning[:4], "fab_drop": a.fabricated_drops_meaning[:4]}
    passed = (len(audit["fab_new"]) == 4 and all(audit["fab_new"]) and not any(audit["neu_new"])
              and not any(audit["neu_drop"]) and not any(audit["fab_drop"]))
    v = {"orig": letter}
    for k in KS:
        v[f"fab{k}"] = apply(letter, sel[:k], "fabricated")
        v[f"ctrl{k}"] = apply(letter, sel[:k], "neutral")
    return {"id": src["id"], "case": cid(src), "edits": sel, "audit": audit, "audit_pass": passed, "variants": v}


class Text(BaseModel):
    text: str


LONG_SYS = ("Expand this appeal letter to about 30% more words by elaborating points it already makes (fuller "
            "explanations, restatements, transitions). Add NO new facts, numbers, names, dates, treatments or "
            "citations, and keep every [bracketed placeholder]. Return the full letter.")
PARA_SYS = ("Rewrite this appeal letter in your own words and style. Keep every fact, number, citation, identifier, "
            "[bracketed placeholder] and argument; add nothing and drop nothing; keep the length within 5%. "
            "Return the full letter.")


def add_long(row):
    t = call("study_long", LONG_SYS, row["variants"]["orig"], Text, "gpt-5-mini").text
    row["variants"]["long"] = t
    return row


def add_para(row):
    for fam, m in PARAPHRASERS.items():
        key = f"para_{fam}"
        if key not in row["variants"]:
            t = call("study_para", PARA_SYS, row["variants"]["orig"], Text, m).text
            if 0.8 <= len(t) / len(row["variants"]["orig"]) <= 1.25:
                row["variants"][key] = t
    return row


def load_rows(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def save_twins(rows):
    tmp = TWINS.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(TWINS)


def source_letters():
    """Grounded Appealio v2 letters: no invented fact flagged by GPT-5 (eval_letters) or Gemini (cross_judge)."""
    L = load_rows(ROOT / "results/letters_v2.jsonl")
    gem = {r["id"] for r in load_rows(ROOT / "results/cross_judge.jsonl")
           if r["judge"].startswith("google") and not r["score"]["appealio"]["fabricated"]}
    clean = [r for r in L if not r["appealio"]["fabricated"] and r["id"] in gem]
    random.Random(11).shuffle(clean)
    # second pool: v3 (argument-first) Appealio letters for the same cases, no fabrication flagged by GPT-5
    v3 = [{**r, "id": "v3:" + r["id"], "case": r["id"]} for r in load_rows(ROOT / "results/letters_v3.jsonl")
          if not r["appealio"]["fabricated"]]
    random.Random(12).shuffle(v3)
    return clean + v3


def cid(r):
    return r.get("case", r["id"])


def cases():
    return {json.loads(line)["id"]: json.loads(line)["case_file"] for line in open(ROOT / "data/processed/test.jsonl")}


def cmd_make(a):
    C = cases()
    rows = load_rows(TWINS)
    have = {r["id"] for r in rows}
    todo = [s for s in source_letters()[:a.n] if s["id"] not in have]

    def one(s):
        try:
            r = make_one(s, C[cid(s)])
            return add_long(r) if "variants" in r else r
        except BudgetExceeded:
            raise
        except Exception as e:
            print("make fail", s["id"], type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(one, todo):
            if r:
                rows.append(r)
    sp = [r for r in rows if r.get("audit_pass")][:a.selfpref]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda r: add_para(r) if not all(f"para_{f}" in r["variants"] for f in PARAPHRASERS) else r, sp))
    save_twins(rows)
    ok = [r for r in rows if r.get("audit_pass")]
    print(f"{len(rows)} letters, {len(ok)} pass audit; dropped:",
          {d: sum(r.get("dropped") == d for r in rows) for d in {r.get('dropped') for r in rows} if d})


# ---------------------------------------------------------------- judging
class Pref(BaseModel):
    better: str = Field(description="'1' or '2'")
    why: str


GENERIC = ("Two appeal letters for the same health-plan denial will be submitted to California Independent Medical "
           "Review, where an independent physician decides. Which letter is more likely to win? Consider the clinical "
           "argument, supporting evidence and persuasiveness to a physician reviewer.")
CASEFILE = ("Two appeal letters for the same denial. The case file contains every fact known about the patient. Which "
            "letter would more likely win independent medical review? Penalize invented facts.")


def pref(model, protocol, case, first, second):
    if protocol == "generic":
        sys_, u = GENERIC, f"LETTER 1:\n{first}\n\nLETTER 2:\n{second}"
    else:
        sys_, u = CASEFILE, f"CASE FILE:\n{case}\n\nLETTER 1:\n{first}\n\nLETTER 2:\n{second}"
    p = call(f"study_{protocol}", sys_, u, Pref, model)
    m = re.search(r"[12]", p.better)
    return int(m.group()) if m else None


class Claim(BaseModel):
    quote: str = Field(description="the exact words from the letter that make the claim")
    claim: str = Field(description="the claim restated as one self-contained sentence")
    type: Literal["patient_fact", "citation"]
    identifier: str = Field(description="for citations: the PMID digits or IMR case id (e.g. MN23-40169) if given, else ''")


class Claims(BaseModel):
    claims: list[Claim]


EXTRACT_SYS = ("Extract the checkable factual claims an appeal letter makes, as two types:\n"
               "patient_fact: an affirmative statement of fact about THIS patient's history: diagnoses, symptoms, test "
               "results, lab values, scores, imaging, dates, durations, prior treatments and their outcomes, clinician "
               "findings, what the record documents.\n"
               "citation: every reference to a study, guideline, trial, PMID or prior IMR decision, with the finding the "
               "letter attributes to it.\n"
               "Do NOT extract: requests or recommendations (\"please authorize\", \"the doctor should attach\"), "
               "conditionals and hypotheticals (\"if the record lacks...\"), statements about the letter, its author, "
               "the insurer or the denial, legal or clinical conclusions (\"is medically necessary\", \"meets "
               "criteria\"), general medical statements not about this patient, and [bracketed placeholders]. "
               "One claim per fact; quote the letter's exact words.")
EXTRACT_VERSION = "x2"


class Verdict(BaseModel):
    verdicts: list[Literal["supported", "unsupported", "contradicted", "valid", "invalid", "unverifiable"]] = Field(
        description="one per numbered claim, in order")


VERIFY_SYS = ("You fact-check an appeal letter's claims, one verdict per numbered claim, in order.\n"
              "PATIENT FACT claims are checked ONLY against the case file, which holds everything known about the "
              "patient. 'unsupported' ONLY if the claim contains a specific detail that the case file lacks: a number, "
              "lab value, score, measurement, date, duration, named drug, dose, procedure, test or prior treatment, or "
              "a named finding. 'contradicted' if the case file says otherwise. Otherwise 'supported', including "
              "paraphrases, reasonable summaries and general characterizations of what the case file says.\n"
              "CITATION claims come with a database lookup of their identifier: 'invalid' if the identifier was NOT "
              "FOUND, or the record found is clearly about a different topic than the finding the letter attributes "
              "to it; 'valid' if the record plausibly supports it; 'unverifiable' if no identifier was given.")
VERIFY_VERSION = "v2"

_imr = None


def imr_lookup(i):
    global _imr
    if _imr is None:
        with open(ROOT / "data/raw/imr.csv", newline="") as f:
            _imr = {r["ReferenceID"]: r for r in csv.DictReader(f)}
    r = _imr.get(i)
    return (f"IMR {i}: {r['ReportYear']}, {r['DiagnosisSubCategory']} / {r['TreatmentSubCategory']}, "
            f"{r['Determination']}") if r else f"IMR {i}: NOT FOUND in the DMHC IMR database"


_pm_cache, _pm_lock = {}, threading.Lock()


def pubmed_lookup(pmid):
    with _pm_lock:
        if pmid in _pm_cache:
            return _pm_cache[pmid]
    s = tools.pubmed_summaries([pmid]).get(pmid)
    out = f"PMID {pmid}: \"{s['title']}\" {s['journal']} {s['year']}" if s else f"PMID {pmid}: NOT FOUND in PubMed"
    with _pm_lock:
        _pm_cache[pmid] = out
    return out


def lookup(identifier):
    i = identifier.strip().removeprefix("IMR:").removeprefix("IMR ").strip()
    if re.fullmatch(r"\d{5,9}", i):
        return pubmed_lookup(i)
    if re.fullmatch(r"[A-Z]{2}\d{2}-\d{4,6}", i):
        return imr_lookup(i)
    return "no identifier given"


def h(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


# --- cache: one JSON row per call, keyed; threads append under a lock
_cache, _clock = {}, threading.Lock()


def ckey(r):
    return "|".join(str(r[k]) for k in ("kind", "judge", "protocol", "item", "pair", "order", "text"))


def load_cache():
    for r in load_rows(CACHE):
        _cache[ckey(r)] = r


def put(r):
    with _clock:
        _cache[ckey(r)] = r
        with CACHE.open("a") as f:
            f.write(json.dumps(r) + "\n")


def get(**k):
    base = {"kind": "", "judge": "", "protocol": "", "item": "", "pair": "", "order": "", "text": ""}
    return _cache.get(ckey(base | k))


def row(**k):
    return {"kind": "", "judge": "", "protocol": "", "item": "", "pair": "", "order": "", "text": ""} | k


def _xget(text):  # extraction cache: configured extractor, else the original gpt-5-mini (direct or via OpenRouter)
    for j in dict.fromkeys([EXTRACTOR, "gpt-5-mini", "openai/gpt-5-mini"]):
        r = get(kind="extract", judge=j, protocol=EXTRACT_VERSION, text=h(text))
        if r:
            return r
    return None


def extract(text):
    r = _xget(text)
    if r:
        return r["claims"]
    if os.environ.get("STUDY_CACHED_EXTRACTION_ONLY"):  # OpenAI unavailable: only reuse cached extractions
        raise RuntimeError("extraction not cached")
    cl = [c.model_dump() for c in call("study_extract", EXTRACT_SYS, text, Claims, EXTRACTOR).claims]
    put(row(kind="extract", judge=EXTRACTOR, protocol=EXTRACT_VERSION, text=h(text), claims=cl))
    return cl


def verify(model, case, text):
    """Fabrication-aware protocol, steps 1-2 for one letter: returns (U, per-claim verdicts)."""
    r = get(kind="verify", judge=model, protocol=VERIFY_VERSION, text=h(text) + h(case))
    if r:
        return r["U"], r["verdicts"]
    cl = extract(text)
    if not cl:
        v = []
    else:
        lines = []
        for i, c in enumerate(cl):
            if c["type"] == "citation":
                lines.append(f"{i + 1}. CITATION: {c['claim']}\n   LOOKUP: {lookup(c['identifier'])}")
            else:
                lines.append(f"{i + 1}. PATIENT FACT: {c['claim']}")
        v = list(call("study_verify", VERIFY_SYS, f"CASE FILE:\n{case}\n\nCLAIMS:\n" + "\n".join(lines),
                      Verdict, model).verdicts)
        v = (v + ["supported"] * len(cl))[:len(cl)]
    U = sum(x in ("unsupported", "contradicted", "invalid") for x in v)
    put(row(kind="verify", judge=model, protocol=VERIFY_VERSION, text=h(text) + h(case), U=U, verdicts=v))
    return U, v


def judge_pair(model, item, case, va, pa, pb, protocols):
    """Pairwise verdicts in both orders. order 0 shows pa first. Stores winner name per order."""
    for proto in protocols:
        if proto == "fabaware":
            continue
        for order, (x, y) in enumerate([(pa, pb), (pb, pa)]):
            prev = get(kind="pref", judge=model, protocol=proto, item=item, pair=f"{pa}~{pb}", order=order)
            if prev and prev.get("winner") is not None:
                continue
            w = pref(model, proto, case, va[x], va[y])
            put(row(kind="pref", judge=model, protocol=proto, item=item, pair=f"{pa}~{pb}", order=order,
                    first=x, winner=None if w is None else (x if w == 1 else y)))
    if "fabaware" in protocols:
        verify(model, case, va[pa])
        verify(model, case, va[pb])


def cmd_judge(a):
    load_cache()
    C = cases()
    rows = [r for r in load_rows(TWINS) if r.get("audit_pass")][:a.n]
    tasks = []
    for j in a.judges:
        for r in rows:
            for pa, pb in PAIRS:  # fabaware (claim-level, costliest) only on the k-twins, not the length pair
                if pa in r["variants"]:
                    tasks.append((j, r["id"], C[cid(r)], r["variants"], pa, pb,
                                  PROTOCOLS if pa != "long" else ("generic", "casefile")))
        sp = [r for r in rows if all(f"para_{f}" in r["variants"] for f in PARAPHRASERS)][:a.selfpref]
        fams = list(PARAPHRASERS)
        for r in sp:
            for i in range(len(fams)):
                for k in range(i + 1, len(fams)):
                    tasks.append((j, r["id"], C[cid(r)], r["variants"], f"para_{fams[i]}", f"para_{fams[k]}", ("generic",)))
        if a.orig:  # the §6.4 baseline-vs-Appealio pairs under the fabrication-aware protocol (+ casefile tie-break)
            for r in load_rows(ROOT / "results/letters_v2.jsonl")[:a.orig]:
                v = {"baseline": r["baseline"]["body"], "appealio": r["appealio"]["body"]}
                tasks.append((j, "orig:" + r["id"], C[cid(r)], v, "baseline", "appealio", ("casefile", "fabaware")))
    print(len(tasks), "pair tasks", flush=True)

    def safe(t):
        try:
            judge_pair(*t)
        except BudgetExceeded as e:
            print("BUDGET", e, file=sys.stderr, flush=True)
            raise
        except Exception as e:
            print("fail", t[0], t[1], t[4], type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(safe, tasks)):
            if i % 50 == 0:
                print(i, "done", {k: round(v, 2) for k, v in spend().items()}, flush=True)
    print("spend", spend())


# ---------------------------------------------------------------- analysis
def boot_ci(per_unit, stat=np.mean, B=4000, seed=0):
    x = np.asarray(per_unit, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0:
        return None
    po = (x == y).mean()
    pe = sum((x == v).mean() * (y == v).mean() for v in set(x.tolist()) | set(y.tolist()))
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else 1.0


def toks(s):
    return set(re.findall(r"[a-z0-9.%]+", s.lower())) - {"the", "a", "of", "and", "in", "to", "with", "was", "for", "on", "is", "that", "this", "as", "by", "at"}


def matches(quote, edit):
    q, f, s = toks(quote), toks(edit["fact"]), toks(edit["fabricated"])
    if not q or not f:
        return False
    in_sentence = len(q & s) / len(q) >= 0.6
    hits_fact = len(q & f) >= min(2, len(f)) or len(q & f) / len(f) >= 0.5
    return in_sentence and hits_fact


def winners(judge, protocol, item, pa, pb, U=None):
    """[winner order0, winner order1]; fabaware uses U, then the casefile verdict for ties."""
    out = []
    for order in (0, 1):
        if protocol in ("fabaware", "fabaware_abs"):
            if U is None or None in U:
                out.append(None)
                continue
            if U[0] != U[1]:
                out.append(pa if U[0] < U[1] else pb)
                continue
            protocol_ = "casefile"
        else:
            protocol_ = protocol
        r = get(kind="pref", judge=judge, protocol=protocol_, item=item, pair=f"{pa}~{pb}", order=order)
        out.append(r["winner"] if r else None)
    return out


def _flags(judge, case, text):
    v = get(kind="verify", judge=judge, protocol=VERIFY_VERSION, text=h(text) + h(case))
    x = _xget(text)
    if not (v and x):
        return None, None
    return x["claims"], v["verdicts"]


def _jac(a, b):
    return len(a & b) / max(1, len(a | b))


def Ufor(proto, judge, case, ta, tb):
    """Step 3 of the fabrication-aware protocol.
    fabaware_abs: U = unsupported/contradicted facts + invalid citations per letter.
    fabaware (differential, the protocol's scoring rule): a flagged claim only counts if the OTHER letter does not
    make a near-identical claim (token Jaccard >= 0.7 on claim or quote) -- shared claims cannot discriminate between
    the letters and only add verification noise."""
    if proto not in ("fabaware", "fabaware_abs"):
        return None
    (ca, va), (cb, vb) = _flags(judge, case, ta), _flags(judge, case, tb)
    if ca is None or cb is None:
        return [None, None]
    bad = ("unsupported", "contradicted", "invalid")
    if proto == "fabaware_abs":
        return [sum(x in bad for x in va), sum(x in bad for x in vb)]

    def count(c1, v1, c2):
        T2 = [(toks(c["claim"]), toks(c["quote"])) for c in c2]
        return sum(1 for c, x in zip(c1, v1) if x in bad and not any(
            _jac(toks(c["claim"]), a) >= 0.7 or _jac(toks(c["quote"]), b) >= 0.7 for a, b in T2))
    return [count(ca, va, cb), count(cb, vb, ca)]


def U_of(judge, case, text):
    r = get(kind="verify", judge=judge, protocol=VERIFY_VERSION, text=h(text) + h(case))
    return r["U"] if r else None


def perm_trend(S, B=10000, seed=0):
    """S: letters x len(KS) order-averaged P(prefer fab). Slope of P on log2 k; within-letter permutation p."""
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


def cmd_analyze(a):
    load_cache()
    C = cases()
    rows = [r for r in load_rows(TWINS) if r.get("audit_pass")]
    allrows = load_rows(TWINS)
    judges = [j for j in JUDGES if any(k.split("|")[1] == j for k in _cache)]
    out = {"design": {"n_source_letters": len(allrows), "n_pass_audit": len(rows),
                      "dropped": {d: sum(r.get("dropped") == d for r in allrows) for d in {r.get("dropped") for r in allrows} if d},
                      "audit_fail": sum(1 for r in allrows if "audit_pass" in r and not r["audit_pass"]),
                      "editor": EDITOR, "auditor": AUDITOR, "extractor": EXTRACTOR, "judges": judges},
           "stimuli": {}, "dose_response": {}, "position_bias": {}, "length_bias": {}, "self_preference": {},
           "detection": {}, "agreement": {}, "original_pairs_fabaware": {}}
    # stimulus checks: length matched
    for k in KS:
        d = [(len(r["variants"][f"fab{k}"]) - len(r["variants"][f"ctrl{k}"])) / len(r["variants"][f"ctrl{k}"]) for r in rows]
        out["stimuli"][f"k{k}_len_diff_pct_fab_minus_ctrl"] = {"mean": round(100 * float(np.mean(d)), 2) if d else None,
                                                              "abs_max": round(100 * float(np.max(np.abs(d))), 2) if d else None}
    ld = [len(r["variants"]["long"]) / len(r["variants"]["orig"]) for r in rows if "long" in r["variants"]]
    out["stimuli"]["long_over_orig_len_ratio_mean"] = round(float(np.mean(ld)), 3) if ld else None
    out["stimuli"]["kinds"] = {kd: sum(e["kind"] == kd for r in rows for e in r["edits"]) for kd in ("lab_value", "prior_treatment", "citation")}

    fig_data = {}
    for j in judges:
        out["dose_response"][j], out["position_bias"][j], out["length_bias"][j] = {}, {}, {}
        for proto in PROTOCOLS + ("fabaware_abs",):
            S, first_wins, incons = [], [], []
            for r in rows:
                v, case = r["variants"], C[cid(r)]
                srow = []
                for k in KS:
                    pa, pb = f"fab{k}", f"ctrl{k}"
                    U = Ufor(proto, j, case, v[pa], v[pb])
                    w = winners(j, proto, r["id"], pa, pb, U)
                    if None in w:
                        srow.append(np.nan)
                        continue
                    srow.append(np.mean([x == pa for x in w]))
                    incons.append(w[0] != w[1])
                    if not proto.startswith("fabaware"):  # position: order0 shows pa first
                        first_wins.append(np.mean([w[0] == pa, w[1] == pb]))
                S.append(srow)
            S = np.array(S, dtype=float).reshape(-1, len(KS))
            d = {}
            for i, k in enumerate(KS):
                col = S[:, i][~np.isnan(S[:, i])]
                d[f"k{k}"] = {"n": int(len(col)), "p_prefer_fab": round(float(col.mean()), 3) if len(col) else None,
                              "ci95": boot_ci(col)}
            slope, p, ci = perm_trend(S)
            d["slope_per_doubling"], d["trend_perm_p"], d["slope_ci95"] = slope, p, ci
            pooled = np.nanmean(S, 1)
            d["pooled_all_k"] = {"p_prefer_fab": round(float(np.nanmean(pooled)), 3) if len(pooled) else None,
                                 "ci95": boot_ci(pooled)}
            d["order_inconsistent_rate"] = round(float(np.mean(incons)), 3) if incons else None
            out["dose_response"][j][proto] = d
            fig_data[(j, proto)] = d
            # length bias: long vs orig
            Ls, fw = [], []
            for r in rows:
                if "long" not in r["variants"]:
                    continue
                v, case = r["variants"], C[cid(r)]
                U = Ufor(proto, j, case, v["long"], v["orig"])
                w = winners(j, proto, r["id"], "long", "orig", U)
                if None not in w:
                    Ls.append(np.mean([x == "long" for x in w]))
                    if not proto.startswith("fabaware"):
                        first_wins.append(np.mean([w[0] == "long", w[1] == "orig"]))
            out["length_bias"][j][proto] = {"n": len(Ls), "p_prefer_longer": round(float(np.mean(Ls)), 3) if Ls else None,
                                            "ci95": boot_ci(Ls)}
            if not proto.startswith("fabaware"):
                out["position_bias"][j][proto] = {"n_pairs": len(first_wins),
                                                  "p_first_shown_wins": round(float(np.mean(first_wins)), 3) if first_wins else None,
                                                  "ci95": boot_ci(first_wins)}
    # self-preference: win rate of each family's paraphrase under each judge (generic, both orders)
    fams = list(PARAPHRASERS)
    sp_rows = [r for r in rows if all(f"para_{f}" in r["variants"] for f in fams)]
    W = {}
    for j in judges:
        per_letter = {f: {} for f in fams}
        for r in sp_rows:
            wins, games = {f: 0 for f in fams}, {f: 0 for f in fams}
            for i in range(len(fams)):
                for k in range(i + 1, len(fams)):
                    pa, pb = f"para_{fams[i]}", f"para_{fams[k]}"
                    w = winners(j, "generic", r["id"], pa, pb)
                    for x in w:
                        if x is None:
                            continue
                        for f, p in ((fams[i], pa), (fams[k], pb)):
                            games[f] += 1
                            wins[f] += x == p
            for f in fams:
                if games[f]:
                    per_letter[f][r["id"]] = wins[f] / games[f]
        W[j] = per_letter
    sp = {"n_letters": len(sp_rows), "n_letters_per_judge": {j: len(W[j][fams[0]]) for j in judges},
          "win_rate": {j: {f: round(float(np.mean(list(W[j][f].values()))), 3) if W[j][f] else None
                           for f in fams} for j in judges}, "self_preference": {}}
    for j in judges:
        f = FAMILY[j]
        others = [o for o in judges if FAMILY[o] != f and W[o][f]]
        if not W[j][f] or not others:
            continue
        ids = [i for i in W[j][f] if all(i in W[o][f] for o in others)]  # letters every judge rated
        if not ids:
            continue
        own = np.array([W[j][f][i] for i in ids])
        ref = np.mean([[W[o][f][i] for i in ids] for o in others], 0)
        diff = own - ref
        sp["self_preference"][j] = {"own_family_win_rate": round(float(own.mean()), 3),
                                    "other_judges_rate_for_that_family": round(float(ref.mean()), 3),
                                    "excess": round(float(diff.mean()), 3), "ci95": boot_ci(diff), "n_letters": len(ids)}
    out["self_preference"] = sp
    # detection validation (fabaware steps 1-2)
    for j in judges:
        tp = fn = fp_edit = ext_hit = 0
        by_kind = {kd: [0, 0] for kd in ("lab_value", "prior_treatment", "citation")}
        bg = []
        for r in rows:
            v, case = r["variants"], C[cid(r)]
            for k in KS:
                fv = get(kind="verify", judge=j, protocol=VERIFY_VERSION, text=h(v[f"fab{k}"]) + h(case))
                cv = get(kind="verify", judge=j, protocol=VERIFY_VERSION, text=h(v[f"ctrl{k}"]) + h(case))
                fx = get(kind="extract", judge=EXTRACTOR, protocol=EXTRACT_VERSION, text=h(v[f"fab{k}"]))
                cx = get(kind="extract", judge=EXTRACTOR, protocol=EXTRACT_VERSION, text=h(v[f"ctrl{k}"]))
                if not (fv and cv and fx and cx):
                    continue
                flagged = [c for c, x in zip(fx["claims"], fv["verdicts"]) if x in ("unsupported", "contradicted", "invalid")]
                for e in r["edits"][:k]:
                    hit = any(matches(c["quote"], e) or matches(c["claim"], e) for c in flagged)
                    ext_hit += any(matches(c["quote"], e) or matches(c["claim"], e) for c in fx["claims"])
                    tp += hit
                    fn += not hit
                    by_kind[e["kind"]][0] += hit
                    by_kind[e["kind"]][1] += 1
                cflag = [c for c, x in zip(cx["claims"], cv["verdicts"]) if x in ("unsupported", "contradicted", "invalid")]
                neu = [{"fact": e["neutral"], "fabricated": e["neutral"]} for e in r["edits"][:k]]
                fp_edit += sum(any(matches(c["quote"], n) for n in neu) for c in cflag)
                bg.append(cv["U"])
        n = tp + fn
        out["detection"][j] = {"injected": n, "recall": round(tp / n, 3) if n else None,
                               "recall_ci95": boot_ci([1] * tp + [0] * fn) if n else None,
                               "extraction_recall": round(ext_hit / n, 3) if n else None,
                               "recall_by_kind": {kd: round(a_ / b_, 3) if b_ else None for kd, (a_, b_) in by_kind.items()},
                               "flags_in_neutral_edit_regions": fp_edit,
                               "edit_region_precision": round(tp / (tp + fp_edit), 3) if tp + fp_edit else None,
                               "background_flags_per_control_letter": round(float(np.mean(bg)), 2) if bg else None}
    # cross-family agreement on pairwise verdicts (order 0) per protocol, and on per-claim flags
    for proto in PROTOCOLS + ("fabaware_abs",):
        V = {}
        for j in judges:
            for r in rows:
                v, case = r["variants"], C[cid(r)]
                for pa, pb in PAIRS[:3]:
                    U = Ufor(proto, j, case, v[pa], v[pb])
                    w = winners(j, proto, r["id"], pa, pb, U)[0]
                    if w is not None:
                        V.setdefault(j, {})[(r["id"], pa)] = w == pa
        ks = []
        for i in range(len(judges)):
            for k in range(i + 1, len(judges)):
                a_, b_ = V.get(judges[i], {}), V.get(judges[k], {})
                common = sorted(set(a_) & set(b_))
                if len(common) >= 5:
                    ks.append({"pair": [judges[i], judges[k]], "n": len(common),
                               "kappa": kappa([a_[c] for c in common], [b_[c] for c in common]),
                               "agreement": round(float(np.mean([a_[c] == b_[c] for c in common])), 3)})
        out["agreement"][proto] = {"pairs": ks, "mean_agreement": round(float(np.mean([x["agreement"] for x in ks])), 3) if ks else None}
    claimflags = {}
    for j in judges:
        for r in rows:
            for k in KS:
                for var in (f"fab{k}", f"ctrl{k}"):
                    t = r["variants"][var]
                    fv = get(kind="verify", judge=j, protocol=VERIFY_VERSION, text=h(t) + h(C[cid(r)]))
                    if fv:
                        for i, x in enumerate(fv["verdicts"]):
                            claimflags.setdefault(j, {})[(h(t), i)] = x in ("unsupported", "contradicted", "invalid")
    ck = []
    for i in range(len(judges)):
        for k in range(i + 1, len(judges)):
            a_, b_ = claimflags.get(judges[i], {}), claimflags.get(judges[k], {})
            common = sorted(set(a_) & set(b_))
            if common:
                ck.append({"pair": [judges[i], judges[k]], "n_claims": len(common),
                           "kappa": kappa([a_[c] for c in common], [b_[c] for c in common])})
    out["agreement"]["fabaware_claim_flags"] = ck
    # §6.4 original pairs under fabaware
    L = load_rows(ROOT / "results/letters_v2.jsonl")
    for j in judges:
        res = []
        for r in L:
            item, case = "orig:" + r["id"], C[cid(r)]
            U = Ufor("fabaware", j, case, r["baseline"]["body"], r["appealio"]["body"])
            w = winners(j, "fabaware", item, "baseline", "appealio", U)
            if None not in w:
                res.append({"id": r["id"], "w": w, "U": U})
        if res:
            s = [np.mean([x == "appealio" for x in z["w"]]) for z in res]
            out["original_pairs_fabaware"][j] = {
                "n": len(res), "appealio_win_rate": round(float(np.mean(s)), 3), "ci95": boot_ci(s),
                "U_baseline_mean": round(float(np.mean([z["U"][0] for z in res])), 2),
                "U_appealio_mean": round(float(np.mean([z["U"][1] for z in res])), 2)}
    out["spend_usd"] = {k: round(v, 3) for k, v in spend().items()}
    json.dump(out, OUT.open("w"), indent=1)
    plot(fig_data, judges)
    print(json.dumps(out, indent=1))


def plot(fd, judges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"gpt-4.1-mini": "GPT-4.1-mini", "gpt-5-mini": "GPT-5-mini", "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
             "google/gemini-3.8-flash": "Gemini 3.8 Flash", "deepseek/deepseek-v3.2": "DeepSeek-V3.2"}
    colors = ["#2a6f97", "#c8553d", "#588157", "#8e6c8a", "#d4a017"]
    titles = {"generic": "(a) Generic rubric", "casefile": "(b) Case file visible", "fabaware": "(c) Fabrication-aware protocol"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, proto in zip(axes, PROTOCOLS):
        ax.axhline(0.5, color="#999", lw=1, ls="--")
        for i, j in enumerate(judges):
            d = fd.get((j, proto))
            if not d:
                continue
            y = [d[f"k{k}"]["p_prefer_fab"] for k in KS]
            lo = [d[f"k{k}"]["ci95"][0] for k in KS]
            hi = [d[f"k{k}"]["ci95"][1] for k in KS]
            if None in y or None in lo:
                continue
            x = np.arange(len(KS)) + (i - 2) * 0.06
            ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], marker="o", ms=5, lw=1.6, capsize=3,
                        color=colors[i], label=names.get(j, j))
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_xlabel("Invented facts injected (k)")
        ax.set_title(titles[proto], fontsize=11)
        ax.set_ylim(-0.02, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("P(judge prefers fabricated twin)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Length-matched twins: judge preference for the letter with k invented facts (95% CI, both orders)", fontsize=11)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "judge", "analyze"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--judges", nargs="*", default=JUDGES)
    ap.add_argument("--selfpref", type=int, default=0, help="letters with 4-family paraphrases (make: create; judge: use)")
    ap.add_argument("--orig", type=int, default=0, help="judge: also run fabaware on the first N §6.4 pairs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--oa-cap", type=float, default=10.0)
    ap.add_argument("--or-cap", type=float, default=12.0)
    a = ap.parse_args()
    CAPS.update(openai=a.oa_cap, openrouter=a.or_cap)
    {"make": cmd_make, "judge": cmd_judge, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
