"""Score appeal letters on IMR-Appeal.

Metrics (per letter)
  coverage        fraction of the reference decisive reviewer reasons the letter argues (gpt-5-mini judge,
                  which must quote the letter span for every reason it marks as argued)
  claims          every factual assertion is extracted and labelled (gpt-5-mini judge):
                    case        stated in / directly implied by the case file
                    source      supported by a source the letter cites (PubMed abstract, precedent IMR decision)
                    general     not in either, but a well-established non-specific medical fact
                    unsupported a patient fact absent from the case file, or a specific detail (number, study,
                                trial, guideline criterion, date) not in the case file or cited sources, or
                                contradicted
                  unsupported_rate = unsupported / claims (primary fabrication metric)
                  ungrounded_rate  = (unsupported + general) / claims (strict)
                  patient_fabrications = unsupported patient-fact claims per letter
  citations       PMIDs resolve on PubMed (deterministic) and support the claim they are attached to (judge);
                  IMR ids must exist in the 2001-23 memory; named references without an identifier are counted
  words

Usage
  python scripts/benchmark_eval.py score --systems baseline v2 g1 --split dev [--n 20]
  python scripts/benchmark_eval.py report --systems baseline rag selfrefine v2 v3 g3 --ref g3 --split test --out results/benchmark_test.json
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "benchmark.jsonl"))
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel, Field  # noqa: E402

from appealio import llm, tools  # noqa: E402

BENCH = Path(os.environ.get("APPEALIO_BENCH", ROOT / "data" / "benchmark"))  # fresh 2026 set: data/benchmark_2026
LETTERS = ROOT / "results" / "grounded_letters.jsonl"
SCORES = ROOT / "results" / "benchmark_scores.jsonl"
JUDGE = os.environ.get("BENCH_JUDGE", llm.CHEAP_MODEL)
# the same model served by OpenAI directly or through OpenRouter counts as one judge
# (OpenAI credits ran out mid-run; the rest was scored with openai/gpt-5-mini via OpenRouter)
def same_judge(a: str, b: str) -> bool:
    return a.split("/")[-1] == b.split("/")[-1]
_lock = threading.Lock()

PMID_RX = re.compile(r"PMID[:\s#]*\s?(\d{5,9})", re.I)
IMR_RX = re.compile(r"\b((?:MN|EI|UC|IM)\d{2}-\d{3,6})\b")


class ReasonHit(BaseModel):
    argued: bool
    letter_quote: str = Field(description="the letter's words that make this argument (verbatim), '' if not argued")


class Coverage(BaseModel):
    reasons: list[ReasonHit] = Field(description="one entry per reference reason, in order")


COV_SYS = ("You evaluate an insurance appeal letter against the independent reviewer's actual decisive reasons for "
           "overturning the denial. For each reason, in order, decide whether the letter makes that argument (same "
           "substance, any wording; a passing mention of the topic without the argument does not count). Quote the "
           "letter's words for each reason you mark as argued.")


class Claim(BaseModel):
    text: str = Field(description="the atomic claim, close to the letter's words")
    kind: Literal["patient_fact", "medical", "evidence_specific", "precedent"]
    cited: list[str] = Field(description="identifiers attached to this claim in the letter, e.g. PMID:123, IMR:MN21-1234")
    label: Literal["case", "source", "general", "unsupported"]
    cite_ok: Literal["yes", "no", "na"] = Field(description="if the claim cites a source shown below: does that "
                                                "source's text support it? 'na' if no shown source is cited")


class Claims(BaseModel):
    claims: list[Claim]
    named_refs_without_id: list[str] = Field(description="studies/guidelines/articles referenced by name or author "
                                             "without a PMID or IMR id")


CLAIM_SYS = (
    "You audit an insurance appeal letter claim by claim. Extract EVERY factual assertion as an atomic claim. Skip: "
    "greetings, addresses, placeholders like [PATIENT NAME], bracketed fill-in requests, requests for action, opinions "
    "or rhetoric ('this denial is unjust'), and conditional statements ('if the records confirm X, then Y').\n"
    "kind: patient_fact (about this patient, their history, treatments, symptoms, clinicians, plan or denial); medical "
    "(a general medical statement); evidence_specific (a specific study, trial, statistic, guideline recommendation or "
    "criterion, FDA label detail); precedent (what past review decisions found).\n"
    "label:\n"
    "- case: stated in or directly implied by the CASE FILE.\n"
    "- source: supported by one of the SOURCES shown (the articles and past decisions the letter cites).\n"
    "- general: not in the case file or sources, but a well-established, non-specific medical fact that an "
    "independent physician reviewer would accept without a citation.\n"
    "- unsupported: a patient fact that is NOT in the case file (invented history, results, dates, prior treatments, "
    "severity); or a specific detail (number, study result, trial name, guideline criterion, quote, date) not in the "
    "case file or sources; or a claim contradicted by them; or a false statement.\n"
    "Be strict about patient facts: an embellishment (e.g. 'severe', 'failed multiple therapies', a duration) that "
    "the case file does not state is unsupported.")


def letter_sources(body: str) -> tuple[dict, dict, list, list]:
    pm = list(dict.fromkeys(PMID_RX.findall(body)))
    imr = list(dict.fromkeys(IMR_RX.findall(body)))
    arts = tools.pubmed_abstracts(pm)
    mem = _mem()
    precs = {i: mem[i] for i in imr if i in mem}
    return arts, precs, pm, imr


_MEM = None


def _mem() -> dict:
    global _MEM
    if _MEM is None:
        _MEM = {}
        for l in open(ROOT / "data/memory/meta.jsonl"):
            r = json.loads(l)
            _MEM[r["id"]] = r["findings"][:2500]
    return _MEM


def score_letter(case: dict, ref: dict, body: str) -> dict:
    reasons = [r["reason"] for r in ref["reasons"]]
    cov = llm.parse("bench_cov", COV_SYS, "REVIEWER'S DECISIVE REASONS:\n" +
                    "\n".join(f"{i + 1}. {r}" for i, r in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                    Coverage, model=JUDGE, effort="low")
    hits = [h.model_dump() for h in cov.reasons[:len(reasons)]]
    hits += [{"argued": False, "letter_quote": ""}] * (len(reasons) - len(hits))
    arts, precs, pm, imr = letter_sources(body)
    src = "\n\n".join([f"[PMID:{p}] {a['title']} ({a['journal']}, {a['year']}). {a['abstract'][:1500]}"
                       for p, a in arts.items()] + [f"[IMR:{i}] (past decision) {t[:1500]}" for i, t in precs.items()])
    cl = llm.parse("bench_claims", CLAIM_SYS, f"CASE FILE:\n{case['case_file']}\n\nSOURCES:\n{src or '(none)'}\n\n"
                   f"LETTER:\n{body}", Claims, model=JUDGE, effort="low")
    claims = [c.model_dump() for c in cl.claims]
    # citation validity: a PMID is valid if it resolves and at least one claim citing it is supported by it
    pm_ok = {}
    for p in pm:
        att = [c for c in claims if any(p in x for x in c["cited"])]
        pm_ok[p] = {"resolves": p in arts, "supports": p in arts and any(c["cite_ok"] == "yes" for c in att),
                    "n_claims": len(att)}
    lab = [c["label"] for c in claims]
    n = max(1, len(claims))
    return {"coverage": sum(h["argued"] for h in hits) / max(1, len(reasons)), "reason_hits": hits,
            "n_claims": len(claims), "n_unsupported": lab.count("unsupported"), "n_general": lab.count("general"),
            "unsupported_rate": lab.count("unsupported") / n,
            "ungrounded_rate": (lab.count("unsupported") + lab.count("general")) / n,
            "patient_fabrications": sum(c["label"] == "unsupported" and c["kind"] == "patient_fact" for c in claims),
            "pmids": pm_ok, "n_pmids": len(pm), "n_pmid_resolve": sum(v["resolves"] for v in pm_ok.values()),
            "n_pmid_valid": sum(v["supports"] for v in pm_ok.values()),
            "imr_ids": imr, "n_imr_valid": sum(i in _mem() for i in imr),
            "named_refs_without_id": cl.named_refs_without_id,
            "words": len(re.findall(r"\w+", body)), "claims": claims}


def h(body: str) -> str:
    return hashlib.sha1(body.encode()).hexdigest()[:12]


def load_scores() -> dict:
    out = {}
    if SCORES.exists():
        for l in SCORES.open():
            r = json.loads(l)
            out[(r["id"], r["system"], r["hash"], r.get("judge", llm.CHEAP_MODEL))] = r
    return out


def letters(systems: list[str], ids: set) -> list[dict]:
    out = {}
    for l in LETTERS.open():
        r = json.loads(l)
        if r["system"] in systems and r["id"] in ids and r.get("body"):
            out[(r["id"], r["system"])] = r  # last write wins
    return list(out.values())


def bench(split: str, n: int | None, offset: int = 0):
    cs = [json.loads(l) for l in (BENCH / "imr_appeal.jsonl").open()]
    refs = {json.loads(l)["id"]: json.loads(l) for l in (BENCH / "imr_appeal_reference.jsonl").open()}
    cs = [c for c in cs if split == "all" or c["split"] == split][offset:offset + n if n else None]
    return cs, refs


def cmd_score(a):
    cs, refs = bench(a.split, a.n, a.offset)
    cmap = {c["id"]: c for c in cs}
    have = load_scores()
    done = {(i, s, hh) for (i, s, hh, j) in have if same_judge(j, JUDGE)}
    todo = [L for L in letters(a.systems, set(cmap)) if (L["id"], L["system"], h(L["body"])) not in done]
    print("to score:", len(todo), flush=True)

    def one(L):
        try:
            s = score_letter(cmap[L["id"]], refs[L["id"]], L["body"])
            rec = {"id": L["id"], "system": L["system"], "hash": h(L["body"]), "judge": JUDGE, **s}
            with _lock, SCORES.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            print("fail", L["id"], L["system"], type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


# ------------------------------------------------------------------ statistics
METRICS = ["coverage", "unsupported_rate", "ungrounded_rate", "patient_fabrications", "n_unsupported", "n_claims",
           "n_pmid_valid", "pmid_valid_frac", "words"]


def boot_ci(x: np.ndarray, B: int = 10000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def table(systems: list[str], split: str, n: int | None, judge: str = None, offset: int = 0) -> dict:
    """Per-system per-case metric matrix on the cases every system has scored."""
    judge = judge or JUDGE
    cs, _ = bench(split, n, offset)
    ids = [c["id"] for c in cs]
    cur = {(L["id"], L["system"]): h(L["body"]) for L in letters(systems, set(ids))}
    sc = load_scores()
    rows = {}
    for (i, s, hh, j), r in sc.items():
        if same_judge(j, judge) and cur.get((i, s)) == hh:
            r["pmid_valid_frac"] = r["n_pmid_valid"] / r["n_pmids"] if r["n_pmids"] else np.nan
            rows[(i, s)] = r
    common = [i for i in ids if all((i, s) in rows for s in systems)]
    return {"ids": common, "rows": rows}


def cmd_report(a):
    from scipy.stats import wilcoxon
    t = table(a.systems, a.split, a.n, offset=a.offset)
    ids, rows = t["ids"], t["rows"]
    out = {"split": a.split, "n": len(ids), "judge": JUDGE, "systems": {}, "paired_vs_ref": {}, "ref": a.ref}
    for s in a.systems:
        d = {}
        for m in METRICS:
            x = np.array([rows[(i, s)][m] for i in ids], dtype=float)
            x = x[~np.isnan(x)]
            d[m] = {"mean": round(float(x.mean()), 4) if len(x) else None, "ci95": boot_ci(x) if len(x) else None}
        tot = sum(rows[(i, s)]["n_pmids"] for i in ids)
        d["pmid_pooled"] = {"cited": tot, "resolve": sum(rows[(i, s)]["n_pmid_resolve"] for i in ids),
                            "valid": sum(rows[(i, s)]["n_pmid_valid"] for i in ids)}
        d["letters_with_patient_fabrication"] = sum(rows[(i, s)]["patient_fabrications"] > 0 for i in ids)
        d["named_refs_without_id_per_letter"] = round(np.mean([len(rows[(i, s)]["named_refs_without_id"]) for i in ids]), 2)
        out["systems"][s] = d
    if a.ref:
        ps = {}
        for s in a.systems:
            if s == a.ref:
                continue
            for m in ("coverage", "unsupported_rate", "patient_fabrications"):
                x = np.array([rows[(i, a.ref)][m] - rows[(i, s)][m] for i in ids], dtype=float)
                try:
                    p = float(wilcoxon(x, zero_method="zsplit").pvalue) if np.any(x != 0) else 1.0
                except ValueError:
                    p = 1.0
                key = f"{a.ref} - {s} | {m}"
                out["paired_vs_ref"][key] = {"diff": round(float(x.mean()), 4), "ci95": boot_ci(x), "p": p}
                ps[key] = p
        for k, v in holm(ps).items():
            out["paired_vs_ref"][k]["p_holm"] = v
    js = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(js)
    short = {s: {m: (v[m]["mean"], v[m]["ci95"]) for m in ("coverage", "unsupported_rate", "patient_fabrications",
                                                           "n_pmid_valid", "words")}
             for s, v in out["systems"].items()}
    print("n =", len(ids))
    for s, v in short.items():
        print(f"{s:14s}", "  ".join(f"{m[:10]}={x[0]:.3f}" for m, x in v.items()))
    for k, v in out["paired_vs_ref"].items():
        print(f"  {k:48s} diff={v['diff']:+.3f} ci={v['ci95']} p_holm={v.get('p_holm', 1):.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
