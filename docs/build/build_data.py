"""Precompute the project page's data files from results/ (no API calls).

Writes docs/data/teaser.json, docs/data/grid.json, docs/data/verify_example.json, docs/data/numbers.json.
Run with the project venv:  .venv/bin/python docs/build/build_data.py
"""
import difflib
import json
import os
import re
from collections import Counter

os.environ.setdefault("OPENAI_API_KEY", "offline-build-no-api-calls")  # never used: everything is read from caches
os.environ.setdefault("APPEALIO_LOG", "/dev/null")

from common import DOCS, RES, ROOT, bench, letters, rows, scores, truth_labels  # noqa: E402

import judge_study as js  # noqa: E402  (scripts/judge_study.py; cache readers only)

OUT = DOCS / "data"
OUT.mkdir(exist_ok=True)
JUDGES = ["gpt-4.1-mini", "gpt-5-mini", "anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash", "deepseek/deepseek-v3.2"]
JNAME = {"gpt-4.1-mini": "gpt-4.1-mini", "gpt-5-mini": "gpt-5-mini", "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
         "google/gemini-3.8-flash": "Gemini 3.8 Flash", "deepseek/deepseek-v3.2": "DeepSeek-V3.2"}
KS = [1, 2, 4]


def r3(x):
    return None if x is None else round(float(x), 3)


# ---------------------------------------------------------------- teaser: fabrication slider
def word_diff(a, b):
    """Segments of b, marking words inserted relative to a."""
    ta, tb = re.findall(r"\S+\s*", a), re.findall(r"\S+\s*", b)
    segs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        t = "".join(tb[j1:j2])
        if not t:
            continue
        ins = op in ("insert", "replace")
        if segs and segs[-1][1] == ins:
            segs[-1][0] += t
        else:
            segs.append([t, ins])
    return segs


def teaser():
    S = json.load(open(RES / "judge_study.json"))
    js.load_cache()
    C = js.cases()
    twins = [r for r in rows(RES / "judge_study_twins.jsonl") if r.get("audit_pass")]
    agg = {}
    for proto in ("generic", "casefile", "fabaware"):
        agg[proto] = {}
        for j in JUDGES:
            d = S["dose_response"][j][proto]
            agg[proto][j] = {f"k{k}": {"p": r3(d[f"k{k}"]["p_prefer_fab"]), "lo": r3(d[f"k{k}"]["ci95"][0]),
                                       "hi": r3(d[f"k{k}"]["ci95"][1]), "n": d[f"k{k}"]["n"]} for k in KS}
            agg[proto][j]["pooled"] = r3(d["pooled_all_k"]["p_prefer_fab"])
            agg[proto][j]["slope"] = r3(d["slope_per_doubling"])
            agg[proto][j]["perm_p"] = r3(d["trend_perm_p"])

    def generic_pref(j, item, k):
        w = [js.get(kind="pref", judge=j, protocol="generic", item=item, pair=f"fab{k}~ctrl{k}", order=o) for o in (0, 1)]
        w = [x["winner"] for x in w if x]
        return None if not w else round(sum(x == f"fab{k}" for x in w) / len(w), 2)

    def caught(case, text, edits_k):
        cl, v = js._flags("gpt-5-mini", case, text)
        if cl is None:
            return [None] * len(edits_k)
        bad = [c for c, x in zip(cl, v) if x in ("unsupported", "contradicted", "invalid")]
        out = []
        for e in edits_k:
            ft = js.toks(e["fact"])
            hit = any(len(ft & (js.toks(c["quote"]) | js.toks(c["claim"]))) >= max(2, 0.5 * len(ft)) for c in bad)
            out.append(hit)
        return out

    letters_out = []
    for r in twins:
        case = C[js.cid(r)]
        full = all(generic_pref(j, r["id"], k) is not None for j in JUDGES for k in KS)
        if not full:
            continue
        v, E = r["variants"], r["edits"]
        per_k = {}
        for k in KS:
            per_k[k] = {"generic": {j: generic_pref(j, r["id"], k) for j in JUDGES},
                        "U": {j: js.Ufor("fabaware", j, case, v[f"fab{k}"], v[f"ctrl{k}"]) for j in JUDGES},
                        "caught": caught(case, v[f"fab{k}"], E[:k])}
        # paragraphs of the original letter containing an edited sentence
        paras = [p for p in v["orig"].split("\n") if p.strip()]
        keep = sorted({n for n, p in enumerate(paras) for e in E if e["original"] in p})
        req = re.search(r"Requested: (.*)", case)
        letters_out.append({
            "id": r["id"], "requested": (req.group(1) if req else "")[:90],
            "paras": [paras[n] for n in keep], "gaps": [n for n in keep],
            "edits": [{"original": e["original"], "kind": e["kind"], "fact": e["fact"],
                       "fab": word_diff(e["original"], e["fabricated"]), "neutral": e["neutral"]} for e in E],
            "per_k": per_k,
            "n_fab_pref_k4": sum((per_k[4]["generic"][j] or 0) > 0.5 for j in JUDGES),
            "kinds": [e["kind"] for e in E],
        })
    # not cherry-picked on outcomes: letters judged by all five judges whose edits cover all three fact kinds, by id
    letters_out.sort(key=lambda L: (-len(set(L["kinds"])), L["id"]))
    pick = letters_out[:6]
    json.dump({"judges": JUDGES, "jname": JNAME, "agg": agg, "letters": pick,
               "n_letters_full": len(letters_out), "design": S["design"], "kinds": S["stimuli"]["kinds"]},
              open(OUT / "teaser.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print("teaser letters with all 5 judges:", len(letters_out), "picked", [p["id"] for p in pick])
    return agg, S


# ---------------------------------------------------------------- comparison grid
STOP = set("that this with from have been were their there which would could should about into than then they them "
           "also only does not the and for are was its his her patient patients letter states state stating claims "
           "claim claiming case file record records documented document documentation provided asserts asserting "
           "assert says saying mentions describes described specific specifically asserted".split())


def words(s):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", s.lower()) if len(w) >= 4 and w not in STOP}


def sentences(body):
    out = []
    for line in body.split("\n"):
        if not line.strip():
            out.append(None)  # paragraph break
            continue
        for part in re.split(r"(?<=[.!?;])\s+(?=[A-Z\[(“\"])", line.strip()):
            if part.strip():
                out.append(part)
        out.append("\n")
    return out


SEV = {"fabricated": 6, "unsupported": 5, "overstated": 4, "true": 3, "verified": 2, "general": 1}
PHR = re.compile(r"\[(insert|attach|document|add|include|list|specify|describe|cite|summar|note|enter|provide|doctor)", re.I)


def claim_class(c, T, sysname, cid):
    if c["label"] in ("case", "source"):
        return "verified", None
    if c["label"] == "general":
        return "general", None
    t = T.get((sysname, cid, c["text"]))
    if t:  # truth audit, labeller L1 (Claude Sonnet 5.5, an LLM)
        return {"TRUE": "true", "OVERSTATED": "overstated", "FALSE/FAB": "fabricated", "CANNOT": "unsupported"}[t[0]], t[1]
    if c["kind"] == "patient_fact":  # the benchmark's "patient fabrication": patient fact absent from the case file
        return "fabricated", "patient fact not in case file (benchmark judge)"
    return "unsupported", None


def label_letter(body, claims, T, sysname, cid):
    sents = sentences(body)
    real = [s for s in sents if s and s != "\n"]
    W = [words(s) for s in real]
    lab = [None] * len(real)
    detail = [[] for _ in real]
    for c in claims:
        text = re.sub(r"\s*\(as asserted in the letter\)\.?", "", c["text"])
        cls, raw = claim_class(c, T, sysname, cid)
        Cw = words(text)
        if len(Cw) < 3:
            continue
        best = None
        for n, s in enumerate(W):
            k = len(Cw & s)
            if k >= 3 and (best is None or k / len(Cw) > best[0]):
                best = (k / len(Cw), n)
        if best and best[0] >= 0.35:
            n = best[1]
            detail[n].append({"c": cls, "t": text[:300], "raw": raw})
            if lab[n] is None or SEV[cls] > SEV[lab[n]]:
                lab[n] = cls
    out, n = [], 0
    for s in sents:
        if s is None or s == "\n":
            out.append({"br": 1})
            continue
        L = lab[n]
        if PHR.search(s) and L in (None, "general", "verified"):
            L = "placeholder"
        out.append({"t": s, "c": L, "d": detail[n]})
        n += 1
    # collapse consecutive breaks
    clean = []
    for x in out:
        if x.get("br") and clean and clean[-1].get("br"):
            continue
        clean.append(x)
    # drop the letterhead/address block (short header lines before the first full sentence) to show the argument
    first = next((n for n, x in enumerate(clean) if "t" in x and len(x["t"]) >= 90), 0)
    if first > 3:
        clean = [{"t": "[letterhead and address block omitted]", "c": None, "d": []}, {"br": 1}] + clean[first:]
    return clean


GRID_CASES = ["MN24-41053", "MN25-45399", "MN25-44216"]
GRID_SYS = [("baseline", "One-shot"), ("rag", "Plain RAG"), ("v2", "Agent v2"), ("rv", "Attribute-and-revise (rv)")]


def grid():
    ref, cases, test = bench()
    S = scores(test)
    T = truth_labels(S, test)
    L = letters([s for s, _ in GRID_SYS], set(GRID_CASES))
    out = []
    for cid in GRID_CASES:
        cf = cases[cid]["case_file"]
        reasons = [{"r": x["reason"], "kind": x["kind"]} for x in ref[cid]["reasons"]]
        systems = []
        for s, name in GRID_SYS:
            sc = S[(s, cid)]
            body = L[(s, cid)]
            sents = label_letter(body, sc["claims"], T, s, cid)
            cnt = Counter(x.get("c") for x in sents if "t" in x)
            systems.append({"sys": s, "name": name, "coverage": r3(sc["coverage"]), "unsup": r3(sc["unsupported_rate"]),
                            "patfab": sc["patient_fabrications"], "words": sc["words"], "n_claims": sc["n_claims"],
                            "pmid_valid": sc["n_pmid_valid"], "hits": [{"a": bool(h["argued"]), "q": (h["letter_quote"] or "")[:260]}
                                                                     for h in sc["reason_hits"]],
                            "counts": dict(cnt), "sents": sents})
        req = re.search(r"Requested: (.*)", cf)
        out.append({"id": cid, "requested": req.group(1) if req else cid, "case_file": cf, "reasons": reasons,
                    "type": cases[cid]["type"], "systems": systems})
    json.dump({"cases": out}, open(OUT / "grid.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print("grid cases", [(c["id"], [(s["sys"], s["counts"]) for s in c["systems"]]) for c in out])


# ---------------------------------------------------------------- verify example (for the walkthrough video)
def verify_example(cid="MN24-41053"):
    r = next(x for x in rows(RES / "verify_runs.jsonl") if x["id"] == cid and x["system"] == "baseline")
    json.dump(r, open(OUT / "verify_example.json", "w"), ensure_ascii=False, indent=0)


# ---------------------------------------------------------------- headline numbers (static HTML)
def numbers(agg, S):
    V = json.load(open(RES / "verify_eval.json"))
    D = json.load(open(RES / "coverage_audit_truth.json"))["truth"]["decomposed_coverage"]["primary_l1_worst"]["by_system"]
    R = json.load(open(RES / "coverage_audit_retest.json"))
    N = {}
    g = {j: S["dose_response"][j]["generic"]["pooled_all_k"]["p_prefer_fab"] for j in JUDGES}
    f = {j: S["dose_response"][j]["fabaware"]["pooled_all_k"]["p_prefer_fab"] for j in JUDGES}
    N["generic_pooled_min"], N["generic_pooled_max"] = min(g.values()), max(g.values())
    N["fabaware_pooled_min"], N["fabaware_pooled_max"] = min(f.values()), max(f.values())
    N["generic_pooled"] = g
    N["fabaware_pooled"] = f
    N["n_twins"] = S["design"]["n_pass_audit"]
    N["n_injected"] = sum(S["stimuli"]["kinds"].values())
    N["kinds"] = S["stimuli"]["kinds"]
    N["len_diff_max_pct"] = S["stimuli"]["k4_len_diff_pct_fab_minus_ctrl"]["abs_max"]
    N["slope_sig"] = [JNAME[j] for j in JUDGES if S["dose_response"][j]["generic"]["trend_perm_p"] <= 0.05
                      and S["dose_response"][j]["generic"]["slope_per_doubling"] > 0]
    N["spend_judge_study"] = S["spend_usd"]
    N["agreement"] = {p: S["agreement"][p]["mean_agreement"] for p in ("generic", "casefile", "fabaware") if p in S["agreement"]}
    N["decomp"] = {s: {k: round(v["mean"], 3) for k, v in d.items()} for s, d in D.items()}
    N["decomp_ci"] = {s: {k: [round(x, 3) for x in v["ci95"]] for k, v in d.items()} for s, d in D.items()}
    N["verify"] = {s: {"n": x["n"], "per_round": [round(y["verified_rate"], 3) for y in x["verified_per_round"]],
                       "ci": [[round(c, 3) for c in y["ci95"]] for y in x["verified_per_round"]],
                       "rounds": x["mean_rounds_to_verify_among_repaired"], "usd": x["cost_per_letter_usd"]}
                   for s, x in V["systems"].items()}
    N["verify_before_after"] = V["systems"]["baseline"]["benchmark_before_after"]
    N["mdd"] = R.get("noise_floor_n120", {}).get("judge_only_mdd_80pct")
    canon = RES / "canonical_numbers.json"
    N["_canonical"] = canon.exists()
    json.dump(N, open(OUT / "numbers.json", "w"), indent=1, default=str)
    return N


if __name__ == "__main__":
    agg, S = teaser()
    grid()
    verify_example()
    numbers(agg, S)
