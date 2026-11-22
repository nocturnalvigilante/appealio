"""Backbone replication: do the letter-generation findings hold outside the GPT family?

Every letter result in the benchmark (BENCHMARK.md) was written by OpenAI gpt models. This script re-runs three
systems with the letter-writing model swapped for non-OpenAI backbones served through OpenRouter, on a fixed subset
(the first 40 IMR-Appeal test cases, in file order), and scores the letters with the unchanged benchmark scorer
(benchmark_eval.score_letter, gpt-5-mini judge), so the numbers are directly comparable to the GPT rows on the
same 40 cases, which are recomputed from results/benchmark_scores.jsonl.

Systems (same code paths as scripts/grounded_experiments.py; only the model differs)
  baseline  one-shot letter ("My health plan denied this. Write an appeal letter ...")
  rag       plain RAG: 3 overturned precedents + 5 PubMed abstracts, one draft
  v2        Appealio v2 agent (appealio/agent.py): research tool-calling agent -> draft -> critic loop.
            Every agent call that uses llm.CHEAP_MODEL or llm.STRONG_MODEL (research, draft, critic) runs on the
            backbone. Retrieval (OpenAI embeddings) and triage (gpt-4.1-mini logprobs; it only picks the
            cheap/strong draft model, which are the same backbone here) are unchanged.

Backbone swap: llm.CHEAP_MODEL / llm.STRONG_MODEL are read at call time, so they are made thread-local in this
process (defaults untouched; other processes and modules are unaffected). All backbones run in one process so the
shared PubMed cache file has a single writer.

Usage
  python scripts/backbone_eval.py gen   --backbones anthropic/claude-haiku-5.5 deepseek/deepseek-v4-flash \
                                          qwen/qwen3.6-35b-a3b --systems baseline rag v2 --n 40
  python scripts/backbone_eval.py score [--judge gpt-5-mini]
  python scripts/backbone_eval.py crossjudge --n_cases 4          # re-score a sample with a non-GPT judge
  python scripts/backbone_eval.py report
"""
import argparse
import json
import os
import sys
import threading
import time
import types
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ["APPEALIO_LOG"] = str(ROOT / "logs" / "backbone.jsonl")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from appealio import llm  # noqa: E402
import benchmark_eval as be  # noqa: E402  (JUDGE fixed at import = gpt-5-mini, before any swap)
import grounded_experiments as ge  # noqa: E402

LETTERS = ROOT / "results" / "backbone_letters.jsonl"
SCORES = ROOT / "results" / "backbone_scores.jsonl"
OUT = ROOT / "results" / "backbone_eval.json"
N_CASES = 40
SYSTEMS = ["baseline", "rag", "v2"]
BACKBONES = {"anthropic/claude-haiku-5.5": "haiku", "deepseek/deepseek-v4-flash": "deepseek",
             "qwen/qwen3.6-35b-a3b": "qwen"}
CROSS_JUDGE = "google/gemini-3.8-flash"  # the cross-family judge already used in BENCHMARK.md; not a backbone here
CREDIT_FLOOR = 1.0  # stop generating when the OpenRouter account has less than this left (USD)
_lock = threading.Lock()

# ------------------------------------------------------------------ thread-local backbone swap
_tl = threading.local()
_DEFAULTS = {"CHEAP_MODEL": llm.CHEAP_MODEL, "STRONG_MODEL": llm.STRONG_MODEL}


class _LLMModule(types.ModuleType):
    @property
    def CHEAP_MODEL(self):
        return getattr(_tl, "model", None) or _DEFAULTS["CHEAP_MODEL"]

    @property
    def STRONG_MODEL(self):
        return getattr(_tl, "model", None) or _DEFAULTS["STRONG_MODEL"]


del llm.CHEAP_MODEL, llm.STRONG_MODEL
llm.__class__ = _LLMModule

# per-thread cost accounting: wrap llm.log (every call goes through it)
_orig_log = llm.log


def _log(step, model, tin, tout, t0, usd=None):
    _orig_log(step, model, tin, tout, t0, usd)
    acc = getattr(_tl, "acc", None)
    if acc is not None:
        c = usd if usd is not None else llm.price(model, tin, tout)
        acc["usd"] += c
        acc["calls"] += 1
        acc["in"] += tin
        acc["out"] += tout
        key = "usd_openrouter" if llm.is_openrouter(model) else "usd_openai"
        acc[key] += c


llm.log = _log


def credits_left() -> float | None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
                                     headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
        d = json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]
        return float(d["total_credits"]) - float(d["total_usage"])
    except Exception:
        return None


def cases() -> list[dict]:
    return ge.cases("test", N_CASES)


def load_letters() -> dict:
    out = {}
    if LETTERS.exists():
        for l in LETTERS.open():
            r = json.loads(l)
            out[(r["id"], r["system"], r["backbone"])] = r
    return out


# ------------------------------------------------------------------ generation
def cmd_gen(a):
    cs = cases()[:a.n]
    have = load_letters()
    todo = [(c, s, b) for b in a.backbones for s in a.systems for c in cs if (c["id"], s, b) not in have]
    print("to generate:", len(todo), "credits left:", credits_left(), flush=True)
    state = {"stop": False, "n": 0}

    def one(job):
        c, s, b = job
        if state["stop"]:
            return
        with _lock:
            state["n"] += 1
            check = state["n"] % 10 == 1
        if check:
            left = credits_left()
            print(f"  [credits left {left}]", flush=True)
            if left is not None and left < CREDIT_FLOOR:
                state["stop"] = True
                print("STOP: OpenRouter credits below floor", flush=True)
                return
        _tl.model = b
        _tl.acc = {"usd": 0.0, "usd_openrouter": 0.0, "usd_openai": 0.0, "calls": 0, "in": 0, "out": 0}
        t0 = time.time()
        try:
            for attempt in range(2):
                fn = {"baseline": ge.baseline, "rag": ge.rag, "v2": lambda x: ge.appealio_agent(x, "v2")}[s]
                out = fn(c["case_file"])
                if out.get("body") and len(out["body"].split()) > 50:
                    break
            if not out.get("body"):
                raise RuntimeError("empty letter")
            rec = {"id": c["id"], "system": s, "backbone": b, "body": out["body"],
                   "evidence_ids": out.get("evidence_ids", []), "revisions": out.get("revisions"),
                   "secs": round(time.time() - t0, 1), "cost": {k: round(v, 6) if isinstance(v, float) else v
                                                                for k, v in _tl.acc.items()}}
            with _lock, LETTERS.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("ok", s, BACKBONES.get(b, b), c["id"], f"{rec['secs']}s ${_tl.acc['usd']:.4f}", flush=True)
        except Exception as e:
            print("fail", s, b, c["id"], type(e).__name__, str(e)[:300], file=sys.stderr, flush=True)
        finally:
            _tl.model = None
            _tl.acc = None

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print("done; credits left:", credits_left())


# ------------------------------------------------------------------ scoring (same scorer as the benchmark)
def load_scores() -> dict:
    out = {}
    if SCORES.exists():
        for l in SCORES.open():
            r = json.loads(l)
            out[(r["id"], r["system"], r["backbone"], r["hash"], r["judge"])] = r
    return out


def _score(jobs, judge):
    be.JUDGE = judge
    cmap = {c["id"]: c for c in be.bench("test", None)[0]}
    refs = be.bench("test", None)[1]

    def one(job):
        i, s, b, body = job
        try:
            r = be.score_letter(cmap[i], refs[i], body)
            rec = {"id": i, "system": s, "backbone": b, "hash": be.h(body), "judge": judge, **r}
            with _lock, SCORES.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            print("fail", i, s, b, type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    print("to score:", len(jobs), "judge:", judge, flush=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, jobs))


def cmd_score(a):
    have = {(i, s, b, hh) for (i, s, b, hh, j) in load_scores() if be.same_judge(j, a.judge)}
    jobs = [(i, s, b, L["body"]) for (i, s, b), L in load_letters().items()
            if (i, s, b, be.h(L["body"])) not in have]
    _score(jobs, a.judge)


def gpt_letters(ids: set) -> dict:
    """The existing GPT letters (grounded_letters.jsonl, last write wins), keyed (id, system)."""
    return {(L["id"], L["system"]): L for L in be.letters(SYSTEMS, ids)}


def crossjudge_sample(n_cases: int) -> list:
    ids = [c["id"] for c in cases()[:n_cases]]
    bb = load_letters()
    g = gpt_letters(set(ids))
    jobs = []
    for i in ids:
        for s in ("baseline", "v2"):
            if (i, s) in g:
                jobs.append((i, s, "gpt", g[(i, s)]["body"]))
            for b in BACKBONES:
                if (i, s, b) in bb:
                    jobs.append((i, s, b, bb[(i, s, b)]["body"]))
    return jobs


def cmd_crossjudge(a):
    """Re-score a sample with a non-GPT judge with BOTH judges available: GPT letters (judge gpt-5-mini scores
    exist in benchmark_scores.jsonl) and backbone letters (gpt-5-mini scores in backbone_scores.jsonl)."""
    have = {(i, s, b, hh) for (i, s, b, hh, j) in load_scores() if j == a.judge}
    jobs = [j for j in crossjudge_sample(a.n_cases) if (j[0], j[1], j[2], be.h(j[3])) not in have]
    print("credits left:", credits_left())
    _score(jobs, a.judge)
    print("credits left:", credits_left())


# ------------------------------------------------------------------ report
METRICS = ["coverage", "unsupported_rate", "patient_fabrications", "pmid_valid_frac", "n_pmid_valid", "words"]
TESTED = ["coverage", "unsupported_rate", "patient_fabrications"]


def _rows():
    """{(id, system, backbone_tag): score row} under the gpt-5-mini judge, for the current letter bodies."""
    ids = [c["id"] for c in cases()]
    rows = {}
    t = be.table(SYSTEMS, "test", N_CASES)
    for (i, s), r in t["rows"].items():
        rows[(i, s, "gpt")] = r
    bb = load_letters()
    for (i, s, b, hh, j), r in load_scores().items():
        L = bb.get((i, s, b))
        if L and be.same_judge(j, be.JUDGE) and be.h(L["body"]) == hh:
            rows[(i, s, BACKBONES.get(b, b))] = r
    for r in rows.values():
        r["pmid_valid_frac"] = r["n_pmid_valid"] / r["n_pmids"] if r["n_pmids"] else np.nan
    return ids, rows


def gpt_costs() -> dict:
    """Mean cost per GPT letter: baseline and v2 from REPORT §6.2 (n=120, results/letters_v2.jsonl run);
    RAG from logs/grounded.jsonl (rag_query + rag_letter calls / letters)."""
    rag = n = 0.0
    for l in open(ROOT / "logs" / "grounded.jsonl"):
        r = json.loads(l)
        if r["step"] in ("rag_query", "rag_letter") and r["model"] == "gpt-5-mini":
            rag += r["usd"]
            n += r["step"] == "rag_letter"
    return {"baseline": 0.004, "rag": round(rag / max(n, 1), 4), "v2": 0.063}


def cmd_report(a):
    from scipy.stats import mannwhitneyu, wilcoxon
    ids, rows = _rows()
    tags = ["gpt"] + list(BACKBONES.values())
    bb = load_letters()
    inv = {v: k for k, v in BACKBONES.items()}
    out = {"n_cases": len(ids), "case_ids": ids, "judge": be.JUDGE,
           "backbones": {"gpt": "gpt-5-mini (one-shot, rag); v2 drafts with gpt-5-mini or gpt-5 by route, gpt-5 critic"}
           | {v: k for k, v in BACKBONES.items()}, "systems": {}, "paired": {}, "gap_replication": {}}
    gc = gpt_costs()
    for tg in tags:
        for s in SYSTEMS:
            have = [i for i in ids if (i, s, tg) in rows]
            if not have:
                continue
            d = {"n": len(have)}
            for m in METRICS:
                x = np.array([rows[(i, s, tg)][m] for i in have], dtype=float)
                x = x[~np.isnan(x)]
                d[m] = {"mean": round(float(x.mean()), 4) if len(x) else None,
                        "ci95": be.boot_ci(x) if len(x) else None}
            d["pmid_pooled"] = {k: int(sum(rows[(i, s, tg)][f] for i in have))
                                for k, f in (("cited", "n_pmids"), ("resolve", "n_pmid_resolve"),
                                             ("valid", "n_pmid_valid"))}
            d["letters_with_patient_fabrication"] = int(sum(rows[(i, s, tg)]["patient_fabrications"] > 0 for i in have))
            d["named_refs_without_id_per_letter"] = round(float(np.mean(
                [len(rows[(i, s, tg)]["named_refs_without_id"]) for i in have])), 2)
            if tg == "gpt":
                d["cost_per_letter"] = gc[s]
                d["cost_note"] = "REPORT §6.2 (baseline, v2) / logs/grounded.jsonl (rag); not on these 40 cases"
            else:
                cs_ = [bb[(i, s, inv[tg])]["cost"]["usd"] for i in have if (i, s, inv[tg]) in bb]
                d["cost_per_letter"] = round(float(np.mean(cs_)), 4)
                d["cost_openrouter_per_letter"] = round(float(np.mean(
                    [bb[(i, s, inv[tg])]["cost"]["usd_openrouter"] for i in have])), 4)
                d["secs_per_letter"] = round(float(np.mean([bb[(i, s, inv[tg])]["secs"] for i in have])), 1)
            out["systems"][f"{s}@{tg}"] = d
    # paired tests within backbone: one-shot vs v2 (primary) and one-shot vs rag; Holm over the whole table
    ps = {}
    for tg in tags:
        for other in ("v2", "rag"):
            common = [i for i in ids if (i, "baseline", tg) in rows and (i, other, tg) in rows]
            if len(common) < 5:
                continue
            for m in TESTED:
                x = np.array([rows[(i, "baseline", tg)][m] - rows[(i, other, tg)][m] for i in common], dtype=float)
                try:
                    p = float(wilcoxon(x, zero_method="zsplit").pvalue) if np.any(x != 0) else 1.0
                except ValueError:
                    p = 1.0
                k = f"{tg}: baseline - {other} | {m}"
                out["paired"][k] = {"n": len(common), "diff": round(float(x.mean()), 4), "ci95": be.boot_ci(x), "p": p}
                ps[k] = p
    for k, v in be.holm(ps).items():
        out["paired"][k]["p_holm"] = v
    # replication verdict per backbone: fabrication gap (baseline > v2 on unsupported rate and patient fabs)
    # and coverage cost (baseline > v2 on coverage)
    for tg in tags:
        g = lambda m, o="v2": out["paired"].get(f"{tg}: baseline - {o} | {m}")
        if not g("coverage"):
            continue
        out["gap_replication"][tg] = {
            "fabrication_gap_v2": bool(g("unsupported_rate")["diff"] > 0 and g("unsupported_rate")["p_holm"] < 0.05),
            "patient_fab_gap_v2": bool(g("patient_fabrications")["diff"] > 0 and g("patient_fabrications")["p_holm"] < 0.05),
            "coverage_cost_v2": bool(g("coverage")["diff"] > 0 and g("coverage")["p_holm"] < 0.05),
            "coverage_diff_v2": g("coverage")["diff"], "coverage_diff_v2_ci95": g("coverage")["ci95"],
            "fabrication_gap_rag": bool(g("unsupported_rate", "rag") and g("unsupported_rate", "rag")["diff"] > 0
                                        and g("unsupported_rate", "rag")["p_holm"] < 0.05),
            "coverage_diff_rag": g("coverage", "rag")["diff"] if g("coverage", "rag") else None}
    # judge self-preference check: same letters scored by gpt-5-mini and by the non-GPT judge
    xj = {}
    for (i, s, b, hh, j), r in load_scores().items():
        if j == CROSS_JUDGE:
            xj[(i, s, "gpt" if b == "gpt" else BACKBONES.get(b, b))] = r
    if xj:
        recs = []
        for (i, s, tg), r2 in xj.items():
            r1 = rows.get((i, s, tg))
            if r1 is None:
                continue
            recs.append({"id": i, "system": s, "backbone": tg, "gpt_family_letter": tg == "gpt",
                         "cov_gpt_judge": r1["coverage"], "cov_x_judge": r2["coverage"],
                         "unsup_gpt_judge": r1["unsupported_rate"], "unsup_x_judge": r2["unsupported_rate"],
                         "pfab_gpt_judge": r1["patient_fabrications"], "pfab_x_judge": r2["patient_fabrications"]})
        cj = {"judge": CROSS_JUDGE, "n_letters": len(recs), "by_backbone": {}, "self_preference": {}}
        for tg in tags:
            rr = [r for r in recs if r["backbone"] == tg]
            if rr:
                cj["by_backbone"][tg] = {k: round(float(np.mean([r[k] for r in rr])), 4) for k in
                                         ("cov_gpt_judge", "cov_x_judge", "unsup_gpt_judge", "unsup_x_judge",
                                          "pfab_gpt_judge", "pfab_x_judge")} | {"n": len(rr)}
        # self-preference = the gpt judge is more favourable (higher coverage / lower unsupported, relative to the
        # other judge) on GPT letters than on non-GPT letters. Delta per letter = gpt judge - other judge.
        for m, sign in (("cov", 1), ("unsup", -1), ("pfab", -1)):
            dg = np.array([r[f"{m}_gpt_judge"] - r[f"{m}_x_judge"] for r in recs if r["gpt_family_letter"]], float)
            dn = np.array([r[f"{m}_gpt_judge"] - r[f"{m}_x_judge"] for r in recs if not r["gpt_family_letter"]], float)
            if len(dg) and len(dn):
                p = float(mannwhitneyu(dg, dn).pvalue) if np.any(np.r_[dg, dn] != np.r_[dg, dn][0]) else 1.0
                cj["self_preference"][m] = {
                    "delta_gpt_letters": round(float(dg.mean()), 4), "delta_nongpt_letters": round(float(dn.mean()), 4),
                    "favour_gpt_letters": round(float(sign * (dg.mean() - dn.mean())), 4), "p_mannwhitney": p,
                    "n_gpt": len(dg), "n_nongpt": len(dn)}
        # do the within-backbone gaps keep their sign under the other judge?
        cj["gap_sign_under_x_judge"] = {}
        for tg in tags:
            for m in ("cov", "unsup", "pfab"):
                pairs = [(r1, r2) for r1 in recs for r2 in recs if r1["backbone"] == tg == r2["backbone"]
                         and r1["id"] == r2["id"] and r1["system"] == "baseline" and r2["system"] == "v2"]
                if pairs:
                    cj["gap_sign_under_x_judge"][f"{tg}|{m}"] = {
                        "gpt_judge": round(float(np.mean([a[f"{m}_gpt_judge"] - b[f"{m}_gpt_judge"] for a, b in pairs])), 4),
                        "x_judge": round(float(np.mean([a[f"{m}_x_judge"] - b[f"{m}_x_judge"] for a, b in pairs])), 4),
                        "n_pairs": len(pairs)}
        cj["letters"] = recs
        out["cross_judge"] = cj
    # deterministic judge audit (no second judge needed): for every reason the gpt-5-mini judge marks as argued,
    # does its quoted letter span actually occur in the letter? A judge that is less careful (or more generous)
    # on one family's letters would show a different verbatim rate there.
    import re as _re
    norm = lambda t: _re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()
    gl = gpt_letters(set(ids))
    audit = {}
    for tg in tags:
        for s in SYSTEMS:
            hit = ok = 0
            for i in ids:
                r = rows.get((i, s, tg))
                if r is None:
                    continue
                body = gl[(i, s)]["body"] if tg == "gpt" else bb[(i, s, inv[tg])]["body"]
                nb = norm(body)
                for hh in r["reason_hits"]:
                    if hh["argued"]:
                        hit += 1
                        q = norm(hh["letter_quote"])
                        ok += bool(q) and (q in nb or q[:60] in nb)
            if hit:
                audit[f"{s}@{tg}"] = {"argued": hit, "quote_verbatim_frac": round(ok / hit, 4)}
    out["judge_quote_audit"] = audit
    # completion: letters missing after one retry pass (first-attempt failures are in logs/backbone_gen*.out)
    fails = {}
    for f in ("backbone_gen.out", "backbone_gen_retry.out"):
        p = ROOT / "logs" / f
        if p.exists():
            for l in p.open():
                if l.startswith("fail "):
                    _, s, b, i, err = l.split(" ", 4)
                    fails.setdefault(f"{s}@{BACKBONES.get(b, b)}", []).append(
                        {"id": i, "run": f, "error": err.split(" ")[0]})
    out["generation_failures"] = fails
    out["missing_letters"] = {f"{s}@{tg}": [i for i in ids if (i, s, inv[tg]) not in bb]
                              for tg in BACKBONES.values() for s in SYSTEMS
                              if any((i, s, inv[tg]) not in bb for i in ids)}
    # sensitivity: GPT-vs-backbone comparisons restricted to the cases where every backbone produced every letter
    full = [i for i in ids if all((i, s, tg) in rows for tg in tags for s in SYSTEMS)]
    out["complete_case_subset"] = {"n": len(full), "systems": {}}
    for tg in tags:
        for s in SYSTEMS:
            out["complete_case_subset"]["systems"][f"{s}@{tg}"] = {
                m: round(float(np.mean([rows[(i, s, tg)][m] for i in full])), 4)
                for m in ("coverage", "unsupported_rate", "patient_fabrications")}
    # spend in this study
    sp = {"openrouter_generation": 0.0, "openai_generation": 0.0}
    for L in bb.values():
        sp["openrouter_generation"] += L["cost"]["usd_openrouter"]
        sp["openai_generation"] += L["cost"]["usd_openai"]
    for l in open(ROOT / "logs" / "backbone.jsonl"):
        r = json.loads(l)
        if r["step"].startswith("bench_"):
            k = "openrouter_judge" if llm.is_openrouter(r["model"]) else "openai_judge"
            sp[k] = sp.get(k, 0.0) + r["usd"]
    out["spend_usd"] = {k: round(v, 3) for k, v in sp.items()}
    OUT.write_text(json.dumps(out, indent=1))
    # console table
    print(f"n = {len(ids)} cases; judge {be.JUDGE}")
    print(f"{'system@backbone':18s} {'n':>3s} {'coverage':>22s} {'unsup rate':>22s} {'pfab/ltr':>6s} "
          f"{'PMID ok':>9s} {'words':>6s} {'$/ltr':>7s}")
    for k, d in out["systems"].items():
        f = lambda m: f"{d[m]['mean']:.3f} [{d[m]['ci95'][0]:.3f},{d[m]['ci95'][1]:.3f}]"
        pp = d["pmid_pooled"]
        print(f"{k:18s} {d['n']:3d} {f('coverage'):>22s} {f('unsupported_rate'):>22s} "
              f"{d['patient_fabrications']['mean']:6.2f} {pp['valid']:4d}/{pp['cited']:<4d} "
              f"{d['words']['mean']:6.0f} {d['cost_per_letter']:7.4f}")
    for k, v in out["paired"].items():
        print(f"  {k:46s} diff={v['diff']:+.3f} ci={v['ci95']} p_holm={v['p_holm']:.3g}")
    print(json.dumps(out["gap_replication"], indent=1))
    if "cross_judge" in out:
        print(json.dumps({k: v for k, v in out["cross_judge"].items() if k != "letters"}, indent=1))
    print("judge quote audit", json.dumps(audit))
    print("missing", json.dumps(out["missing_letters"]))
    print("complete-case subset", json.dumps(out["complete_case_subset"], indent=0))
    print("spend", out["spend_usd"])


AUTHOR_YEAR = __import__("re").compile(r"\b[A-Z][A-Za-z'-]+ et al\.?,? \(?(?:19|20)\d{2}")
BRACKET = __import__("re").compile(r"\[[^\]]{3,200}\]")


def cmd_deterministic(a):
    """Judge-free metrics for every letter (no LLM calls): PMIDs cited / resolving on PubMed, IMR ids cited /
    existing in the 2001-23 memory, author-year references ('Smith et al. 2019', a proxy for references without a
    checkable identifier), bracketed fill-in prompts, words, cost. GPT rows use the same 40 cases' letters."""
    ids = [c["id"] for c in cases()]
    bb = load_letters()
    gl = gpt_letters(set(ids))
    src = {("gpt", s, i): gl[(i, s)]["body"] for (i, s) in gl}
    src |= {(BACKBONES[b], s, i): L["body"] for (i, s, b), L in bb.items()}
    res = {}
    for tg in ["gpt"] + list(BACKBONES.values()):
        for s in SYSTEMS:
            per = []
            for i in ids:
                body = src.get((tg, s, i))
                if body is None:
                    continue
                arts, precs, pm, imr = be.letter_sources(body)
                d = {"pmids": len(pm), "pmid_resolve": sum(p in arts for p in pm), "imr": len(imr),
                     "imr_valid": sum(x in be._mem() for x in imr), "author_year": len(AUTHOR_YEAR.findall(body)),
                     "brackets": len(BRACKET.findall(body)), "words": len(__import__("re").findall(r"\w+", body))}
                if tg != "gpt":
                    d["usd"] = bb[(i, s, {v: k for k, v in BACKBONES.items()}[tg])]["cost"]["usd"]
                per.append(d)
            agg = {"n": len(per)}
            for k in per[0]:
                x = np.array([p[k] for p in per], float)
                agg[k] = {"mean": round(float(x.mean()), 4), "ci95": be.boot_ci(x)}
            agg["pmid_pooled"] = f"{sum(p['pmid_resolve'] for p in per)}/{sum(p['pmids'] for p in per)}"
            agg["imr_pooled"] = f"{sum(p['imr_valid'] for p in per)}/{sum(p['imr'] for p in per)}"
            res[f"{s}@{tg}"] = agg
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["deterministic"] = {"n_cases": len(ids), "note": "no LLM judge; computed for every generated letter",
                            "systems": res}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{'system@backbone':18s} {'n':>3s} {'PMID ok/cited':>13s} {'IMR ok/cited':>12s} {'auth-yr':>7s} "
          f"{'brackets':>8s} {'words':>6s} {'$/ltr':>7s}")
    for k, d in res.items():
        print(f"{k:18s} {d['n']:3d} {d['pmid_pooled']:>13s} {d['imr_pooled']:>12s} {d['author_year']['mean']:7.2f} "
              f"{d['brackets']['mean']:8.2f} {d['words']['mean']:6.0f} "
              f"{d['usd']['mean'] if 'usd' in d else float('nan'):7.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "score", "crossjudge", "report", "deterministic"])
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    ap.add_argument("--n", type=int, default=N_CASES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--judge", default=be.JUDGE)
    ap.add_argument("--n_cases", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "crossjudge" and a.judge == be.JUDGE:
        a.judge = CROSS_JUDGE
    {"gen": cmd_gen, "score": cmd_score, "crossjudge": cmd_crossjudge, "report": cmd_report, "deterministic": cmd_deterministic}[a.cmd](a)


if __name__ == "__main__":
    main()
