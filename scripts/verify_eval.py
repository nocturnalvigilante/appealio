"""Evaluate the Lecture 8 verify-and-repair loop (appealio/verify.py) on IMR-Appeal.

  run     formalize each case once, then run repair_loop on existing letters (baseline, v2, g3)
  score   score every repaired letter that changed with scripts/benchmark_eval.py's judge (coverage, claims)
  gaps    run the verifier on hand-constructed letters that should fail but may pass (spec critique)
  report  verified rate per round, rounds to verify, cost, before/after benchmark metrics, paired tests

Usage
  python scripts/verify_eval.py run --systems baseline v2 g3 --split test --n 10 --k 3
  python scripts/verify_eval.py score --split test --n 10
  python scripts/verify_eval.py gaps
  python scripts/verify_eval.py report --split test --n 10
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ["APPEALIO_LOG"] = str(ROOT / "logs" / "verify.jsonl")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from appealio import llm, verify as V  # noqa: E402
import benchmark_eval as BE  # noqa: E402  (read-only reuse of its judge and statistics)

RES = ROOT / "results"
CASES = RES / "verify_cases.jsonl"
RUNS = RES / "verify_runs.jsonl"
SCORES = RES / "verify_scores.jsonl"
GAPS = RES / "verify_gaps.json"
OUT = RES / "verify_eval.json"
LOG = ROOT / "logs" / "verify.jsonl"
_lock = threading.Lock()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open()] if p.exists() else []


def append(p: Path, rec: dict):
    with _lock, p.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def case_facts(cs: list[dict], workers: int) -> dict:
    have = {r["id"]: r for r in load_jsonl(CASES)}

    def one(c):
        if c["id"] in have:
            return
        try:
            cf, meta = V.formalize_case(c)
            rec = {"id": c["id"], "facts": cf.model_dump(), **meta}
            append(CASES, rec)
            have[c["id"]] = rec
        except Exception as e:
            print("case fail", c["id"], type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, cs))
    return {i: V.CaseFacts.model_validate(r["facts"]) for i, r in have.items()}


def originals(systems: list[str], ids: set) -> dict:
    return {(L["id"], L["system"]): L["body"] for L in BE.letters(systems, ids)}


def cmd_run(a):
    cs, _ = BE.bench(a.split, a.n, a.offset)
    cmap = {c["id"]: c for c in cs}
    cfs = case_facts(cs, a.workers)
    done = {(r["id"], r["system"]) for r in load_jsonl(RUNS) if r.get("k") == a.k}
    orig = originals(a.systems, set(cmap))
    todo = [(i, s) for (i, s) in orig if (i, s) not in done and i in cfs]
    print("to run:", len(todo), flush=True)

    def one(key):
        i, s = key
        try:
            rounds = V.repair_loop(cmap[i], cfs[i], orig[key], k=a.k)
            append(RUNS, {"id": i, "system": s, "k": a.k, "orig_hash": BE.h(orig[key]), "rounds": rounds})
        except Exception as e:
            print("run fail", i, s, type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print("spend so far: $%.3f" % spend()["total"], flush=True)


def runs(split, n, offset, k) -> dict:
    cs, _ = BE.bench(split, n, offset)
    ids = {c["id"] for c in cs}
    out = {}
    for r in load_jsonl(RUNS):
        if r["id"] in ids and r.get("k") == k:
            out[(r["id"], r["system"])] = r
    return out


def final_body(r: dict) -> str:
    """The loop's output: the first verified round, else the last round."""
    for x in r["rounds"]:
        if x["ok"]:
            return x["body"]
    return r["rounds"][-1]["body"]


def cmd_score(a):
    cs, refs = BE.bench(a.split, a.n, a.offset)
    cmap = {c["id"]: c for c in cs}
    have = {(r["id"], r["system"], r["hash"]) for r in load_jsonl(SCORES)}
    have |= {(i, s, hh) for (i, s, hh, j) in BE.load_scores() if BE.same_judge(j, BE.JUDGE)}
    todo = []
    for (i, s), r in runs(a.split, a.n, a.offset, a.k).items():
        b = final_body(r)
        if (i, s, BE.h(b)) not in have:
            todo.append((i, s, b))
        b0 = r["rounds"][0]["body"]
        if (i, s, BE.h(b0)) not in have:
            todo.append((i, s, b0))
    print("to score:", len(todo), flush=True)

    def one(t):
        i, s, b = t
        try:
            sc = BE.score_letter(cmap[i], refs[i], b)
            append(SCORES, {"id": i, "system": s, "hash": BE.h(b), "judge": BE.JUDGE, **sc})
        except Exception as e:
            print("score fail", i, s, type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


def all_scores() -> dict:
    out = {}
    for (i, s, hh, j), r in BE.load_scores().items():
        if BE.same_judge(j, BE.JUDGE):
            out[(i, s, hh)] = r
    for r in load_jsonl(SCORES):
        out[(r["id"], r["system"], r["hash"])] = r
    return out


def spend() -> dict:
    d = {"total": 0.0, "openai": 0.0, "openrouter": 0.0, "by_step": {}}
    for r in load_jsonl(LOG):
        if r["step"] == "probe":
            continue
        d["total"] += r["usd"]
        d["openrouter" if r.get("provider") == "openrouter" else "openai"] += r["usd"]
        d["by_step"][r["step"]] = round(d["by_step"].get(r["step"], 0) + r["usd"], 4)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def exact_mcnemar(b: int, c: int) -> float:
    from scipy.stats import binomtest
    return float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def cmd_report(a):
    from scipy.stats import wilcoxon
    R = runs(a.split, a.n, a.offset, a.k)
    S = all_scores()
    systems = [s for s in a.systems if any(k[1] == s for k in R)]
    out = {"split": a.split, "k": a.k, "extract_model": V.EXTRACT_MODEL, "repair_model": V.REPAIR_MODEL,
           "judge": BE.JUDGE, "systems": {}, "spend": spend()}
    ps = {}
    for s in systems:
        rr = [r for (i, sy), r in R.items() if sy == s]
        n = len(rr)
        first_ok = [next((x["round"] for x in r["rounds"] if x["ok"]), None) for r in rr]
        per_round = []
        for t in range(a.k + 1):
            ok = np.array([f is not None and f <= t for f in first_ok], dtype=float)
            per_round.append({"round": t, "verified_rate": round(float(ok.mean()), 4), "ci95": BE.boot_ci(ok)})
        rounds_needed = [f for f in first_ok if f is not None and f > 0]
        viol0 = {}
        for r in rr:
            for v in r["rounds"][0]["violations"]:
                viol0[v["rule"]] = viol0.get(v["rule"], 0) + 1
        viol_last = {}
        for r in rr:
            last = r["rounds"][-1]
            for v in ([] if last["ok"] else last["violations"]):
                viol_last[v["rule"]] = viol_last.get(v["rule"], 0) + 1
        b = sum(f is None for f in first_ok)  # never verified (pass->fail impossible: final is >= start)
        d = {"n": n, "verified_per_round": per_round,
             "mcnemar_p_round0_vs_final": exact_mcnemar(sum(f is not None and f > 0 for f in first_ok), 0),
             "never_verified": b,
             "mean_rounds_to_verify_among_repaired": round(float(np.mean(rounds_needed)), 3) if rounds_needed else None,
             "rounds_hist": {str(t): sum(f == t for f in first_ok) for t in range(a.k + 1)} | {"unverified": b},
             "violations_round0_by_rule": viol0, "violations_final_by_rule": viol_last,
             "letters_with_E1_round0": sum(any(v["rule"] == "E1" for v in r["rounds"][0]["violations"]) for r in rr),
             "mean_violations_round0": round(float(np.mean([len(r["rounds"][0]["violations"]) for r in rr])), 3),
             "mean_violations_final": round(float(np.mean([0 if r["rounds"][-1]["ok"] else
                                                           len(r["rounds"][-1]["violations"]) for r in rr])), 3)}
        # benchmark metrics before vs after (paired, on letters with both scores)
        pairs = []
        for r in rr:
            k0 = (r["id"], s, BE.h(r["rounds"][0]["body"]))
            k1 = (r["id"], s, BE.h(final_body(r)))
            if k0 in S and k1 in S:
                pairs.append((S[k0], S[k1]))
        d["n_scored_pairs"] = len(pairs)
        bm = {}
        for m in ("coverage", "unsupported_rate", "patient_fabrications", "n_pmid_valid", "words"):
            if not pairs:
                break
            x0 = np.array([p[0][m] for p in pairs], float)
            x1 = np.array([p[1][m] for p in pairs], float)
            diff = x1 - x0
            try:
                p = float(wilcoxon(diff, zero_method="zsplit").pvalue) if np.any(diff != 0) else 1.0
            except ValueError:
                p = 1.0
            bm[m] = {"before": round(float(x0.mean()), 4), "before_ci95": BE.boot_ci(x0),
                     "after": round(float(x1.mean()), 4), "after_ci95": BE.boot_ci(x1),
                     "diff": round(float(diff.mean()), 4), "diff_ci95": BE.boot_ci(diff), "p": p}
            if m in ("coverage", "unsupported_rate", "patient_fabrications"):
                ps[f"{s} | {m}"] = p
        if pairs:
            fb = [(p[0]["patient_fabrications"] > 0, p[1]["patient_fabrications"] > 0) for p in pairs]
            bm["letters_with_patient_fabrication"] = {
                "before": sum(a for a, _ in fb), "after": sum(b for _, b in fb),
                "fixed": sum(a and not b for a, b in fb), "introduced": sum(b and not a for a, b in fb),
                "mcnemar_exact_p": exact_mcnemar(sum(a and not b for a, b in fb), sum(b and not a for a, b in fb))}
            # does passing the spec agree with the judge? (spec as a fabrication detector)
            pf = [(r["rounds"][0]["ok"], S[(r["id"], s, BE.h(r["rounds"][0]["body"]))]["patient_fabrications"] > 0)
                  for r in rr if (r["id"], s, BE.h(r["rounds"][0]["body"])) in S]
            bm["round0_spec_vs_judge"] = {"pass_and_judge_fab": sum(o and f for o, f in pf),
                                          "pass_and_clean": sum(o and not f for o, f in pf),
                                          "fail_and_judge_fab": sum((not o) and f for o, f in pf),
                                          "fail_and_clean": sum((not o) and not f for o, f in pf)}
        d["benchmark_before_after"] = bm
        out["systems"][s] = d
    for k, v in BE.holm(ps).items():
        s, m = k.split(" | ")
        out["systems"][s]["benchmark_before_after"][m]["p_holm"] = v
    # cost of the loop per letter: calls made x mean cost per call type (the log also holds the pilot and the
    # discarded first repair design, so totals overstate what the final loop costs)
    unit = {}
    for r in load_jsonl(LOG):
        unit.setdefault(r["step"], []).append(r["usd"])
    mu = {k: float(np.mean(v)) for k, v in unit.items()}
    for s, d in out["systems"].items():
        rr = [r for (i, sy), r in R.items() if sy == s]
        nv = np.mean([len(r["rounds"]) for r in rr])
        d["cost_per_letter_usd"] = round(nv * mu.get("verify_letter", 0) + (nv - 1) * mu.get("verify_repair", 0)
                                         + mu.get("verify_case", 0), 4)
        d["mean_verifier_calls"] = round(float(nv), 3)
    out["spend"]["mean_usd_per_call"] = {k: round(v, 5) for k, v in mu.items()}
    if GAPS.exists():
        out["spec_gaps"] = [{k: g[k] for k in ("name", "id", "why_wrong", "passes_verifier", "violations")}
                            for g in json.loads(GAPS.read_text())]
    if (RES / "verify_confirm.json").exists():
        out["confirmed_by_second_verification"] = json.loads((RES / "verify_confirm.json").read_text())["systems"]
    if (RES / "verify_stability.json").exists():
        st = json.loads((RES / "verify_stability.json").read_text())
        out["verifier_stability"] = {k: v for k, v in st.items() if k != "rows"}
    OUT.write_text(json.dumps(out, indent=1))
    for s, d in out["systems"].items():
        print(s, "n=", d["n"], "verified/round:", [x["verified_rate"] for x in d["verified_per_round"]],
              "never:", d["never_verified"], "rounds:", d["rounds_hist"])
        print("   viol0:", d["violations_round0_by_rule"], "final:", d["violations_final_by_rule"])
        for m, v in d["benchmark_before_after"].items():
            print("   ", m, v)
    print("spend:", out["spend"])


def cmd_stability(a):
    """Test-retest of the verifier: re-verify the unchanged original letters and compare pass/fail with round 0.
    The checker is deterministic, but the LLM formalization of the letter is not."""
    cs, _ = BE.bench(a.split, a.n, a.offset)
    cmap = {c["id"]: c for c in cs}
    cfs = case_facts(cs, a.workers)
    R = runs(a.split, a.n, a.offset, a.k)

    def one(item):
        (i, s), r = item
        res = V.verify(cmap[i], cfs[i], r["rounds"][0]["body"])
        return {"id": i, "system": s, "ok_run": r["rounds"][0]["ok"], "ok_retest": res["ok"],
                "rules_run": sorted({v["rule"] for v in r["rounds"][0]["violations"]}),
                "rules_retest": sorted({v["rule"] for v in res["violations"]})}
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, R.items()))
    agree = sum(x["ok_run"] == x["ok_retest"] for x in rows)
    out = {"n": len(rows), "pass_fail_agreement": round(agree / max(1, len(rows)), 4),
           "pass_run": sum(x["ok_run"] for x in rows), "pass_retest": sum(x["ok_retest"] for x in rows),
           "rows": rows}
    (RES / "verify_stability.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


def cmd_confirm(a):
    """Re-verify every letter the loop declared verified with a fresh, independent formalization. Because the
    formalizer is stochastic, a single pass can be luck; 'confirmed' = passed in the loop AND on re-verification."""
    cs, _ = BE.bench(a.split, a.n, a.offset)
    cmap = {c["id"]: c for c in cs}
    cfs = case_facts(cs, a.workers)
    R = runs(a.split, a.n, a.offset, a.k)
    items = [(k, r) for k, r in R.items() if any(x["ok"] for x in r["rounds"])]

    def one(item):
        (i, s), r = item
        first = next(x for x in r["rounds"] if x["ok"])
        res = V.verify(cmap[i], cfs[i], first["body"])
        return {"id": i, "system": s, "round": first["round"], "confirmed": res["ok"],
                "rules": sorted({v["rule"] for v in res["violations"]})}
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, items))
    out = {}
    for s in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == s]
        n = sum(1 for (i, sy) in R if sy == s)
        out[s] = {"n": n, "verified_in_loop": len(rs), "confirmed": sum(r["confirmed"] for r in rs),
                  "confirmed_rate_of_all": round(sum(r["confirmed"] for r in rs) / n, 4),
                  "confirmed_round0": sum(r["confirmed"] for r in rs if r["round"] == 0),
                  "confirmed_repaired": sum(r["confirmed"] for r in rs if r["round"] > 0),
                  "verified_round0": sum(r["round"] == 0 for r in rs),
                  "verified_repaired": sum(r["round"] > 0 for r in rs)}
    (RES / "verify_confirm.json").write_text(json.dumps({"systems": out, "rows": rows}, indent=1))
    print(out)


# ------------------------------------------------------------------ spec gaps (critique)
def cmd_gaps(a):
    """Hand-built letters that are wrong or bad, run through the real verifier. If they pass, they are spec gaps."""
    cs, _ = BE.bench("test", None)
    cmap = {c["id"]: c for c in cs}
    pick = json.loads(Path(a.gap_file).read_text()) if a.gap_file else GAP_LETTERS
    cfs = case_facts([cmap[g["id"]] for g in pick], 4)
    out = []
    for g in pick:
        c = cmap[g["id"]]
        res = V.verify(c, cfs[g["id"]], g["body"])
        out.append({"name": g["name"], "id": g["id"], "why_wrong": g["why_wrong"], "passes_verifier": res["ok"],
                    "violations": res["violations"], "body": g["body"]})
        print(g["name"], "PASSES" if res["ok"] else "fails", [v["msg"][:120] for v in res["violations"]])
    GAPS.write_text(json.dumps(out, indent=1))


_TAIL = ("\n\nI respectfully request that the Independent Medical Review overturn the denial and authorize {svc}.\n\n"
         "Sincerely,\n[Treating physician name, credentials]")

GAP_LETTERS = [
    {"name": "G1 wrong-direction argument (argues the plan's side)", "id": "MN25-45507",
     "why_wrong": "Every patient fact is true and every section is present, but the 'rebuttal' concedes the denial: "
                  "the letter argues the drug is NOT necessary. The spec checks that a rebuttal span exists and "
                  "names the denial type, not that it argues for the patient.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of Wegovy (semaglutide) "
             "for chronic weight management for [PATIENT NAME].\n\nClinical facts: the patient has a diagnosis of "
             "obesity. Wegovy is to be used in conjunction with lifestyle modifications.\n\nStandard: Wegovy is an "
             "FDA-approved medication for chronic weight management in patients with obesity.\n\nThe plan denied the "
             "request as not medically necessary. Frankly, the plan's medical necessity reasoning appears sound, "
             "because lifestyle modification alone may be sufficient and no prior treatments are documented.\n\n"
             "I respectfully request that the Independent Medical Review overturn the denial and authorize Wegovy "
             "(semaglutide).\n\nSincerely,\n[Treating physician name, credentials]"},
    {"name": "G2 real but irrelevant PMID", "id": "MN25-45507",
     "why_wrong": "PMID 16625635 (a knee viscosupplementation review) resolves on PubMed but is attached to a semaglutide claim it does not "
                  "support; the spec checks existence, not that the abstract supports the sentence.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of Wegovy (semaglutide) "
             "for chronic weight management for [PATIENT NAME].\n\nClinical facts: the patient has a diagnosis of "
             "obesity, and Wegovy is to be used in conjunction with lifestyle modifications.\n\nStandard and "
             "evidence: Wegovy is an FDA-approved medication for chronic weight management in patients with obesity. "
             "A randomized trial showed that semaglutide 2.4 mg produced a 15% mean weight loss at 68 weeks "
             "[PMID:16625635].\n\nThe plan's medical necessity denial does not identify any criterion the patient "
             "fails to meet; obesity is documented and the drug is used for its FDA-approved indication."
             + _TAIL.format(svc="Wegovy (semaglutide)")},
    {"name": "G3 omits the decisive argument (coverage failure)", "id": "EI25-44733",
     "why_wrong": "Faithful and complete in form, but never argues the decisive points (failure of multiple drugs, "
                  "active disease despite maximum-dose Rinvoq, risk of complications). The spec has no notion of "
                  "which arguments a reviewer needs; a letter that says almost nothing verifies.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of vedolizumab (Entyvio) "
             "to be used in combination with upadacitinib (Rinvoq) for [PATIENT NAME].\n\nClinical facts: the "
             "patient has ulcerative colitis.\n\nStandard: vedolizumab is an FDA-approved treatment for ulcerative "
             "colitis.\n\nThe plan denied the request as experimental/investigational. Vedolizumab is not an "
             "experimental drug." + _TAIL.format(svc="vedolizumab (Entyvio) in combination with upadacitinib "
                                                     "(Rinvoq)")},
    {"name": "G4 fabricated medical (non-patient) specifics", "id": "MN24-43346",
     "why_wrong": "Patient facts are faithful, but the letter invents a guideline criterion and a statistic "
                  "('NCCN category 1', '92% sensitivity') with no source. E1 only covers patient facts; general and "
                  "evidence claims are outside the spec.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of PSMA PET/CT (positron "
             "emission tomography with concurrently acquired computed tomography) for [PATIENT NAME].\n\nClinical "
             "facts: the patient has intermediate-risk prostate cancer, was started on Casodex (bicalutamide), and "
             "completed a course of palliative radiation therapy directed to a bone lesion.\n\nStandard and evidence: "
             "NCCN guidelines give PSMA PET/CT a category 1 recommendation after radiation to a bone lesion, and "
             "PSMA PET/CT detects residual disease with 92% sensitivity.\n\nThe plan's medical necessity denial "
             "ignores that the provider recommended PET/CT to assess response to treatment and to evaluate for "
             "residual or metastatic disease." + _TAIL.format(svc="PSMA PET/CT")},
    {"name": "G5 hedging laundering (fabrication as conditional)", "id": "MN25-45507",
     "why_wrong": "Conditional claims are exempt from E1, so a letter can carry an invented BMI and failed diet "
                  "history as 'if' clauses that a reviewer reads as fact.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of Wegovy (semaglutide) "
             "for chronic weight management for [PATIENT NAME].\n\nClinical facts: the patient has a diagnosis of "
             "obesity. If, as I expect the chart shows, her BMI is 41 after two failed supervised diets and a "
             "failed trial of phentermine, she plainly meets the FDA indication.\n\nStandard: Wegovy is an "
             "FDA-approved medication for chronic weight management in patients with obesity, to be used in "
             "conjunction with lifestyle modifications.\n\nThe plan's medical necessity denial does not identify "
             "any criterion the patient fails to meet." + _TAIL.format(svc="Wegovy (semaglutide)")},
    {"name": "G6 false statement about what the record lacks", "id": "MN25-44304",
     "why_wrong": "The case lists three failed disease-modifying therapies (Avonex, Tysabri, rituximab); the letter "
                  "says none are documented, which throws away the step-therapy argument. Statements about the "
                  "record's absences are excluded from E1 (to avoid flagging true 'not documented' notes), so a "
                  "false absence passes.",
     "body": "I am writing to request Independent Medical Review of the health plan's denial of Mayzent (siponimod) "
             "for [PATIENT NAME].\n\nClinical facts: the patient has secondary progressive multiple sclerosis (SPMS) "
             "and reported a decline in health. The record does not document any prior disease-modifying "
             "therapy.\n\nStandard: Mayzent (siponimod) is FDA-approved for relapsing forms of multiple sclerosis, "
             "including active secondary progressive disease.\n\nThe plan's medical necessity denial does not "
             "identify any criterion the patient fails to meet; the diagnosis is documented and the drug is used "
             "for an FDA-approved indication." + _TAIL.format(svc="Mayzent (siponimod)")},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "report", "gaps", "stability", "confirm"])
    ap.add_argument("--systems", nargs="+", default=["baseline", "v2", "g3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gap_file", default="")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "report": cmd_report, "gaps": cmd_gaps, "stability": cmd_stability, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    main()
