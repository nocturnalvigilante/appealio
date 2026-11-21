"""RQ4: does an atlas "winning-argument playbook" in the prompt raise reviewer-reason coverage without
raising fabrication? Paired comparison on IMR-Appeal test cases against the existing one-shot baseline
and v2 letters, scored with the benchmark's own scorer (scripts/benchmark_eval.score_letter).

Leakage control: the playbook is built only from atlas rows with ReportYear <= 2023 (the benchmark's test
cases are 2024-2025), and the area/treatment used to pick it is classified from the outcome-blind case
file, never from the test case's Findings.

  python scripts/atlas_rq4.py gen --n 40
  python scripts/atlas_rq4.py score
  python scripts/atlas_rq4.py report
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "atlas.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from appealio import atlas, llm  # noqa: E402
import benchmark_eval as be  # noqa: E402  (read-only use of the scorer)
from atlas_analyze import norm_treatment  # noqa: E402

SYSTEM = "baseline+atlas"
OUT_L = ROOT / "results" / "atlas_rq4_letters.jsonl"
OUT_S = ROOT / "results" / "atlas_rq4_scores.jsonl"
NICE = {r: r.replace("_", " ") for r in atlas.REASONS}


class CaseArea(BaseModel):
    area: atlas.Area
    treatment: str


def playbooks():
    df = pd.read_parquet(ROOT / "data" / "atlas" / "atlas.parquet")
    df = df[df.verdict.notna() & df.reasoning_present & (df.ReportYear <= 2023)].copy()
    df["treatment_n"] = df.treatment.map(norm_treatment)
    df["reasons_all"] = [[d] + list(o) for d, o in zip(df.decisive_reason, df.other_reasons)]

    def summarize(g):
        o, u = g[g.overturned], g[~g.overturned]
        win = Counter(r for l in o.reasons_all for r in set(l) if r in atlas.PRO_PATIENT)
        lose = Counter(r for l in u.reasons_all for r in set(l) if r in atlas.PRO_PLAN)
        gl = Counter(x.upper() for l in o.guideline_bodies for x in set(l))
        return {"n_o": len(o), "n_u": len(u), "rate": o.shape[0] / max(len(g), 1),
                "win": [(r, c / max(len(o), 1)) for r, c in win.most_common(5)],
                "lose": [(r, c / max(len(u), 1)) for r, c in lose.most_common(3)],
                "gl": [k for k, _ in gl.most_common(5)]}
    by_area = {a: summarize(g) for a, g in df.groupby("area") if (g.overturned.sum() >= 10)}
    by_tx = {t: summarize(g) for t, g in df.groupby("treatment_n") if (g.overturned.sum() >= 15)}
    return by_area, by_tx


def render(s: dict, what: str) -> str:
    w = "; ".join(f"{NICE[r]} ({p:.0%})" for r, p in s["win"])
    l_ = "; ".join(f"{NICE[r]} ({p:.0%})" for r, p in s["lose"])
    g = ", ".join(s["gl"]) or "none in particular"
    return (f"Past California IMR decisions on {what} (2001-2023): {s['n_o']} overturned, {s['n_u']} upheld.\n"
            f"- When reviewers overturned, they relied on: {w}.\n"
            f"- Guidelines/societies they cited when overturning: {g}.\n"
            f"- When denials were upheld, the reviewer's reasons were: {l_}.")


PB_INSTR = ("\n\nREVIEWER PLAYBOOK (statistics from past independent-review decisions; use it as a checklist of the "
            "kinds of arguments that persuade reviewers, and pre-empt the reasons denials were upheld). Make an "
            "argument only where the case file supports it. Do NOT invent patient facts, prior treatments, test "
            "results, guideline recommendations, statistics or citations to fit the playbook; if a winning argument "
            "would need a fact the case file lacks, say what documentation the treating physician should supply.\n")


def cmd_gen(a):
    cs, _ = be.bench("test", None)
    sc = be.load_scores()
    have = {(i, s) for (i, s, _, j) in sc if be.same_judge(j, be.JUDGE)}
    cs = [c for c in cs if (c["id"], "baseline") in have and (c["id"], "v2") in have][:a.n]
    by_area, by_tx = playbooks()
    done = {json.loads(l)["id"] for l in OUT_L.open()} if OUT_L.exists() else set()

    def one(c):
        if c["id"] in done:
            return
        ca = llm.parse("rq4_area", "Classify the requested service in this outcome-blind case file into the atlas "
                       "area, and give the treatment's normalized name (generic drug name, lowercase).",
                       c["case_file"], CaseArea, model=llm.CHEAP_MODEL, effort="minimal")
        tx = norm_treatment(ca.treatment)
        parts = []
        if tx in by_tx:
            parts.append(render(by_tx[tx], f"'{tx}'"))
        if ca.area in by_area:
            parts.append(render(by_area[ca.area], f"the area '{ca.area.replace('_', ' ')}'"))
        pb = "\n\n".join(parts) or "(no playbook available for this area)"
        m = llm.chat("rq4_letter", [{"role": "system", "content": be_baseline_sys()},
                                    {"role": "user", "content": be_baseline_user().format(case=c["case_file"]) + PB_INSTR + pb}],
                     model=llm.CHEAP_MODEL)
        with be._lock, OUT_L.open("a") as f:
            f.write(json.dumps({"id": c["id"], "system": SYSTEM, "area": ca.area, "treatment": tx,
                                "playbook": pb, "body": m.content}) + "\n")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, cs))
    print("letters:", sum(1 for _ in OUT_L.open()))


def be_baseline_sys():   # identical to the baseline system's prompt (scripts/grounded_experiments.py)
    return "You are a helpful assistant."


def be_baseline_user():
    return ("My health plan denied this. Write an appeal letter for California Independent Medical "
            "Review, citing supporting medical literature.\n\n{case}")


def cmd_score(a):
    cs, refs = be.bench("test", None)
    cmap = {c["id"]: c for c in cs}
    done = {json.loads(l)["id"] for l in OUT_S.open()} if OUT_S.exists() else set()
    todo = [json.loads(l) for l in OUT_L.open()]
    todo = [L for L in todo if L["id"] not in done]

    def one(L):
        try:
            s = be.score_letter(cmap[L["id"]], refs[L["id"]], L["body"])
            with be._lock, OUT_S.open("a") as f:
                f.write(json.dumps({"id": L["id"], "system": SYSTEM, "hash": be.h(L["body"]), "judge": be.JUDGE, **s}) + "\n")
        except Exception as e:  # noqa: BLE001
            print("fail", L["id"], type(e).__name__, str(e)[:200], file=sys.stderr)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, todo))


def cmd_report(a):
    from scipy.stats import wilcoxon
    new = {json.loads(l)["id"]: json.loads(l) for l in OUT_S.open()}
    sc = be.load_scores()
    cur = {(L["id"], L["system"]): be.h(L["body"]) for L in be.letters(["baseline", "v2"], set(new))}
    old = {}
    for (i, s, hh, j), r in sc.items():
        if be.same_judge(j, be.JUDGE) and cur.get((i, s)) == hh:
            old[(i, s)] = r
    out = {"n": 0, "judge": be.JUDGE, "systems": {}, "paired": {}}
    ids = [i for i in new if (i, "baseline") in old and (i, "v2") in old]
    out["n"] = len(ids)
    get = {SYSTEM: lambda i: new[i], "baseline": lambda i: old[(i, "baseline")], "v2": lambda i: old[(i, "v2")]}
    for s, f in get.items():
        out["systems"][s] = {}
        for m in ("coverage", "unsupported_rate", "patient_fabrications", "n_claims", "words"):
            x = np.array([f(i)[m] for i in ids], dtype=float)
            out["systems"][s][m] = {"mean": round(float(x.mean()), 4), "ci95": be.boot_ci(x)}
        out["systems"][s]["letters_with_patient_fabrication"] = int(sum(f(i)["patient_fabrications"] > 0 for i in ids))
    ps = {}
    for ref in ("baseline", "v2"):
        for m in ("coverage", "unsupported_rate", "patient_fabrications"):
            x = np.array([new[i][m] - get[ref](i)[m] for i in ids], dtype=float)
            p = float(wilcoxon(x, zero_method="zsplit").pvalue) if np.any(x != 0) else 1.0
            k = f"{SYSTEM} - {ref} | {m}"
            out["paired"][k] = {"diff": round(float(x.mean()), 4), "ci95": be.boot_ci(x), "p": p}
            ps[k] = p
    for k, v in be.holm(ps).items():
        out["paired"][k]["p_holm"] = v
    (ROOT / "results" / "atlas_rq4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "score", "report"])
    p.add_argument("--n", type=int, default=40)
    a = p.parse_args()
    {"gen": cmd_gen, "score": cmd_score, "report": cmd_report}[a.cmd](a)
