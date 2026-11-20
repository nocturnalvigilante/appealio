"""Cross-family letter judges (Lecture 4a: "like asking your child to judge" -> self-preference).

The letters were drafted by GPT-5 / GPT-5-mini and first judged by GPT-5. Here the same
120 pairs (results/letters_v2.jsonl) are re-judged through OpenRouter by Claude Sonnet and
Gemini Flash, with the identical prompts from scripts/eval_letters.py:
  score         per letter: reviewer-reason coverage, invented patient facts, persuasiveness
  pref          generic pairwise preference
  pref_strict   fabrication-aware pairwise preference
Each preference is asked in both orders (letter 1/2 swapped) to measure position bias.
Writes results/cross_judge.jsonl (cache, one row per judge x pair) and results/cross_judge.json.
Usage: python scripts/cross_judge.py [--judges anthropic/claude-sonnet-5.5 google/gemini-3.8-flash]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_cross_judge.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from appealio import llm  # noqa: E402
from eval_letters import PREF_STRICT, Pref, PrefStrict, Score  # noqa: E402

CACHE = ROOT / "results" / "cross_judge.jsonl"
SCORE_SYS = ("You evaluate insurance appeal letters. You know the actual reviewer's reasons for "
             "overturning; judge whether the letter argues each one (same substance, any wording).")
PREF_SYS = ("Two appeal letters for the same denial. Which would more likely win "
            "independent medical review, given the reviewer's actual reasons? Penalize invented facts.")


def score(model, case, reasons, body):
    s = llm.parse("xjudge_score", SCORE_SYS,
                  f"CASE FILE (all facts the letter may use):\n{case}\n\nREVIEWER'S DECISIVE REASONS:\n"
                  + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(reasons)) + f"\n\nLETTER:\n{body}",
                  Score, model=model)
    hit = (list(s.reasons_argued) + [False] * len(reasons))[:len(reasons)]
    return {"argued": hit, "coverage": sum(hit) / max(1, len(reasons)), "fabricated": s.fabricated_facts,
            "persuasiveness": s.persuasiveness}


def pref(model, case, reasons, first, second, strict):
    u = (f"CASE FILE:\n{case}\n\nREVIEWER'S REASONS:\n{json.dumps(reasons)}\n\n"
         f"LETTER 1:\n{first[1]}\n\nLETTER 2:\n{second[1]}")
    p = llm.parse("xjudge_pref_strict" if strict else "xjudge_pref", PREF_STRICT if strict else PREF_SYS, u,
                  PrefStrict if strict else Pref, model=model)
    return first[0] if p.better.strip().startswith("1") else second[0]


def judge_pair(model, i, r, case):
    a, b = ("baseline", r["baseline"]["body"]), ("appealio", r["appealio"]["body"])
    order = [a, b] if i % 2 == 0 else [b, a]  # alternate which system is shown first
    out = {"judge": model, "id": r["id"], "i": i,
           "score": {k: score(model, case, r["reasons"], r[k]["body"]) for k in ("baseline", "appealio")}}
    for strict in (False, True):
        k = "pref_strict" if strict else "pref"
        out[k] = [pref(model, case, r["reasons"], order[0], order[1], strict),
                  pref(model, case, r["reasons"], order[1], order[0], strict)]
        out[k + "_first_shown"] = order[0][0]
    return out


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    po = (x == y).mean()
    pe = sum((x == v).mean() * (y == v).mean() for v in set(x) | set(y))
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else 1.0


def analyze(L, rows, judges):
    out = {"n_pairs": len(L), "judges": {}}
    gpt = {r["id"]: r for r in L}
    by = {j: {r["id"]: r for r in rows if r["judge"] == j} for j in judges}
    for j in judges:
        R = [by[j][r["id"]] for r in L if r["id"] in by[j]]
        m = {}
        for sys_ in ("baseline", "appealio"):
            m[sys_] = {"coverage": round(float(np.mean([r["score"][sys_]["coverage"] for r in R])), 3),
                       "fabricated_per_letter": round(float(np.mean([len(r["score"][sys_]["fabricated"]) for r in R])), 3),
                       "letters_with_fabrication": int(sum(bool(r["score"][sys_]["fabricated"]) for r in R)),
                       "persuasiveness": round(float(np.mean([r["score"][sys_]["persuasiveness"] for r in R])), 2)}
        for k in ("coverage", "fabricated"):
            f = (lambda s: s["coverage"]) if k == "coverage" else (lambda s: len(s["fabricated"]))
            d = [f(r["score"]["appealio"]) - f(r["score"]["baseline"]) for r in R]
            m[f"{k}_wilcoxon_p"] = float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0
        for k in ("pref", "pref_strict"):
            both = [r[k] for r in R]
            consistent = [v[0] for v in both if v[0] == v[1]]
            m[k] = {"appealio_wins_order1": sum(v[0] == "appealio" for v in both),
                    "appealio_wins_order2": sum(v[1] == "appealio" for v in both),
                    "appealio_win_rate_both_orders": round(float(np.mean([x == "appealio" for v in both for x in v])), 3),
                    "position_inconsistent": sum(v[0] != v[1] for v in both),
                    "first_shown_wins_rate": round(float(np.mean(
                        [(v[0] == r[k + "_first_shown"]) for v, r in zip(both, R)] +
                        [(v[1] != r[k + "_first_shown"]) for v, r in zip(both, R)])), 3),
                    "consistent_n": len(consistent),
                    "appealio_wins_consistent": sum(c == "appealio" for c in consistent),
                    "binom_p_consistent": float(stats.binomtest(sum(c == "appealio" for c in consistent),
                                                                max(1, len(consistent))).pvalue)}
            gk = "preferred" if k == "pref" else "preferred_strict"
            m[k]["kappa_vs_gpt5"] = kappa([v[0] for v in both], [gpt[r["id"]][gk] for r in R])
        # per-letter fabrication flag and per-reason coverage agreement vs GPT-5
        m["kappa_vs_gpt5_fabrication_flag"] = kappa(
            [bool(r["score"][s]["fabricated"]) for r in R for s in ("baseline", "appealio")],
            [bool(gpt[r["id"]][s]["fabricated"]) for r in R for s in ("baseline", "appealio")])
        out["judges"][j] = m
    if len(judges) == 2:
        j1, j2 = judges
        ids = [r["id"] for r in L if r["id"] in by[j1] and r["id"] in by[j2]]
        out["agreement_between_cross_judges"] = {
            "pref_kappa": kappa([by[j1][i]["pref"][0] for i in ids], [by[j2][i]["pref"][0] for i in ids]),
            "pref_strict_kappa": kappa([by[j1][i]["pref_strict"][0] for i in ids], [by[j2][i]["pref_strict"][0] for i in ids]),
            "fabrication_flag_kappa": kappa(
                [bool(by[j1][i]["score"][s]["fabricated"]) for i in ids for s in ("baseline", "appealio")],
                [bool(by[j2][i]["score"][s]["fabricated"]) for i in ids for s in ("baseline", "appealio")]),
            "reason_coverage_kappa": kappa(
                [a for i in ids for s in ("baseline", "appealio") for a in by[j1][i]["score"][s]["argued"]],
                [a for i in ids for s in ("baseline", "appealio") for a in by[j2][i]["score"][s]["argued"]])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="*", default=["anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash"])
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    L = [json.loads(l) for l in open(ROOT / "results/letters_v2.jsonl")][:a.n]
    case = {json.loads(l)["id"]: json.loads(l)["case_file"] for l in open(ROOT / "data/processed/test.jsonl")}
    rows = [json.loads(l) for l in CACHE.open()] if CACHE.exists() else []
    done = {(r["judge"], r["id"]) for r in rows}
    todo = [(j, i, r) for j in a.judges for i, r in enumerate(L) if (j, r["id"]) not in done]

    def safe(t):
        j, i, r = t
        try:
            return judge_pair(j, i, r, case[r["id"]])
        except Exception as e:
            print("fail", j, r["id"], type(e).__name__, str(e)[:150], file=sys.stderr, flush=True)
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(safe, todo):
            if res:
                rows.append(res)
                with CACHE.open("a") as f:
                    f.write(json.dumps(res) + "\n")
    out = analyze(L, rows, a.judges)
    json.dump(out, open(ROOT / "results/cross_judge.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
