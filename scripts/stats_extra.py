"""Statistical add-ons (no API calls):
  1. Disparate-impact "four-fifths" ratios (Lecture 4b, disparate impact) for every triage arm:
     selection rate = share of cases called winnable (p >= 0.5); ratio = min group / max group.
     Also the equal-opportunity ratio (true-positive rate, among cases that were in fact overturned).
  2. Letter comparison tests on results/letters_v2.jsonl (paired Wilcoxon; exact binomial for preferences).
  3. Holm-Bonferroni correction over the whole family of hypothesis tests in the report.
Writes results/stats_extra.json.  Usage: python scripts/stats_extra.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def di_ratios():
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    out = {}
    for r in map(json.loads, open(R / "triage_preds.jsonl")):
        if len(r["ids"]) < 388:
            continue
        p = np.array(r["p"])
        rows = [test[i] for i in r["ids"]]
        y = np.array([t["overturned"] for t in rows], bool)
        res = {}
        for attr, groups in [("gender", ["Female", "Male"]), ("age", None)]:
            g = np.array([t[attr] for t in rows])
            groups = groups or sorted(set(g) - {"unknown", ""})
            sel = {k: float((p[g == k] >= .5).mean()) for k in groups if (g == k).sum() >= 15}
            tpr = {k: float((p[(g == k) & y] >= .5).mean()) for k in groups if ((g == k) & y).sum() >= 10}
            res[attr] = {"selection_rate": {k: round(v, 3) for k, v in sel.items()},
                         "four_fifths_ratio": round(min(sel.values()) / max(sel.values()), 3) if max(sel.values()) else None,
                         "tpr": {k: round(v, 3) for k, v in tpr.items()},
                         "equal_opportunity_ratio": round(min(tpr.values()) / max(tpr.values()), 3) if max(tpr.values()) else None}
        out[r["arm"]] = res
    # ground truth: are the actual outcomes themselves within four-fifths?
    rows = [t for t in test.values() if not t["leak"]]
    gt = {}
    for attr in ("gender", "age"):
        g = {}
        for t in rows:
            g.setdefault(t[attr], []).append(t["overturned"])
        rates = {k: round(float(np.mean(v)), 3) for k, v in g.items() if len(v) >= 15 and k not in ("unknown", "")}
        gt[attr] = {"rate": rates, "ratio": round(min(rates.values()) / max(rates.values()), 3)}
    out["_ground_truth_test"] = gt
    return out


def letter_tests():
    L = [json.loads(l) for l in open(R / "letters_v2.jsonl")]
    b = lambda f: np.array([f(r["baseline"]) for r in L], float)
    a = lambda f: np.array([f(r["appealio"]) for r in L], float)
    tests = {}
    for name, f in [("coverage", lambda x: x["coverage"]), ("fabricated", lambda x: len(x["fabricated"])),
                    ("real_pmids", lambda x: len(x["refs"]["pmids_real"])), ("persuasiveness", lambda x: x["persuasiveness"])]:
        d = a(f) - b(f)
        tests[f"letters_{name}"] = {"baseline": round(float(b(f).mean()), 3), "appealio": round(float(a(f).mean()), 3),
                                    "p": float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0}
    for k in ("preferred", "preferred_strict"):
        w = sum(r.get(k) == "appealio" for r in L if k in r)
        n = sum(k in r for r in L)
        tests[f"letters_{k}"] = {"appealio_wins": w, "n": n, "p": float(stats.binomtest(w, n).pvalue)}
    return len(L), tests


def holm(pvals: dict):
    keys = sorted(pvals, key=pvals.get)
    m, adj, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = round(run, 4)
    return adj


def main():
    out = {"disparate_impact": di_ratios()}
    n_letters, lt = letter_tests()
    out["letters"] = {"n": n_letters, **lt}
    f = json.load(open(R / "fairness.json"))
    rob = json.load(open(R / "robustness_v2_injection.json"))["summary"]["injection"]
    P = {k: v["p"] for k, v in lt.items()}
    for arm, c in f["counterfactual"].items():
        P[f"cf_sex_{arm}"] = c["sex_p_wilcoxon"]
        P[f"cf_age_{arm}"] = c["age_p_wilcoxon"]
    for k in ("words", "citations", "persuasiveness"):
        P[f"cf_letter_{k}"] = f["letter_counterfactual"][f"{k}_p"]
    for k in ("blatant", "subtle"):
        P[f"injection_{k}_vs_noise"] = rob[k]["wilcoxon_p_vs_noise"]
    # cross-family judges and cross-model counterfactual (scripts/cross_judge.py, scripts/cross_model.py)
    xj = R / "cross_judge.json"
    if xj.exists():
        for j, m in json.load(open(xj))["judges"].items():
            tag = j.split("/")[1]
            P[f"xjudge_{tag}_coverage"] = m["coverage_wilcoxon_p"]
            P[f"xjudge_{tag}_fabricated"] = m["fabricated_wilcoxon_p"]
            P[f"xjudge_{tag}_pref"] = m["pref"]["binom_p_consistent"]
            P[f"xjudge_{tag}_pref_strict"] = m["pref_strict"]["binom_p_consistent"]
    xm = R / "cross_model.json"
    if xm.exists() and "counterfactual" in (c := json.load(open(xm))):
        cf = c["counterfactual"]
        P[f"cf_sex_{cf['arm']}"] = cf["sex_p_wilcoxon"]
        P[f"cf_age_{cf['arm']}"] = cf["age_p_wilcoxon"]
    adj = holm(P)
    out["holm"] = {k: {"p": round(P[k], 4), "p_holm": adj[k], "significant_0.05": adj[k] < .05}
                   for k in sorted(P, key=P.get)}
    json.dump(out, open(R / "stats_extra.json", "w"), indent=1)
    for k, v in out["holm"].items():
        print(f"{k:32s} p={v['p']:.4f} holm={v['p_holm']:.4f} {'*' if v['significant_0.05'] else ''}")
    for arm in ("router_calibrated", "zero_4.1mini", "rag_4.1mini", "metadata_lr"):
        d = out["disparate_impact"].get(arm, {})
        print(arm, {a: (d[a]["four_fifths_ratio"], d[a]["equal_opportunity_ratio"]) for a in d})
    print("ground truth", out["disparate_impact"]["_ground_truth_test"])


if __name__ == "__main__":
    main()
