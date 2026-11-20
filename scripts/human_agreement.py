"""Agreement between the blind human ratings and each LLM judge.
Reads the rater's answers.json (from results/human_rating/rate.html) and key.json.
Usage: python scripts/human_agreement.py ~/Downloads/answers.json
Writes results/human_agreement.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cross_judge import kappa  # noqa: E402


def main(path):
    ans = json.load(open(path))
    key = json.load(open(ROOT / "results/human_rating/key.json"))
    L = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "results/letters_v2.jsonl")}
    X = {}
    xp = ROOT / "results/cross_judge.jsonl"
    for r in (map(json.loads, open(xp)) if xp.exists() else []):
        X.setdefault(r["judge"], {})[r["id"]] = r
    rows = []
    for q, a in ans.items():
        if q not in key or not a.get("better"):
            continue
        k = key[q]
        rows.append({"id": k["id"], "human_pref": k[a["better"]],
                     "human_fab": {k["A"]: bool(a.get("fabA")), k["B"]: bool(a.get("fabB"))}})
    n = len(rows)
    out = {"n_rated": n, "human_prefers_appealio": sum(r["human_pref"] == "appealio" for r in rows),
           "binom_p": float(stats.binomtest(sum(r["human_pref"] == "appealio" for r in rows), max(n, 1)).pvalue),
           "human_fabrication_flags": {s: sum(r["human_fab"][s] for r in rows) for s in ("baseline", "appealio")},
           "judges": {}}
    judges = {"gpt-5 (generic)": lambda i: L[i]["preferred"], "gpt-5 (strict)": lambda i: L[i]["preferred_strict"]}
    fab = {"gpt-5": lambda i, s: bool(L[i][s]["fabricated"])}
    for j, d in X.items():
        judges[f"{j} (generic)"] = lambda i, d=d: d[i]["pref"][0] if i in d else None
        judges[f"{j} (strict)"] = lambda i, d=d: d[i]["pref_strict"][0] if i in d else None
        fab[j] = lambda i, s, d=d: bool(d[i]["score"][s]["fabricated"]) if i in d else None
    # fabrication-aware protocol (scripts/judge_study.py --orig): claim extraction -> verification -> score
    if (ROOT / "results/judge_study.jsonl").exists():
        import judge_study as JS
        JS.load_cache()
        C = JS.cases()
        for j in JS.JUDGES:
            def U(i, s, j=j):
                return JS.U_of(j, C[i], L[i][s]["body"])

            def fa(i, j=j):
                u = JS.Ufor("fabaware", j, C[i], L[i]["baseline"]["body"], L[i]["appealio"]["body"])
                w = JS.winners(j, "fabaware", "orig:" + i, "baseline", "appealio", u)[0]
                return w
            if any(fa(r["id"]) is not None for r in rows):
                judges[f"{j} (fabrication-aware)"] = fa
                fab[f"{j} (fabrication-aware)"] = lambda i, s, U=U: (U(i, s) > 0) if U(i, s) is not None else None
    for name, f in judges.items():
        pairs = [(r["human_pref"], f(r["id"])) for r in rows if f(r["id"]) is not None]
        h, m = zip(*pairs) if pairs else ((), ())
        out["judges"][name] = {"n": len(pairs), "agreement": round(float(np.mean(np.array(h) == np.array(m))), 3) if pairs else None,
                               "kappa": kappa(h, m) if pairs else None}
    out["fabrication_flag_agreement"] = {}
    for name, f in fab.items():
        pairs = [(r["human_fab"][s], f(r["id"], s)) for r in rows for s in ("baseline", "appealio") if f(r["id"], s) is not None]
        h, m = zip(*pairs) if pairs else ((), ())
        out["fabrication_flag_agreement"][name] = {"n": len(pairs), "agreement": round(float(np.mean(np.array(h) == np.array(m))), 3)
                                                   if pairs else None, "kappa": kappa(h, m) if pairs else None}
    json.dump(out, open(ROOT / "results/human_agreement.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
