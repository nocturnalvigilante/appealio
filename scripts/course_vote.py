"""Paid confirmation of self-consistency voting for the claim formalizer (gaps_summary C5).

The $0 model (scripts/course_selfconsistency.py) predicted that a 2-of-3 vote raises the verifier's test-retest
agreement from about 0.68 to 0.75. This measures it. For each of the 60 letters in the earlier stability retest
(results/verify_stability.json), the unchanged round-0 body is verified 6 more times with the same verifier
(appealio.verify.verify, cached case facts from results/verify_cases.jsonl). Draws 1-3 and 4-6 form two
independent 3-vote majorities.
  single-run agreement  = mean over the 3 disjoint pairs (1,4), (2,5), (3,6) of [draw_a == draw_b]
  2-of-3 agreement      = [majority(1-3) == majority(4-6)]
A case bootstrap gives CIs and a paired difference. 360 calls, about $1.81 (measured $0.00503 per call).
Draws are appended to results/course_vote_draws.jsonl as they finish, so a re-run never pays twice.

Run: python scripts/course_vote.py [--k 6] [--n 60]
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
os.environ["APPEALIO_LOG"] = str(ROOT / "logs" / "course_vote.jsonl")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from appealio import verify as V  # noqa: E402
import benchmark_eval as BE  # noqa: E402

RES = ROOT / "results"
DRAWS = RES / "course_vote_draws.jsonl"
OUT = RES / "course_vote.json"
_lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    st = json.load(open(RES / "verify_stability.json"))["rows"][:a.n]
    runs = {(json.loads(l)["id"], json.loads(l)["system"]): json.loads(l) for l in open(RES / "verify_runs.jsonl")}
    facts = {json.loads(l)["id"]: V.CaseFacts.model_validate(json.loads(l)["facts"])
             for l in open(RES / "verify_cases.jsonl")}
    cmap = {c["id"]: c for c in BE.bench("all", None)[0]}
    have = {}
    if DRAWS.exists():
        for l in DRAWS.open():
            r = json.loads(l)
            have.setdefault((r["id"], r["system"]), {})[r["draw"]] = r["ok"]

    jobs = [((r["id"], r["system"]), d) for r in st for d in range(a.k)
            if d not in have.get((r["id"], r["system"]), {})]
    print(f"{len(jobs)} verifications to run", flush=True)

    def one(job):
        (i, s), d = job
        try:
            res = V.verify(cmap[i], facts[i], runs[(i, s)]["rounds"][0]["body"])
            rec = {"id": i, "system": s, "draw": d, "ok": bool(res["ok"]),
                   "rules": sorted({v["rule"] for v in res["violations"]})}
            with _lock, DRAWS.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            have.setdefault((i, s), {})[d] = rec["ok"]
        except Exception as e:
            print("fail", i, s, d, type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))

    rows = []
    for r in st:
        d = have.get((r["id"], r["system"]), {})
        if all(k in d for k in range(6)):
            x = [d[k] for k in range(6)]
            single = np.mean([x[0] == x[3], x[1] == x[4], x[2] == x[5]])
            maj = (sum(x[:3]) >= 2) == (sum(x[3:]) >= 2)
            rows.append({"id": r["id"], "system": r["system"], "draws": x, "single_agree": float(single),
                         "vote3_agree": bool(maj), "pass_rate": float(np.mean(x))})
    n = len(rows)
    s1 = np.array([r["single_agree"] for r in rows])
    s3 = np.array([r["vote3_agree"] for r in rows], dtype=float)
    rng = np.random.default_rng(0)
    B = [rng.integers(0, n, n) for _ in range(10000)] if n else []

    def ci(v):
        return [round(float(np.percentile([v[b].mean() for b in B], q)), 4) for q in (2.5, 97.5)] if n else None

    out = {"n_letters": n, "draws_per_letter": 6,
           "single_run_agreement": {"mean": round(float(s1.mean()), 4) if n else None, "ci95": ci(s1)},
           "vote_2of3_agreement": {"mean": round(float(s3.mean()), 4) if n else None, "ci95": ci(s3)},
           "difference_vote_minus_single": {"mean": round(float((s3 - s1).mean()), 4) if n else None,
                                            "ci95": ci(s3 - s1)},
           "pass_rate_all_draws": round(float(np.mean([r["pass_rate"] for r in rows])), 4) if n else None,
           "letters_with_mixed_draws": sum(0 < r["pass_rate"] < 1 for r in rows),
           "predicted_by_zero_cost_model": {"k=1": 0.68, "k=3": 0.75},
           "rows": rows}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
