"""Corrected inference for the coverage-audit noise floor (supersedes the "noise floor" verdicts of
scripts/coverage_audit_study.py analyze; no API calls, reads existing scores only).

Why a redo. The original rule called a gap "real" only if it (a) exceeded the judge-only minimum detectable
difference (MDD, a power quantity) and (b) its interval excluded 0 under a simulation that resampled cases AND
re-flipped every reason verdict. Both steps are wrong for inference:
  * MDD is a design/power statement, not a significance threshold.
  * Every original per-case score was already produced by one noisy judge call, so a case bootstrap of paired
    differences already contains judge noise once. Re-flipping on top adds it a second time and biases toward
    "not robust".

Model. y[s,i,r] = mu_s + u_i + v_{s,i} + rho_{s,route(r)} + e[s,i,r],  e ~ judge noise (sd sigma_j).
Inference on a gap mu_a - mu_b uses per-case replicate-averaged scores ybar[s,i] (1 score for 80 cases, 3 for the
40 re-scored cases), paired differences d_i = ybar[a,i] - ybar[b,i], and a case-level bootstrap (resample cases;
judge noise enters once, through ybar). This is the standard top-level-only hierarchical bootstrap; a two-stage
bootstrap (cases, then replicates within case) is reported as a conservative sensitivity check. p-values: exact
-style sign-flip permutation test on d_i (20,000 draws). Multiplicity: Holm over the 4 pre-registered gaps.
Variance components (method of moments) show what share of var(d_i) is judge noise.

Sensitivities: S1 original single scores only (n=120); S2 OpenRouter replicates only (n=40, route-consistent);
S3 route-adjusted (per-system route shift estimated on the 40 cases, added to the 80 single-scored cases).

Outputs results/coverage_audit_stats2.json.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SEED = 57200
B = 20000
GAPS = [("baseline", "v2"), ("baseline", "rv"), ("baseline", "g8c"), ("rv-noF", "rv")]  # pre-registered family
EXTRA = [("baseline", "rag"), ("baseline", "g3"), ("v2", "g8c"), ("rv", "v2"), ("rv", "g8c")]  # secondary, orig only
SYS_REP = ["baseline", "v2", "g8c", "rv"]


def load():
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in (ROOT / "data/benchmark/imr_appeal_reference.jsonl").open()}
    test = sorted(i for i, s in split.items() if s == "test")
    S = {}
    for l in (RES / "benchmark_scores.jsonl").open():  # last record wins, as in coverage_audit_study.load()
        r = json.loads(l)
        if split.get(r["id"]) == "test" and r.get("judge") == "gpt-5-mini":
            S[(r["system"], r["id"])] = r["coverage"]
    R = {}
    for l in (RES / "coverage_audit_retest.jsonl").open():
        r = json.loads(l)
        i, s, kind, rep = r["key"]
        if kind == "cov":
            R[(s, i, rep)] = r["coverage"]
    q1 = json.load(open(RES / "coverage_audit_sample.json"))["q1_cases"]
    return test, S, R, q1


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    out = np.empty(m)
    run = 0.0
    for k, j in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[j]))
        out[j] = run
    return out


def signflip_p(d, rng):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    sg = rng.choice([-1.0, 1.0], size=(B, len(d)))
    return float((np.sum(np.abs((sg * d).mean(1)) >= obs - 1e-12) + 1) / (B + 1))


def case_boot(d, rng):
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)], m


def main():
    test, S, R, q1 = load()
    rng = np.random.default_rng(SEED)
    q1s = set(q1)
    reps = {}  # (s, i) -> list of scores (orig first)
    for s in {x for g in GAPS + EXTRA for x in g}:
        for i in test:
            v = [S[(s, i)]]
            if s in SYS_REP and i in q1s:
                v += [R[(s, i, 1)], R[(s, i, 2)]]
            reps[(s, i)] = v
    ybar = {k: float(np.mean(v)) for k, v in reps.items()}

    # ---- variance components (40 re-scored cases x 4 systems)
    within = [np.var(reps[(s, i)], ddof=1) for s in SYS_REP for i in q1]
    within_rr = [np.var(reps[(s, i)][1:], ddof=1) for s in SYS_REP for i in q1]  # same route only
    sj2, sj2_rr = float(np.mean(within)), float(np.mean(within_rr))
    route = {}
    for s in SYS_REP:
        dd = np.array([np.mean(reps[(s, i)][1:]) - reps[(s, i)][0] for i in q1])
        ci, _ = case_boot(dd, rng)
        route[s] = {"rep_mean_minus_orig": round(float(dd.mean()), 4), "ci95": ci, "p_signflip": round(signflip_p(dd, rng), 4)}
    dd = np.array([(np.mean(reps[("v2", i)][1:]) - reps[("v2", i)][0]) - (np.mean(reps[("baseline", i)][1:]) - reps[("baseline", i)][0]) for i in q1])
    route_dd = {"v2_shift_minus_baseline_shift": round(float(dd.mean()), 4), "ci95": case_boot(dd, rng)[0],
                "p_signflip": round(signflip_p(dd, rng), 4)}
    dd = np.array([(np.mean(reps[("rv", i)][1:]) - reps[("rv", i)][0]) - (np.mean(reps[("baseline", i)][1:]) - reps[("baseline", i)][0]) for i in q1])
    route_dd_rv = {"rv_shift_minus_baseline_shift": round(float(dd.mean()), 4), "ci95": case_boot(dd, rng)[0],
                   "p_signflip": round(signflip_p(dd, rng), 4)}

    def gap_block(a, b, ids, val, two_stage=False):
        d = np.array([val(a, i) - val(b, i) for i in ids])
        ci, _ = case_boot(d, rng)
        out = {"n": len(ids), "gap": round(float(d.mean()), 4), "ci95": ci, "p_signflip": signflip_p(d, rng),
               "sd_d": round(float(d.std(ddof=1)), 4)}
        if two_stage:
            ms = np.empty(B)
            arrs_a = [np.array(reps[(a, i)]) for i in ids]
            arrs_b = [np.array(reps[(b, i)]) for i in ids]
            n = len(ids)
            for k in range(B):
                idx = rng.integers(0, n, n)
                tot = 0.0
                for j in idx:
                    xa, xb = arrs_a[j], arrs_b[j]
                    tot += xa[rng.integers(0, len(xa), len(xa))].mean() - xb[rng.integers(0, len(xb), len(xb))].mean()
                ms[k] = tot / n
            out["ci95_two_stage"] = [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
        # judge share of var(d): judge variance of each ybar is sj2 / n_reps per system
        jv = np.mean([sj2 / len(reps[(a, i)]) + sj2 / len(reps[(b, i)]) for i in ids])
        out["judge_share_var_d"] = round(float(jv / d.var(ddof=1)), 3)
        return out

    primary = {f"{a} - {b}": gap_block(a, b, test, lambda s, i: ybar[(s, i)], two_stage=True) for a, b in GAPS}
    s1 = {f"{a} - {b}": gap_block(a, b, test, lambda s, i: S[(s, i)]) for a, b in GAPS + EXTRA}
    s2 = {f"{a} - {b}": gap_block(a, b, q1, lambda s, i: float(np.mean(reps[(s, i)][1:]))) for a, b in GAPS if "rv-noF" not in (a, b)}
    shift = {s: route[s]["rep_mean_minus_orig"] for s in SYS_REP}
    shift["rv-noF"] = shift["rv"]  # not re-scored; assume rv's shift (conservative for the rv-noF - rv gap: cancels)

    def adj(s, i):
        return float(np.mean(reps[(s, i)][1:])) if (s in SYS_REP and i in q1s) else S[(s, i)] + shift.get(s, 0.0)
    s3 = {f"{a} - {b}": gap_block(a, b, test, adj) for a, b in GAPS}

    for blk in (primary, s1, s2, s3):
        keys = [k for k in blk if tuple(k.split(" - ")) in GAPS]
        ph = holm(np.array([blk[k]["p_signflip"] for k in keys]))
        for k, p in zip(keys, ph):
            blk[k]["p_holm4"] = round(float(p), 4)
        for k in blk:
            blk[k]["p_signflip"] = round(blk[k]["p_signflip"], 4)
            blk[k]["significant_holm"] = bool(blk[k].get("p_holm4", 1) < 0.05)
    # secondary family in S1: Holm over all 9
    ks = list(s1)
    for k, p in zip(ks, holm(np.array([s1[k]["p_signflip"] for k in ks]))):
        s1[k]["p_holm9"] = round(float(p), 4)

    sj = float(np.sqrt(sj2))
    mdd = {"note": "power/design statement only, NOT a significance threshold",
           "judge_only_sd_of_diff_single_score_n120": round(float(np.sqrt(2 * sj2 / 120)), 4),
           "judge_only_mdd80_single_score_n120": round(float(2.80 * np.sqrt(2 * sj2 / 120)), 4),
           "total_mdd80_primary": {k: round(2.80 * v["sd_d"] / np.sqrt(v["n"]), 4) for k, v in primary.items()}}
    out = {
        "supersedes": "results/coverage_audit_retest.json gaps_n120 verdicts (MDD-as-threshold + double-counted judge noise)",
        "design": {"cases": 120, "rescored_cases": 40, "replicates_on_rescored": "orig + rep1 + rep2 (orig: mostly OpenAI API; reps: OpenRouter)",
                   "primary": "case bootstrap of paired replicate-averaged differences; sign-flip permutation p; Holm over 4 pre-registered gaps",
                   "B": B, "seed": SEED},
        "variance_components": {"sigma_j_within_case_all3": round(sj, 4), "sigma_j_within_case_rep1_rep2": round(float(np.sqrt(sj2_rr)), 4)},
        "route_shift_rep_minus_orig": route, "route_by_system_interaction_v2": route_dd, "route_by_system_interaction_rv": route_dd_rv,
        "primary": primary, "S1_orig_only": s1, "S2_openrouter_reps_only_n40": s2, "S3_route_adjusted": s3, "mdd": mdd,
    }
    json.dump(out, open(RES / "coverage_audit_stats2.json", "w"), indent=1)
    for name, blk in (("primary", primary), ("S1", s1), ("S2", s2), ("S3", s3)):
        print("==", name)
        for k, v in blk.items():
            print(f"  {k:18s} gap {v['gap']:+.4f} CI {v['ci95']} p {v['p_signflip']} holm4 {v.get('p_holm4')} "
                  f"holm9 {v.get('p_holm9', '')} 2stage {v.get('ci95_two_stage', '')} jshare {v['judge_share_var_d']}")
    print("route", json.dumps(route), route_dd, route_dd_rv)
    print("sigma_j", sj, np.sqrt(sj2_rr), mdd)


if __name__ == "__main__":
    main()
