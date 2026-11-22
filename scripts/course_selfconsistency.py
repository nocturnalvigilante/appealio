"""Course gap (Lecture 8 follow-up / Lecture 3 sampling): can self-consistency voting fix the claim formalizer's
instability (test-retest pass/fail agreement 0.667 on 60 unchanged letters, results/verify_stability.json)?

$0 version, from cached verifications only. Every verification of an IDENTICAL letter body already on disk is a
draw from that letter's (unknown) pass probability p_i:
  - round 0 of every loop run (results/verify_runs.jsonl, 240 letters),
  - the retest of 60 unchanged letters (results/verify_stability.json),
  - the confirmation pass of every letter the loop verified (results/verify_confirm.json), which re-verifies the
    exact body that passed (round 0 or a repaired round).
A second draw exists only when the first passed (confirmation) -- selection on an *observed* outcome, so the
likelihood stays valid (missing at random). We fit a beta-binomial model p_i ~ Beta(a, b) by maximum likelihood
over all bodies, check it against the observed single-run agreement, then compute what k-vote majority
("verified" = more than half of k independent formalizations pass) does to
  agreement(k) = E[ q_k(p)^2 + (1 - q_k(p))^2 ],  q_k(p) = P(Binomial(k, p) > k/2),
i.e. the chance two independent k-vote verifications of the same letter agree. A bootstrap over bodies gives CIs.
Empirical check on the 19 stability letters with three draws: how often does the majority of 3 equal each single draw.

The paid confirmation is designed, not run (API credit is $0): see `paid_plan` in the output.
Run: .venv/bin/python scripts/course_selfconsistency.py
"""
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "course_selfconsistency.json"


def draws():
    runs = {(json.loads(l)["id"], json.loads(l)["system"]): json.loads(l) for l in open(ROOT / "results/verify_runs.jsonl")}
    st = {(r["id"], r["system"]): r for r in json.load(open(ROOT / "results/verify_stability.json"))["rows"]}
    cf = {(r["id"], r["system"]): r for r in json.load(open(ROOT / "results/verify_confirm.json"))["rows"]}
    bodies = []  # list of (group, [draws])
    for key, r in runs.items():
        rounds = r["rounds"]
        d0 = [rounds[0]["ok"]]
        if key in st:
            d0.append(st[key]["ok_retest"])
        if key in cf and cf[key]["round"] == 0:
            d0.append(cf[key]["confirmed"])
        bodies.append(("original", key, d0))
        for x in rounds[1:]:
            d = [x["ok"]]
            if key in cf and cf[key]["round"] == x["round"]:
                d.append(cf[key]["confirmed"])
            bodies.append(("repaired", key, d))
    return bodies, st


def nll(params, data):
    a, b = np.exp(params)
    ll = 0.0
    for n, s in data:
        ll += np.log(comb(n, s)) + betaln(s + a, n - s + b) - betaln(a, b)
    return -ll


def fit(data):
    r = minimize(nll, x0=[0.0, 0.0], args=(data,), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    return np.exp(r.x)


def qk(p, k):
    return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))


def agreement(a, b, k, grid=4001):
    from scipy.stats import beta
    p = np.linspace(0, 1, grid)[1:-1]
    w = beta.pdf(p, a, b); w /= w.sum()
    q = qk(p, k)
    return float((w * (q ** 2 + (1 - q) ** 2)).sum()), float((w * q).sum())


def main():
    bodies, st = draws()
    rng = np.random.default_rng(0)
    groups = {"all": bodies, "original_letters": [b for b in bodies if b[0] == "original"]}
    out = {"n_bodies": len(bodies), "n_draws": sum(len(b[2]) for b in bodies),
           "draws_per_body": {str(k): sum(len(b[2]) == k for b in bodies) for k in (1, 2, 3)},
           "observed_single_run_agreement_stability60": st and round(np.mean([r["ok_run"] == r["ok_retest"] for r in st.values()]), 4)}
    for g, B in groups.items():
        data = [(len(d), sum(d)) for _, _, d in B]
        a, b = fit(data)
        res = {"beta_a": round(float(a), 4), "beta_b": round(float(b), 4),
               "mean_pass_prob": round(float(a / (a + b)), 4)}
        boots = {k: [] for k in (1, 3, 5, 7)}
        for _ in range(300):
            ix = rng.integers(0, len(data), len(data))
            ab = fit([data[i] for i in ix])
            for k in boots:
                boots[k].append(agreement(*ab, k)[0])
        for k in (1, 3, 5, 7):
            ag, pr = agreement(a, b, k)
            res[f"k={k}"] = {"predicted_agreement": round(ag, 4),
                             "ci95": [round(float(np.percentile(boots[k], q)), 4) for q in (2.5, 97.5)],
                             "pass_rate": round(pr, 4),
                             "formalizer_calls_per_letter": k,
                             "usd_per_letter_formalization": round(k * 0.00503, 4)}
        out[g] = res
    # model check on the stability 60: predicted single-run agreement restricted to those letters
    S = [b for b in bodies if b[0] == "original" and (b[1] in st)]
    a, b = fit([(len(d), sum(d)) for _, _, d in S])
    out["stability60_fit"] = {"beta_a": round(float(a), 4), "beta_b": round(float(b), 4),
                              "predicted_k1_agreement": round(agreement(a, b, 1)[0], 4),
                              "predicted_k3_agreement": round(agreement(a, b, 3)[0], 4),
                              "predicted_k5_agreement": round(agreement(a, b, 5)[0], 4)}
    tri = [d for _, k, d in S if len(d) == 3]
    out["empirical_three_draw_letters"] = {
        "n": len(tri), "all_three_agree": sum(len(set(d)) == 1 for d in tri),
        "majority_pass": sum(sum(d) >= 2 for d in tri),
        "note": "these 19 all passed draw 1 (that is why they were confirmed); a 2-of-3 rule keeps "
                f"{sum(sum(d) >= 2 for d in tri)} of them as verified"}
    out["paid_plan"] = {
        "design": "60 stability letters (20 per system). For each, 6 fresh letter formalizations with gpt-5-mini "
                  "(same LETTER_SYS, effort=low, case facts cached): two independent 3-vote majorities -> measured "
                  "agreement(k=3) vs the 0.667 single-run baseline; also claim-level voting (a claim counts as "
                  "violating only if >= 2 of 3 parses flag it), which needs claim alignment across parses by support "
                  "span. Then rerun the confirmation pass with 2-of-3.",
        "calls": 360, "usd_per_call_measured": 0.00503, "usd_total_estimate": round(360 * 0.00503, 2),
        "also_confirm_loop": "re-verifying all 214 loop-verified letters with 2-of-3 adds 3*214 = 642 calls, about "
                             f"${round(642 * 0.00503, 2)}"}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
