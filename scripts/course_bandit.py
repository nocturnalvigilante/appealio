"""Course gap 5.5 (Lecture 5, RL): a contextual Thompson-sampling bandit that learns WHEN the triage should
escalate from the cheap decision model (gpt-4.1-mini RAG) to the strong one (gpt-4.1 RAG), from logged rewards.

Honest framing: this is off-policy *replay* on logged data, not an online deployment. Both models' predictions
are logged for every case (777 outcome-labelled 2022-23 training cases, results/train_cheap_strong.json, then the
388 2024-25 test cases, results/triage_preds.jsonl), so the reward of the arm the bandit did NOT pick is known and
regret is exact; the bandit itself only ever sees the reward of the arm it chose.

State (context): denial type (MN / EI / UC) x cheap-model confidence bucket (|logit p_cheap| < 3, 3-10, > 10).
Actions: 0 = keep the cheap answer, 1 = escalate (pay for the strong model, use its answer).
Reward: 1 - Brier(p, y) - lambda * (extra $ per case x 1000). lambda = 0 (accuracy only), 0.005 (cost ~ the strong model's accuracy gain) and 0.05
(one extra Brier point is worth $20 per 1,000 cases).
Policies: Thompson sampling with a Gaussian posterior per (context, arm); epsilon-greedy (0.1); context-free
Thompson; fixed arms; the best fixed arm and the best per-context arm in hindsight (oracle). 200 random seeds,
cases streamed in temporal order (train then test).
Run: .venv/bin/python scripts/course_bandit.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "course_bandit.json"


def load():
    train = [t for t in map(json.loads, open(ROOT / "data/processed/train.jsonl")) if not t["leak"]]
    cs = json.load(open(ROOT / "results/train_cheap_strong.json"))
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
    P = {json.loads(l)["arm"]: json.loads(l) for l in open(ROOT / "results/triage_preds.jsonl")}
    ids = P["rag_4.1mini"]["ids"]
    rows = [{"id": t["id"], "year": t["year"], "type": t["type"], "y": float(t["overturned"]), "pc": c, "ps": s}
            for t, c, s in zip(train, cs["cheap"], cs["strong"])]
    rows += [{"id": i, "year": test[i]["year"], "type": test[i]["type"], "y": float(test[i]["overturned"]),
              "pc": c, "ps": s} for i, c, s in zip(ids, P["rag_4.1mini"]["p"], P["rag_4.1"]["p"])]
    rows.sort(key=lambda r: (r["year"], r["id"][-5:]))
    cost = {}
    for l in open(ROOT / "logs/eval_triage.jsonl"):
        r = json.loads(l)
        cost.setdefault(r["step"], []).append(r["usd"])
    return rows, float(np.mean(cost["eval_rag_strong"]))


def context(r):
    p = min(max(r["pc"], 1e-12), 1 - 1e-12)
    m = abs(np.log(p / (1 - p)))
    t = {"Medical Necessity": 0, "Experimental/Investigational": 1}.get(r["type"], 2)
    return t * 3 + (0 if m < 3 else 1 if m < 10 else 2)


def run(R, ctx, policy, rng, n_ctx):
    T = len(R)
    n = np.zeros((n_ctx, 2)); s = np.zeros((n_ctx, 2)); ss = np.zeros((n_ctx, 2))
    got = np.zeros(T); acts = np.zeros(T, int)
    for t in range(T):
        c = ctx[t] if policy != "ts_nocontext" else 0
        if policy in ("ts", "ts_nocontext"):
            mu = np.where(n[c] > 0, s[c] / np.maximum(n[c], 1), 0.5)
            var = np.where(n[c] > 1, (ss[c] / np.maximum(n[c], 1) - mu ** 2), 0.25)
            draw = rng.normal(mu, np.sqrt(np.maximum(var, 1e-3) / (n[c] + 1)))
            a = int(np.argmax(draw))
        elif policy == "egreedy":
            if rng.random() < 0.1 or n[c].min() == 0:
                a = int(rng.integers(2)) if n[c].min() > 0 else int(np.argmin(n[c]))
            else:
                a = int(np.argmax(s[c] / n[c]))
        r = R[t, a]
        n[c, a] += 1; s[c, a] += r; ss[c, a] += r * r
        got[t] = r; acts[t] = a
    return got, acts


def main():
    rows, cs = load()
    y = np.array([r["y"] for r in rows]); pc = np.array([r["pc"] for r in rows]); ps = np.array([r["ps"] for r in rows])
    ctx = np.array([context(r) for r in rows]); n_ctx = 9
    split = np.array([r["year"] >= 2024 for r in rows])
    out = {"n_rounds": len(rows), "n_train_rounds": int((~split).sum()), "n_test_rounds": int(split.sum()),
           "strong_model_usd_per_case": round(cs, 6), "seeds": 200, "settings": {}}
    for lam in [0.0, 0.005, 0.05]:
        R = np.stack([1 - (pc - y) ** 2, 1 - (ps - y) ** 2 - lam * cs * 1000], 1)
        fixed = R.mean(0)
        best_fixed = int(np.argmax(fixed))
        # per-context oracle in hindsight
        orc = np.zeros(len(rows))
        orc_arm = {}
        for c in range(n_ctx):
            m = ctx == c
            if m.any():
                a = int(np.argmax(R[m].mean(0))); orc_arm[c] = a; orc[m] = R[m, a]
        res = {"fixed_cheap_mean_reward": round(float(fixed[0]), 4), "fixed_strong_mean_reward": round(float(fixed[1]), 4),
               "best_fixed_arm": ["cheap", "escalate"][best_fixed],
               "contextual_oracle_mean_reward": round(float(orc.mean()), 4),
               "oracle_escalates_in_contexts": [c for c, a in orc_arm.items() if a == 1],
               "oracle_escalation_rate": round(float(np.mean([orc_arm[c] for c in ctx])), 4)}
        for pol in ["ts", "ts_nocontext", "egreedy"]:
            G, A = [], []
            for seed in range(200):
                g, a = run(R, ctx, pol, np.random.default_rng(seed), n_ctx)
                G.append(g); A.append(a)
            G, A = np.array(G), np.array(A)
            reg_fixed = (R[:, best_fixed][None] - G).cumsum(1)
            reg_orc = (orc[None] - G).cumsum(1)
            # test-period behaviour (2024-25): what the learned policy does on new data
            pt = np.where(A[:, split] == 1, ps[split][None], pc[split][None])
            from sklearn.metrics import roc_auc_score
            auc = [roc_auc_score(y[split], p) for p in pt[:20]]
            res[pol] = {"mean_reward": round(float(G.mean()), 4),
                        "regret_vs_best_fixed_final": round(float(reg_fixed[:, -1].mean()), 2),
                        "regret_vs_best_fixed_ci90": [round(float(np.percentile(reg_fixed[:, -1], q)), 2) for q in (5, 95)],
                        "regret_vs_contextual_oracle_final": round(float(reg_orc[:, -1].mean()), 2),
                        "regret_vs_oracle_at": {str(t): round(float(reg_orc[:, t - 1].mean()), 2)
                                                for t in [100, 250, 500, 777, 1000, len(rows)]},
                        "escalation_rate_all": round(float(A.mean()), 4),
                        "escalation_rate_test_period": round(float(A[:, split].mean()), 4),
                        "test_period_mean_reward": round(float(G[:, split].mean()), 4),
                        "test_period_auc_first20seeds": round(float(np.mean(auc)), 4),
                        "test_period_extra_usd_per_1k": round(float(A[:, split].mean() * cs * 1000), 3)}
        res["test_period_fixed_cheap_reward"] = round(float(R[split, 0].mean()), 4)
        res["test_period_fixed_strong_reward"] = round(float(R[split, 1].mean()), 4)
        res["test_period_auc_cheap"] = round(float(__import__("sklearn.metrics").metrics.roc_auc_score(y[split], pc[split])), 4)
        res["test_period_auc_strong"] = round(float(__import__("sklearn.metrics").metrics.roc_auc_score(y[split], ps[split])), 4)
        out["settings"][f"lambda={lam}"] = res
    ctx_counts = {int(c): int((ctx == c).sum()) for c in range(n_ctx)}
    out["context_counts"] = ctx_counts
    out["context_key"] = "id = 3*type + bucket; type 0 MN, 1 EI, 2 UC; bucket 0 |logit|<3, 1 3-10, 2 >10"
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
