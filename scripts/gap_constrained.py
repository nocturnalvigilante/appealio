"""Gap 6 (Lecture 8): constrained decoding by logit masking on the triage decision model.

Problem (REPORT §5): the decision model reads the top-20 log-probs of the option letters. When the
losing letter is outside the top 20 it gets log-prob -1e9, the probability saturates to 0 or 1, and
ties among saturated cases hurt ranking (AUC) and calibration (ECE).
Fix: logit_bias +100 on the "A" and "B" tokens (llm.decide(constrain=True)). Both letters then sit at
the top of the distribution, so both are always returned, and their ratio (the information) is kept.

Compares, on the same 388 leak-free 2024-25 test cases and the same retrieved cases (RAG prompt of
the deployed router's cheap path):
  current      cached arm "router" (= rag_4.1mini path, unconstrained) from results/triage_preds.jsonl
  constrained  new calls with logit_bias
Metrics: AUC (bootstrap CI), ECE, log-loss, saturation share; plus paired bootstrap of the AUC difference
and 5-fold cross-fitted Platt ECE (calibration fitted within the test set, the same for both arms).
Cost: ~388 gpt-4.1-mini calls (~$0.16). Writes results/gap_constrained.json.

RESULT (failed attempt, kept as evidence): the floored share did not fall (15.2% -> 15.7%). The probe
below shows why: OpenAI applies logit_bias to sampling (banning "A" makes the model emit "B") but reports
top_logprobs from the UNBIASED distribution ("A" still at log-prob 0.0). Logit masking therefore
constrains what the model outputs, but cannot reveal the masked-out option's probability through this
API; the existing bound_missing fallback, or a local model where we read the full logits (gap 7/8 MLX
code renormalises over {A, B}), is the way to get a finite margin.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_gaps.jsonl"))
sys.path.insert(0, str(ROOT))
from appealio import llm, memory, triage  # noqa: E402
from appealio.metrics import auc, ece, summarize  # noqa: E402

CACHE = ROOT / "results" / "gap_constrained_preds.json"


def test_hits():
    """Leak-free test cases with the same retrieval as scripts/evaluate.py (cached query embeddings)."""
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]]
    E = np.load(ROOT / "data/graphrag/test_emb.npy")
    ids = json.load(open(ROOT / "data/graphrag/test_emb_ids.json"))
    assert ids == [t["id"] for t in test]
    return test, E, [memory.search("", 8, qvec=q) for q in E]


def cv_platt_ece(y, p, k=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12)))[:, None]
    idx = np.random.default_rng(seed).permutation(len(y))
    out = np.zeros(len(y))
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        out[te] = LogisticRegression(C=100).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    return round(ece(y, out), 3)


def probe():
    """Does logit_bias change the reported logprobs, or only the sampled token?"""
    state = "Requested: Dupixent for atopic dermatitis\nPatient: Atopic dermatitis. Failed topical steroids.\nDenial reason: Medical Necessity."
    res = {}
    for name, lb in [("ban_A", {"32": -100}), ("boost_A_and_B", {"32": 100, "33": 100})]:
        import time
        t0 = time.time()
        r = llm.client().chat.completions.create(
            model=llm.DECISION_MODEL, max_tokens=1, logprobs=True, top_logprobs=5, temperature=0, logit_bias=lb,
            messages=llm.decision_messages(state, triage.QUESTION, triage.OPTIONS, triage.SYSTEM))
        llm.log("gap_constrained", llm.DECISION_MODEL, r.usage.prompt_tokens, r.usage.completion_tokens, t0)
        c = r.choices[0]
        res[name] = {"emitted": c.message.content,
                     "top_logprobs": [[t.token, round(t.logprob, 3)] for t in c.logprobs.content[0].top_logprobs]}
    return res


def main():
    test, _, hits = test_hits()
    y = np.array([t["overturned"] for t in test], float)
    if CACHE.exists():
        pc = json.load(open(CACHE))["p"]
    else:
        def one(i):
            state = f"{test[i]['case_file']}\n\nSIMILAR PAST DECISIONS (for reference):\n{triage.similar_block(hits[i])}"
            return llm.decide("gap_constrained", state, triage.QUESTION, triage.OPTIONS,
                              system=triage.SYSTEM, constrain=True)["overturned"]
        with ThreadPoolExecutor(8) as ex:
            pc = list(ex.map(one, range(len(test))))
        json.dump({"ids": [t["id"] for t in test], "p": pc}, open(CACHE, "w"))
    pc = np.array(pc)
    cached = {r["arm"]: r for r in map(json.loads, open(ROOT / "results/triage_preds.jsonl"))}
    out = {"n": len(y), "arms": {}}
    arms = {"current_router": np.array(cached["router"]["p"]), "current_rag_4.1mini": np.array(cached["rag_4.1mini"]["p"]),
            "constrained_logit_bias": pc}
    for name, p in arms.items():
        assert len(p) == len(y)
        m = summarize(y, p, boot=True)
        m["floored_share_p_exactly_0_or_1"] = round(float(((p == 0) | (p == 1)).mean()), 3)
        m["extreme_share_p_lt_1e-6_or_gt_1-1e-6"] = round(float(((p < 1e-6) | (p > 1 - 1e-6)).mean()), 3)
        m["distinct_values"] = int(len(np.unique(np.round(p, 9))))
        m["ece_cv_platt"] = cv_platt_ece(y, p)
        out["arms"][name] = m
        print(name, m)
    rng = np.random.default_rng(0)
    base = arms["current_router"]
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        d.append(auc(y[i], pc[i]) - auc(y[i], base[i]))
    out["auc_diff_constrained_minus_router"] = {"mean": round(float(np.mean(d)), 4),
                                                "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]}
    out["spearman_with_router"] = round(float(__import__("scipy.stats").stats.spearmanr(pc, base)[0]), 3)
    out["probe_logprobs_are_pre_bias"] = probe()
    lf = Path(os.environ["APPEALIO_LOG"])
    out["usd"] = round(sum(json.loads(l)["usd"] for l in lf.open() if json.loads(l)["step"] == "gap_constrained"), 4) if lf.exists() else None
    json.dump(out, open(ROOT / "results/gap_constrained.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
