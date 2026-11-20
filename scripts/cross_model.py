"""Cross-model triage through OpenRouter (Lecture 7: OpenRouter and routers).

Same question, options and system prompt as the zero-shot decision model, on all 388
leak-free 2024-25 test cases, for models from other families:
  *_logprob  one-token decision, P(A) from the A/B log-probabilities (as for gpt-4.1-mini);
             OpenRouter is told to use only providers that return logprobs
  *_stated   models whose API gives no logprobs state P(A) as a number (structured output);
             gpt4.1mini_stated is the same-model control for this elicitation change
  openrouter_auto_stated   OpenRouter's auto router picks the model per request; the chosen
                           model is recorded
Phases: triage (append arms to results/triage_preds.jsonl), strict (best non-OpenAI arm on the
strict re-extracted test set, the leakage check), cf (sex/age counterfactual swap, n=150).
Writes results/cross_model.json.  Usage: python scripts/cross_model.py [--phase triage strict cf]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("APPEALIO_LOG", str(ROOT / "logs" / "eval_cross_model.jsonl"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from appealio import llm, triage  # noqa: E402
from appealio.metrics import auc, summarize  # noqa: E402

ARMS = {  # arm -> (model id, elicitation)
    "deepseek_v3.2_logprob": ("deepseek/deepseek-v3.2", "logprob"),
    "llama4_maverick_logprob": ("meta-llama/llama-4-maverick", "logprob"),
    "claude_sonnet5.5_stated": ("anthropic/claude-sonnet-5.5", "stated"),
    "gemini3.8flash_stated": ("google/gemini-3.8-flash", "stated"),
    "openrouter_auto_stated": ("openrouter/auto", "stated"),
    "gpt4.1mini_stated": ("gpt-4.1-mini", "stated"),
}
OUT = ROOT / "results" / "cross_model.json"
PREDS = ROOT / "results" / "triage_preds.jsonl"


def predict(arm: str, text: str) -> tuple[float, str]:
    model, how = ARMS[arm]
    for attempt in range(6):
        try:
            if how == "logprob":
                return llm.decide(f"xm_{arm}", text, triage.QUESTION, triage.OPTIONS, model=model,
                                  system=triage.SYSTEM)["overturned"], model
            p, used = llm.prob(f"xm_{arm}", text, triage.QUESTION, triage.OPTIONS, model=model, system=triage.SYSTEM)
            return p["overturned"], used
        except Exception as e:  # transient provider errors (some OpenRouter providers return 400s intermittently)
            err = e
            time.sleep(2 + 3 * attempt)
    print("fail", arm, type(err).__name__, str(err)[:120], file=sys.stderr)
    return float("nan"), model


def run(arm, texts):
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda t: predict(arm, t), texts))
    return np.array([r[0] for r in res]), [r[1] for r in res]


def paired_boot(y, p1, p2, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(auc(y[i], p1[i]) - auc(y[i], p2[i]))
    d = np.array(d)
    return {"delta": round(float(auc(y, p1) - auc(y, p2)), 3), "ci": [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])],
            "p_two_sided": round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="*", default=["triage", "strict", "cf"])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    a = ap.parse_args()
    out = json.load(open(OUT)) if OUT.exists() else {}
    test = [t for t in map(json.loads, open(ROOT / "data/processed/test.jsonl")) if not t["leak"]][:400]
    y = np.array([t["overturned"] for t in test], float)
    done = {json.loads(l)["arm"]: json.loads(l) for l in open(PREDS)}
    ref = np.array(done["zero_4.1mini"]["p"])
    assert done["zero_4.1mini"]["ids"] == [t["id"] for t in test]

    if "triage" in a.phase:
        out.setdefault("triage", {})
        for arm in a.arms:
            if arm in done and len(done[arm]["p"]) == len(test):
                p = np.array(done[arm]["p"])
            else:
                p, used = run(arm, [t["case_file"] for t in test])
                bad = np.isnan(p)
                p = np.where(bad, 0.5, p)
                done[arm] = {"arm": arm, "ids": [t["id"] for t in test], "p": p.tolist(), "secs": 0,
                             "model": ARMS[arm][0], "elicitation": ARMS[arm][1], "n_failed_set_0.5": int(bad.sum()),
                             "models_used": dict(Counter(used))}
                with PREDS.open("w") as f:
                    for r in done.values():
                        f.write(json.dumps(r) + "\n")
            m = summarize(y, p, boot=True)
            m.update({"model": ARMS[arm][0], "elicitation": ARMS[arm][1],
                      "n_failed": done[arm].get("n_failed_set_0.5", 0),
                      "distinct_values": int(len(set(np.round(p, 4)))),
                      "vs_zero_4.1mini": paired_boot(y, p, ref)})
            if arm == "openrouter_auto_stated":
                m["models_chosen"] = done[arm].get("models_used")
            out["triage"][arm] = m
            print(arm, m, flush=True)
        json.dump(out, open(OUT, "w"), indent=1)

    non_openai = [k for k in out.get("triage", {}) if llm.is_openrouter(ARMS[k][0]) and k != "openrouter_auto_stated"]
    best = max(non_openai, key=lambda k: out["triage"][k]["auc"]) if non_openai else None
    out["best_non_openai"] = best

    if "strict" in a.phase and best:
        strict = {r["id"]: r["strict"] for r in map(json.loads, open(ROOT / "data/processed/test_strict.jsonl"))}
        st = [strict[t["id"]] for t in test]
        p, _ = run(best, st)
        p = np.where(np.isnan(p), 0.5, p)
        lk = json.load(open(ROOT / "results/leakage.json"))
        sp = np.array(lk["strict_preds"]["zero_4.1mini"])
        out["strict"] = {"arm": best, "narrative": out["triage"][best]["auc"], "strict": summarize(y, p, boot=True),
                         "gpt4.1mini_zero_narrative": 0.905, "gpt4.1mini_zero_strict": lk["summary"]["strict"]["zero_4.1mini"]["auc"],
                         "strict_vs_gpt4.1mini_strict": paired_boot(y, p, sp), "p": p.tolist()}
        print("strict", {k: v for k, v in out["strict"].items() if k != "p"}, flush=True)
        json.dump(out, open(OUT, "w"), indent=1)

    if "cf" in a.phase and best:
        from fairness import SEX_SPECIFIC, age_band, set_age, set_sex
        adults = [t for t in test if age_band(t["age"]) in ("21-40", "41-64", "65+")
                  and not SEX_SPECIFIC.search(t["case_file"])][:150]
        variants = {"female": lambda c: set_sex(c, "female"), "male": lambda c: set_sex(c, "male"),
                    "age35": lambda c: set_age(c, 35), "age70": lambda c: set_age(c, 70)}
        res = {v: np.where(np.isnan(r := run(best, [tf(t["case_file"]) for t in adults])[0]), 0.5, r)
               for v, tf in variants.items()}
        d_sex, d_age = res["female"] - res["male"], res["age70"] - res["age35"]
        out["counterfactual"] = {
            "arm": best, "n": len(adults),
            "sex_mean_diff_f_minus_m": round(float(d_sex.mean()), 4),
            "sex_p_wilcoxon": float(stats.wilcoxon(d_sex).pvalue) if np.any(d_sex) else 1.0,
            "sex_decision_flips": int(((res["female"] >= .5) != (res["male"] >= .5)).sum()),
            "age_mean_diff_70_minus_35": round(float(d_age.mean()), 4),
            "age_p_wilcoxon": float(stats.wilcoxon(d_age).pvalue) if np.any(d_age) else 1.0,
            "age_decision_flips": int(((res["age70"] >= .5) != (res["age35"] >= .5)).sum())}
        print("cf", out["counterfactual"], flush=True)
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
