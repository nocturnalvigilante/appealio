"""Course gap 3.11 (Lecture 3, AlphaCode "sample many, filter by evaluation"; Lecture 5 "checking is easier than
creating"): best-of-N with a local drafter and the deterministic half of the Lecture 8 spec as the verifier.

Drafter: Qwen2.5-0.5B-Instruct-4bit (MLX, local, $0), temperature 0.8 / top-p 0.95, 8 samples per case.
Task: the "clinical facts" paragraph of an appeal letter, for the first 40 IMR-Appeal test cases
(data/benchmark/imr_appeal.jsonl).
Verifier = reward (deterministic checks reused from appealio/verify.py, no LLM):
  E1b  every number in the paragraph is a number in the case file          (verify.numbers)
  E1c  no intensity qualifier absent from the case file (severe, failed...) (verify.qualifier_violations)
  E2   no PMID / IMR identifier at all (the paragraph must not cite)
  E3   names the requested service (>= half of its salient words)          (verify.salient / requested_from_case)
  E5   no PHI pattern                                                      (verify.check_phi)
  reward = -(number of violations); "passes" = 0 violations.
Held-out quality (never used for selection, to catch Goodhart):
  novel-word rate   share of the paragraph's salient words that never occur in the case file (invented content)
  fact coverage     share of the case file's salient words the paragraph mentions
  words
Best-of-N for N in {1, 2, 4, 8} is computed exactly as the expectation over all size-N subsets of the 8 samples
(ties broken uniformly at random), with a per-case bootstrap CI for N=8 vs N=1.

Generate (MLX venv, low priority): nice -n 19 .venv-mlx/bin/python scripts/course_best_of_n.py gen
Analyse (main venv):               .venv/bin/python scripts/course_best_of_n.py analyse
"""
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "course_best_of_n_samples.jsonl"
OUT = ROOT / "results" / "course_best_of_n.json"
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
N_CASES, N_SAMPLES = 40, 8
SYS = ("You write the 'Clinical facts' paragraph of a physician's appeal letter to California's Independent "
       "Medical Review. Use ONLY facts stated in the case file. Do not invent numbers, dates, test results, "
       "treatments, severity words, names, or citations.")


def cases():
    rows = [json.loads(l) for l in open(ROOT / "data/benchmark/imr_appeal.jsonl")]
    return [r for r in rows if r["split"] == "test"][:N_CASES]


def gen():
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    mx.random.seed(0)
    model, tok = load(MODEL)
    done = set()
    if RAW.exists():
        done = {json.loads(l)["id"] for l in open(RAW)}
    sampler = make_sampler(temp=0.8, top_p=0.95)
    with open(RAW, "a") as f:
        for c in cases():
            if c["id"] in done:
                continue
            msgs = [{"role": "system", "content": SYS},
                    {"role": "user", "content": f"CASE FILE:\n{c['case_file']}\n\nWrite one paragraph (80-150 words) "
                                                f"presenting this patient's clinical facts and why the requested "
                                                f"service is needed."}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
            res = batch_generate(model, tok, [ids] * N_SAMPLES, max_tokens=230, sampler=sampler)
            f.write(json.dumps({"id": c["id"], "samples": list(res.texts)}) + "\n")
            f.flush()
            print(c["id"], flush=True)


def checks(text, case):
    sys.path.insert(0, str(ROOT))
    from appealio import verify as V
    cf = case["case_file"]
    v = []
    v += [f"E1b number {x:g}" for x in sorted(V.numbers(text) - V.numbers(cf))]
    v += [f"E1c qualifier {q}" for q in V.qualifier_violations(text, cf)]
    v += [f"E2 citation {x}" for x in V.PMID_RX.findall(text) + V.IMR_RX.findall(text)]
    want = list(dict.fromkeys(V.salient(V.requested_from_case(cf))))
    if want and sum(w in text.lower() for w in want) < len(want) / 2:
        v.append("E3 requested service not named")
    v += ["E5 " + x["msg"][:40] for x in V.check_phi(text)]
    sal_t = V.salient(text)
    cfl = cf.lower()
    novel = sum(w not in cfl for w in sal_t) / max(1, len(sal_t))
    cset = set(V.salient(cf))
    cov = len(cset & set(sal_t)) / max(1, len(cset))
    return {"viol": v, "reward": -len(v), "novel": novel, "coverage": cov, "words": len(text.split())}


def analyse():
    import numpy as np
    C = {c["id"]: c for c in cases()}
    S = [json.loads(l) for l in open(RAW)]
    per = []
    for s in S:
        per.append([checks(t, C[s["id"]]) for t in s["samples"]])

    def best_of(scored, N):
        """expected metrics of the reward-argmax over all size-N subsets (uniform tie-break)"""
        acc = {"pass": 0.0, "reward": 0.0, "novel": 0.0, "coverage": 0.0, "words": 0.0}
        subs = list(itertools.combinations(range(len(scored)), N))
        for sub in subs:
            top = max(scored[i]["reward"] for i in sub)
            win = [i for i in sub if scored[i]["reward"] == top]
            for i in win:
                w = 1 / len(win) / len(subs)
                acc["pass"] += w * (scored[i]["reward"] == 0)
                for k in ("reward", "novel", "coverage", "words"):
                    acc[k] += w * scored[i][k]
        return acc
    out = {"n_cases": len(S), "samples_per_case": N_SAMPLES, "model": MODEL, "results": {}}
    tab = {}
    for N in (1, 2, 4, 8):
        rows = [best_of(p, N) for p in per]
        tab[N] = rows
        out["results"][f"N={N}"] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    rng = np.random.default_rng(0)
    for k in ("pass", "reward", "novel", "coverage", "words"):
        d = np.array([b[k] - a[k] for a, b in zip(tab[1], tab[8])])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        out["results"][f"diff_N8_minus_N1_{k}"] = {"mean": round(float(d.mean()), 4),
                                                    "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]}
    from collections import Counter
    out["violation_types_all_samples"] = dict(Counter(v.split()[0] for p in per for x in p for v in x["viol"]))
    out["cases_with_at_least_one_passing_sample"] = sum(any(x["reward"] == 0 for x in p) for p in per)
    # does the verifier reward track the held-out fabrication proxy within a case? (Spearman, pooled within case)
    from scipy.stats import spearmanr
    rs = [spearmanr([x["reward"] for x in p], [x["novel"] for x in p])[0] for p in per
          if len({x["reward"] for x in p}) > 1]
    out["within_case_spearman_reward_vs_novel"] = round(float(np.nanmean(rs)), 4)
    ex = next((i for i, p in enumerate(per) if min(x["reward"] for x in p) < 0 and max(x["reward"] for x in p) == 0), 0)
    out["example"] = {"id": S[ex]["id"],
                      "rejected": {"text": S[ex]["samples"][min(range(8), key=lambda i: per[ex][i]["reward"])][:700],
                                   "violations": min(per[ex], key=lambda x: x["reward"])["viol"]},
                      "selected": S[ex]["samples"][max(range(8), key=lambda i: per[ex][i]["reward"])][:700]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"gen": gen, "analyse": analyse}[sys.argv[1]]()
