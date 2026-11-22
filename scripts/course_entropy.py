"""Course gap 2.7 (Lecture 2, entropy): token-level predictive entropy of the local LoRA triage model as an
uncertainty signal. Does entropy predict the model's errors, and does it beat the (calibrated) probability?

Model: Qwen2.5-0.5B-Instruct-4bit + the LoRA adapter in data/ft_local/adapters (scripts/finetune_local.py).
For every case we take the next-token distribution at the answer position and record
  H_full   = entropy (bits) of the full-vocabulary next-token distribution
  H_ab     = binary entropy (bits) of P(A) renormalised over {A, B}
  mass_ab  = P(A) + P(B) (how much probability the model puts on a valid answer at all)
Calibration: Platt scaling on the 77 validation cases (2022-23, data/ft_local/valid.jsonl, outcome = last
assistant turn), applied to the 388 2025 test cases. Error = calibrated prediction at 0.5 disagrees with outcome.
Then AUROC(signal -> error) for H_full, H_ab, 1 - mass_ab and the calibrated confidence max(p, 1 - p).

Run (low priority, MLX venv):  taskpolicy -b nice -n 19 .venv-mlx/bin/python scripts/course_entropy.py score
Analyse (main venv):            .venv/bin/python scripts/course_entropy.py analyse
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "ft_local"
OUT_RAW = ROOT / "results" / "course_entropy_raw.jsonl"
OUT = ROOT / "results" / "course_entropy.json"
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def score():
    import mlx.core as mx
    from mlx_lm import load
    model, tok = load(MODEL, adapter_path=str(D / "adapters"))
    a, b = tok.encode("A")[-1], tok.encode("B")[-1]
    rows = []
    for l in open(D / "valid.jsonl"):
        m = json.loads(l)["messages"]
        rows.append({"split": "valid", "id": None, "messages": m[:-1], "y": m[-1]["content"].strip().startswith("A")})
    test_y = {json.loads(l)["id"]: json.loads(l)["overturned"] for l in open(ROOT / "data/processed/test.jsonl")}
    for l in open(D / "test_msgs.jsonl"):
        r = json.loads(l)
        rows.append({"split": "test", "id": r["id"], "messages": r["messages"], "y": bool(test_y[r["id"]])})
    done = set()
    if OUT_RAW.exists():
        done = {(json.loads(l)["split"], json.loads(l)["i"]) for l in open(OUT_RAW)}
    with open(OUT_RAW, "a") as f:
        for i, r in enumerate(rows):
            if (r["split"], i) in done:
                continue
            ids = tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True))
            logits = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
            lp = logits - mx.logsumexp(logits)
            p = mx.exp(lp)
            h = float(-(p * lp).sum().item()) / math.log(2)
            pa, pb = float(p[a].item()), float(p[b].item())
            f.write(json.dumps({"split": r["split"], "i": i, "id": r["id"], "y": r["y"], "H_full": h,
                                "pA": pa, "pB": pb}) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, len(rows), flush=True)


def auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, s)), 4)


def boot_ci(s, y, n=2000, seed=0):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    s, y = np.asarray(s), np.asarray(y)
    v = []
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        if y[ix].min() != y[ix].max():
            v.append(roc_auc_score(y[ix], s[ix]))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def analyse():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    R = [json.loads(l) for l in open(OUT_RAW)]
    V = [r for r in R if r["split"] == "valid"]
    T = [r for r in R if r["split"] == "test"]

    def feats(rs):
        pa = np.array([r["pA"] for r in rs]); pb = np.array([r["pB"] for r in rs])
        lo = np.log(pa + 1e-12) - np.log(pb + 1e-12)
        pab = pa / (pa + pb)
        hab = -(pab * np.log2(pab + 1e-12) + (1 - pab) * np.log2(1 - pab + 1e-12))
        return lo, pab, hab, pa + pb, np.array([r["H_full"] for r in rs]), np.array([r["y"] for r in rs], int)
    lo_v, _, _, _, _, y_v = feats(V)
    lo_t, pab_t, hab_t, mass_t, hf_t, y_t = feats(T)
    platt = LogisticRegression(C=1e6).fit(lo_v[:, None], y_v)
    pc = platt.predict_proba(lo_t[:, None])[:, 1]
    pred = pc >= 0.5
    err = (pred != y_t.astype(bool)).astype(int)
    conf = np.maximum(pc, 1 - pc)
    hcal = -(pc * np.log2(pc + 1e-12) + (1 - pc) * np.log2(1 - pc + 1e-12))
    sig = {"H_full (full-vocab entropy)": hf_t, "H_ab (binary entropy of raw P(A|A,B))": hab_t,
           "1 - mass_AB": 1 - mass_t, "1 - calibrated confidence max(p,1-p)": 1 - conf,
           "binary entropy of calibrated p": hcal}
    out = {"n_valid": len(V), "n_test": len(T),
           "model": MODEL + " + LoRA data/ft_local/adapters",
           "triage_auc_test_raw": auroc(pab_t, y_t), "triage_auc_test_ci": boot_ci(pab_t, y_t),
           "platt": {"a": round(float(platt.coef_[0][0]), 4), "b": round(float(platt.intercept_[0]), 4)},
           "error_rate_test": round(float(err.mean()), 4), "n_errors": int(err.sum()),
           "pred_overturn_rate": round(float(pred.mean()), 4), "base_rate_test": round(float(y_t.mean()), 4),
           "base_rate_entropy_bits": round(float(-(y_t.mean() * math.log2(y_t.mean()) + (1 - y_t.mean()) *
                                                   math.log2(1 - y_t.mean()))), 4),
           "H_full_mean_bits": round(float(hf_t.mean()), 4), "H_full_sd": round(float(hf_t.std()), 4),
           "mass_AB_mean": round(float(mass_t.mean()), 4),
           "auroc_predicts_error": {}, "spearman_Hfull_vs_calconf": None}
    if 0 < err.sum() < len(err):
        for k, s in sig.items():
            out["auroc_predicts_error"][k] = {"auroc": auroc(s, err), "ci95": boot_ci(s, err)}
    from scipy.stats import spearmanr
    out["spearman_Hfull_vs_1-calconf"] = round(float(spearmanr(hf_t, 1 - conf)[0]), 4)
    out.pop("spearman_Hfull_vs_calconf")
    # selective prediction: abstain on the most-uncertain 20% by each signal, error rate of the rest
    sel = {}
    for k, s in sig.items():
        keep = s <= np.quantile(s, 0.8)
        sel[k] = round(float(err[keep].mean()), 4)
    out["error_rate_after_abstaining_on_top20pct_uncertain"] = sel
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"score": score, "analyse": analyse}[sys.argv[1]]()
