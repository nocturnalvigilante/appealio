"""Coverage vs unsupported-claim rate on IMR-Appeal test (n=120). Reads only results files; no API calls.
Usage: .venv/bin/python paper/make_tradeoff.py  ->  paper/figures/tradeoff.pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "results"
bt = json.load(open(R / "benchmark_test.json"))["systems"]
ab = json.load(open(R / "grounded_ablations_test.json"))["systems"]
names = {"baseline": "One-shot", "rag": "Plain RAG", "selfrefine": "Self-refine", "v2": "Agent v2",
         "v3": "Agent v3", "g3": "Claim-grounded (g3)", "g3-noF": "g3 $-$final check", "g3-noV": "g3 $-$verifier",
         "g3-noB": "g3 $-$binding", "g8c": "g8c", "rv": "rv"}
pts = {k: bt[k] for k in ["baseline", "rag", "selfrefine", "v2", "v3", "g3"]}
pts.update({k: ab[k] for k in ["g3-noF", "g3-noV", "g3-noB"]})
pts["g8c"] = json.load(open(R / "grounded_g8c_test.json"))["systems"]["g8c"]
pts["rv"] = json.load(open(R / "revise_test.json"))["test"]["systems"]["rv"]
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for k, s in pts.items():
    x, y = s["unsupported_rate"], s["coverage"]
    abl = k.startswith("g3-")
    c = "#2a6f97" if k.startswith("g") else "#6a3d9a" if k == "rv" else ("#999999" if k in ("baseline", "selfrefine") else "#c0504d")
    ax.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["ci95"][0]], [x["ci95"][1] - x["mean"]]],
                yerr=[[y["mean"] - y["ci95"][0]], [y["ci95"][1] - y["mean"]]], fmt="o" if not abl else "s",
                ms=4, color=c, mfc="white" if abl else c, elinewidth=0.6, capsize=1.5)
    off = {"baseline": (-60, 4), "selfrefine": (4, -9), "rag": (4, 4), "v2": (4, -10), "v3": (4, 3),
           "g3": (4, -9), "g3-noF": (4, 2), "g3-noV": (4, -8), "g3-noB": (-20, -11), "g8c": (-14, -10), "rv": (-14, 3)}[k]
    ax.annotate(names[k], (x["mean"], y["mean"]), xytext=off, textcoords="offset points", fontsize=6)
ax.set_xscale("symlog", linthresh=0.02)
ax.set_xlabel("Unsupported-claim rate (lower is better)", fontsize=7)
ax.set_ylabel("Reviewer-reason coverage", fontsize=7)
ax.tick_params(labelsize=6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "figures" / "tradeoff.pdf")
