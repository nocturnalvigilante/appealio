"""Make the report figures from results/*.  Usage: python scripts/figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/processed/test.jsonl")}
preds = {json.loads(l)["arm"]: json.loads(l) for l in open(RES / "triage_preds.jsonl")}


def y_of(r):
    return np.array([test[i]["overturned"] for i in r["ids"]], float)


# 1. AUC vs cost
import csv  # noqa: E402
rows = [r for r in csv.DictReader(open(RES / "triage_metrics.csv")) if r["arm"] not in ("router", "router_v2")]
XM = {"deepseek_v3.2_logprob", "llama4_maverick_logprob", "claude_sonnet5.5_stated", "gemini3.8flash_stated",
      "openrouter_auto_stated"}  # OpenRouter arms (scripts/cross_model.py)
LABEL = {"zero_4.1mini": "gpt-4.1-mini zero-shot", "rag_4.1": "gpt-4.1 + RAG", "router_calibrated": "deployed",
         "graphrag_4.1mini": "GraphRAG", "claude_sonnet5.5_stated": "Claude Sonnet 5.5", "gemini3.8flash_stated": "Gemini 3.8 Flash",
         "openrouter_auto_stated": "OpenRouter auto", "llama4_maverick_logprob": "Llama 4 Maverick",
         "knn_retrieval": "kNN", "qwen0.5b_finetuned_local": "Qwen 0.5B LoRA (local)", "length_only": "length only",
         "metadata_lr": "metadata LR", "majority": "majority", "qwen0.5b_zero_local": "Qwen 0.5B untuned"}
fig, ax = plt.subplots(figsize=(6, 3.8))
for r in rows:
    c = float(r["usd_per_1k"]) or 0.01
    col = "#999" if not float(r["usd_per_1k"]) else ("#c1121f" if r["arm"] in XM else "#2a6f97")
    ax.errorbar(c, float(r["auc"]), yerr=[[float(r["auc"]) - float(r["auc_lo"])], [float(r["auc_hi"]) - float(r["auc"])]],
                fmt="o", ms=4, capsize=2, color=col, alpha=.9)
    if r["arm"] in LABEL:
        ax.annotate(LABEL[r["arm"]], (c, float(r["auc"])), fontsize=6.5, xytext=(4, -9 if r["arm"] in
                    ("gemini3.8flash_stated", "graphrag_4.1mini", "llama4_maverick_logprob") else 3), textcoords="offset points")
ax.scatter([], [], color="#2a6f97", label="OpenAI arms")
ax.scatter([], [], color="#c1121f", label="other families (OpenRouter)")
ax.scatter([], [], color="#999", label="free baselines / local")
ax.legend(fontsize=6.5, loc="lower right")
ax.set_xscale("log")
ax.set_xlabel("USD per 1,000 cases (log; free baselines at 0.01)")
ax.set_ylabel("AUC (95% bootstrap CI)")
ax.set_title("Triage: discrimination vs cost (2024-25 test, n=388)")
fig.tight_layout()
fig.savefig(FIG / "auc_vs_cost.png")

# 2. reliability diagram
fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.plot([0, 1], [0, 1], "--", color="#aaa", lw=1)
for arm, col in [("router", "#c1121f"), ("router_calibrated", "#2a6f97"), ("cot_rag_gpt5mini", "#6a994e")]:
    if arm not in preds:
        continue
    p, y = np.array(preds[arm]["p"]), y_of(preds[arm])
    bins = np.clip((p * 10).astype(int), 0, 9)
    xs = [p[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
    ys = [y[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
    ax.plot(xs, ys, "o-", ms=3, color=col, label=arm)
ax.set_xlabel("Predicted chance of overturn")
ax.set_ylabel("Observed overturn rate")
ax.legend(fontsize=7)
ax.set_title("Calibration")
fig.tight_layout()
fig.savefig(FIG / "calibration.png")

# 3. leakage audit: narrative vs strict
lk = json.load(open(RES / "leakage.json"))["summary"]
arms = ["knn_retrieval", "zero_4.1mini", "rag_4.1mini", "rag_4.1"]
nar = [next(float(r["auc"]) for r in rows if r["arm"] == a) for a in arms]
stc = [lk["strict"][a]["auc"] for a in arms]
fig, ax = plt.subplots(figsize=(5, 3))
x = np.arange(len(arms) + 1)
ax.bar(x[:-1] - .2, nar, .4, label="narrative case file", color="#adb5bd")
ax.bar(x[:-1] + .2, stc, .4, label="strict atomic facts", color="#2a6f97")
ax.bar(x[-1] - .2, lk["lexical_probe"]["auc"], .4, color="#adb5bd")
ax.bar(x[-1] + .2, lk["strict"]["lexical_probe_on_strict"]["auc"], .4, color="#2a6f97")
ax.set_xticks(x, arms + ["TF-IDF probe"], fontsize=7)
ax.set_ylim(.5, 1)
ax.set_ylabel("AUC")
ax.legend(fontsize=7)
ax.set_title("Leakage audit: signal that survives strict re-extraction")
fig.tight_layout()
fig.savefig(FIG / "leakage.png")

# 4. fairness: FNR by group for the deployed triage
fz = json.load(open(RES / "fairness.json"))
sg = [r for r in fz["subgroups"] if r["arm"] == "router_calibrated"]
fig, ax = plt.subplots(figsize=(5, 3))
labels = [f"{r['attr']}:{r['group']}\n(n={r['n']})" for r in sg]
ax.bar(range(len(sg)), [r["fnr"] for r in sg], color="#c1121f", alpha=.8, label="FNR (winnable case called weak)")
ax.plot(range(len(sg)), [r["auc"] for r in sg], "ko", ms=4, label="AUC")
ax.set_xticks(range(len(sg)), labels, fontsize=7)
ax.set_ylim(0, 1)
ax.legend(fontsize=7)
ax.set_title("Deployed triage by subgroup")
fig.tight_layout()
fig.savefig(FIG / "fairness_subgroups.png")

# 5. letters
L = [json.loads(l) for l in open(RES / "letters_v2.jsonl")]
fig, axs = plt.subplots(1, 3, figsize=(7, 2.6))
for ax, (title, f) in zip(axs, [("Reviewer-reason coverage", lambda x: x["coverage"]),
                                ("Fabricated patient facts / letter", lambda x: len(x["fabricated"])),
                                ("Verifiable PubMed citations / letter", lambda x: len(x["refs"]["pmids_real"]))]):
    v = [np.mean([f(r[k]) for r in L]) for k in ("baseline", "appealio")]
    e = [np.std([f(r[k]) for r in L]) / np.sqrt(len(L)) for k in ("baseline", "appealio")]
    ax.bar(["one-shot", "Appealio"], v, yerr=e, capsize=3, color=["#adb5bd", "#2a6f97"])
    ax.set_title(title, fontsize=8)
fig.suptitle(f"Letter quality on overturned 2024-25 cases (n={len(L)})", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "letters.png")
print("figures ->", FIG)
