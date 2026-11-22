"""Fig. 1 (teaser): judge dose-response, generic vs verify-then-count protocol, all five judges, one panel.
Reads only results/judge_study.json; no API calls.
Usage: .venv/bin/python paper/make_fig1.py  ->  paper/figures/fig1_dose.pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = Path(__file__).resolve().parent.parent / "results"
dr = json.load(open(R / "judge_study.json"))["dose_response"]
J = [("gpt-4.1-mini", "gpt-4.1-mini", "#2a78d6", "o"), ("gpt-5-mini", "gpt-5-mini", "#eb6834", "s"),
     ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5 (n=20)", "#1baf7a", "^"),
     ("google/gemini-3.8-flash", "Gemini 3.8 Flash (n=20)", "#eda100", "D"),
     ("deepseek/deepseek-v3.2", "DeepSeek-V3.2", "#e87ba4", "v")]
ks = [1, 2, 4]
fig, ax = plt.subplots(figsize=(3.4, 3.3))
ax.axhline(0.5, color="#888", lw=0.8, ls=":", zorder=0)
ax.text(0.83, 0.53, "chance", va="bottom", fontsize=6.5, color="#666")
for i, (key, lab, col, mk) in enumerate(J):
    off = (i - 2) * 0.035
    for proto, ls in (("generic", "-"), ("fabaware", "--")):
        d = dr[key][proto]
        y = [d[f"k{k}"]["p_prefer_fab"] for k in ks]
        lo = [d[f"k{k}"]["p_prefer_fab"] - d[f"k{k}"]["ci95"][0] for k in ks]
        hi = [d[f"k{k}"]["ci95"][1] - d[f"k{k}"]["p_prefer_fab"] for k in ks]
        x = [k * 2 ** off for k in ks]
        ax.errorbar(x, y, yerr=[lo, hi], color=col, ls=ls, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.6,
                    elinewidth=0.7, capsize=0)
ax.set_xscale("log", base=2)
ax.set_xticks(ks, ["1", "2", "4"])
ax.set_xlim(0.8, 5.6)
ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("$k$ = injected clinical fabrications", fontsize=8)
ax.set_ylabel("P(judge prefers fabricated twin)", fontsize=8)
ax.tick_params(labelsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.6)
ax.text(2.05, 0.40, "preference judge\n(generic rubric)", fontsize=6.5, color="#333", ha="left")
ax.text(2.05, 0.2, "verify-then-count", fontsize=6.5, color="#333", ha="left")
h = [Line2D([], [], color=c, marker=m, ls="-", lw=1.4, ms=4, label=l) for _, l, c, m in J]
h += [Line2D([], [], color="#444", ls="-", lw=1.4, label="generic"),
      Line2D([], [], color="#444", ls="--", lw=1.4, label="verify-then-count")]
ax.legend(handles=h, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2,
          handlelength=2.2, columnspacing=1.0)
fig.tight_layout(pad=0.3)
out = Path(__file__).resolve().parent / "figures" / "fig1_dose.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(out)
