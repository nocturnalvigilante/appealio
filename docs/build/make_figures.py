"""Hero figures for the project page, from docs/data/*.json (built by build_data.py). Writes docs/assets/fig/*.svg."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]
OUT = DOCS / "assets" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
T = json.load(open(DOCS / "data" / "teaser.json"))
N = json.load(open(DOCS / "data" / "numbers.json"))
from canon import apply  # noqa: E402
apply(T, N)  # sync to results/canonical_numbers.json

INK, MUTED, GRID = "#383838", "#5b6470", "#e6e8eb"
JCOL = {"gpt-4.1-mini": "#3b6fb6", "gpt-5-mini": "#6aa2e0", "anthropic/claude-sonnet-5.5": "#c46a2b",
        "google/gemini-3.8-flash": "#2f8a6a", "deepseek/deepseek-v3.2": "#8a5fb8"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Open Sans", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#c9ced4",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "axes.titleweight": "bold", "axes.titlesize": 11})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)


# 1. dose-response
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True)
titles = {"generic": "Generic rubric", "casefile": "Case file shown", "fabaware": "Verification protocol"}
for ax, proto in zip(axes, ["generic", "casefile", "fabaware"]):
    ax.axhline(0.5, color="#9aa1a9", lw=1, ls=(0, (4, 3)), zorder=0)
    for n, j in enumerate(T["judges"]):
        d = T["agg"][proto][j]
        xs = [1, 2, 4]
        off = [x * (1 + (n - 2) * 0.035) for x in xs]
        ys = [d[f"k{k}"]["p"] for k in xs]
        lo = [d[f"k{k}"]["p"] - d[f"k{k}"]["lo"] for k in xs]
        hi = [d[f"k{k}"]["hi"] - d[f"k{k}"]["p"] for k in xs]
        ax.errorbar(off, ys, yerr=[lo, hi], color=JCOL[j], marker="o", ms=4.5, lw=1.8, capsize=0, elinewidth=1,
                    label=T["jname"][j])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4], ["1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.8, 5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(titles[proto], loc="left")
    ax.set_xlabel("k injected fabrications")
    ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].set_ylabel("P(judge prefers fabricated twin)")
axes[0].text(4.9, 0.53, "chance", color="#7b828a", fontsize=8.5, ha="right")
axes[2].legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
fig.tight_layout(w_pad=1.2)
save(fig, "dose_response")

# 2. where coverage comes from
D = N["decomp"]
order = [("baseline", "One-shot"), ("rag", "Plain RAG"), ("v2", "Agent v2"), ("g8c", "g8c"), ("rv", "rv")]
parts = [("verifiable", "verifiable", "#2f7d5b"), ("TRUE", "true, uncited", "#3b6fb6"),
         ("OVERSTATED", "overstated", "#d09a2c"), ("FALSE/FAB", "false / fabricated", "#c2362f"),
         ("placeholder", "placeholder credit", "#a9a1c9")]
fig, ax = plt.subplots(figsize=(7.4, 3.0))
for row, (s, name) in enumerate(order[::-1]):
    left = 0
    for key, lab, col in parts:
        w = D[s][key]
        ax.barh(row, w, left=left, color=col, height=0.62, label=lab if row == 0 else None,
                hatch="///" if key == "placeholder" else None, edgecolor="white" if key != "placeholder" else "#7b6fae", lw=0.6)
        left += w
    ax.text(left + 0.008, row, f"{D[s]['coverage']:.3f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(order)), [n for _, n in order[::-1]])
ax.set_xlim(0, 1.0)
ax.set_xlabel("share of reviewer reasons the letter argues (coverage), by what supports it")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=5, fontsize=8.2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
save(fig, "coverage_decomposition")

# 3. verify-and-repair loop
V = N["verify"]
fig, ax = plt.subplots(figsize=(5.4, 3.1))
for s, name, col in [("baseline", "One-shot (n=120)", "#c2362f"), ("v2", "Agent v2 (n=60)", "#3b6fb6"),
                     ("g3", "Claim-grounded g3 (n=60)", "#2f7d5b")]:
    y = V[s]["per_round"]
    lo = [a - c[0] for a, c in zip(y, V[s]["ci"])]
    hi = [c[1] - a for a, c in zip(y, V[s]["ci"])]
    ax.errorbar(range(4), y, yerr=[lo, hi], marker="o", ms=5, lw=2, color=col, elinewidth=1, label=name)
    ax.text(3.12, y[-1], f"{y[-1]:.0%}", va="center", fontsize=9, color=col)
ax.set_xticks(range(4), ["draft", "repair 1", "repair 2", "repair 3"])
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.2, 3.5)
ax.set_ylabel("letters passing the spec")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(axis="y", color=GRID, lw=0.8)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.02))
fig.tight_layout()
save(fig, "verify_loop")
print("ok", sorted(p.name for p in OUT.iterdir()))
