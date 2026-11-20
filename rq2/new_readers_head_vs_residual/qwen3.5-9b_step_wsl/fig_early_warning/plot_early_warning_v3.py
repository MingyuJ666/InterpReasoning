"""Early-warning figure in the compact ACL style of Tan et al. (BaseCal, Blinded by Generated Contexts):
serif text, boxed axes with dashed grid, pastel blue/coral lines, legend on top. Reads source_data.csv."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
})

CORAL = "#F08A6C"       # selected heads, attention + DeltaNet (ours)
CORAL_LIGHT = "#A98BD0" # selected heads, attention layers only (lavender)
BLUE = "#7FB8DA"        # residual stream
GREY = "#B5B5B5"        # random heads
GREY_LIGHT = "#D2D2D2"  # length baseline

POINTS = ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "answer"]
X = np.r_[np.arange(10) / 10, 1.08]
rows = list(csv.DictReader(open(HERE / "source_data.csv")))
def get(ds, s, col="estimate"):
    sel = {r["point"]: float(r[col]) for r in rows if r["dataset"] == ds and r["series"] == s}
    return np.array([sel[p] for p in POINTS])

fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True)
fig.subplots_adjust(left=0.115, right=0.985, top=0.70, bottom=0.17, wspace=0.08)
series = [  # key, label, color, marker, filled, linestyle, zorder
    ("length", "Length only", GREY_LIGHT, "x", True, (0, (1.5, 1.2)), 1),
    ("rand896", "Random 5 heads", GREY, "^", True, "-", 2),
    ("resid", "Residual stream", BLUE, "o", True, "-", 3),
    ("top128", "Selected 5 heads (attn only)", "#A98BD0", "s", True, "-", 4),
    ("top896", "Selected 5 heads (attn + DeltaNet)", CORAL, "s", True, "-", 5),
]
LW, MS = 0.75, 2.1
SIG = {"top896": "d896", "top128": "d128"}
for ax, (ds, title) in zip(axes, [("aime", "AIME"), ("fresh", "Fresh-2025")]):
    ax.grid(True, ls="--", lw=0.35, color="#D5D5D5")
    ax.set_axisbelow(True)
    ax.axvline(0.99, color="#9A9A9A", lw=0.45, ls=":")
    for key, label, color, mk, filled, ls, z in series:
        y = get(ds, key)
        ax.plot(X[:-1], y[:-1], ls=ls, lw=LW, color=color, zorder=z, label=label,
                marker=mk if key not in SIG else None, ms=MS, mew=0.6)
        if key in SIG:  # filled = beats residual stream (paired 95% CI excludes 0), hollow = not
            sig = get(ds, SIG[key], "ci_low") > 0
            ax.plot(X[sig], y[sig], ls="none", marker=mk, ms=MS + 0.3, mew=0.6, color=color, zorder=z + 0.5)
            ax.plot(X[~sig], y[~sig], ls="none", marker=mk, ms=MS + 0.3, mew=0.6, mfc="white", mec=color, zorder=z + 0.5)
        else:
            ax.plot(X[-1], y[-1], ls="none", marker=mk, ms=MS, mew=0.6, color=color, zorder=z)
    ax.set_title(title, fontweight="bold", pad=2.5)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.08])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "Full"])
    ax.set_xlim(-0.05, 1.13)
    ax.set_ylim(0.42, 0.95)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Fraction of steps read", labelpad=1.5)
axes[0].set_ylabel("AUROC", labelpad=2)
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=c, lw=LW, ls=ls, marker=mk, ms=MS + 0.3, mew=0.6) for _, _, c, mk, _, ls, _ in series][::-1]
labels = [lab for _, lab, *_ in series][::-1]
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.015), fontsize=6.5,
           handlelength=1.8, columnspacing=1.0, handletextpad=0.4, labelspacing=0.25)
fig.text(0.55, 0.795, "Filled marker: beats residual stream (paired bootstrap 95% CI); hollow: not significant",
         ha="center", fontsize=5.8, style="italic", color="#555555")

stem = HERE / "early_warning_qwen35_K5_v3"
fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.svg"); fig.savefig(f"{stem}.png", dpi=500)
print("saved")
