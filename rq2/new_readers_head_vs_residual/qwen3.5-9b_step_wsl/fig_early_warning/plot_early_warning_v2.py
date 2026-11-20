"""Early-warning figure, editorial style. Reads source_data.csv from the same folder."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 4, "ytick.major.pad": 4,
    "xtick.color": "#555555", "ytick.color": "#555555",
})

INK = "#1B1B1F"
MUTED = "#8A8A93"
HAIR = "#E6E6EA"
OURS = "#2E3F95"
OURS_LIGHT = "#9AA6DA"
RESID = "#2B2B2B"
RAND = "#B3B3BA"
LEN = "#D3D3D8"
WARN = "#C4513F"

POINTS = ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "answer"]
X = np.r_[np.arange(10), 11.0]
data = defaultdict(dict)
with open(HERE / "source_data.csv") as f:
    rows = list(csv.DictReader(f))
for ds in {r["dataset"] for r in rows}:
    for s in {r["series"] for r in rows}:
        sel = {r["point"]: r for r in rows if r["dataset"] == ds and r["series"] == s}
        data[ds][s] = np.array([[float(sel[p][k]) for k in ("estimate", "ci_low", "ci_high")] for p in POINTS])

META = {"aime": ("AIME", "933 solutions · 48% wrong"), "fresh": ("Fresh-2025", "271 solutions · 69% wrong")}

fig = plt.figure(figsize=(7.2, 3.9))
BOLD = dict(family="Arial", fontweight="bold")
outer = fig.add_gridspec(1, 2, left=0.098, right=0.985, top=0.735, bottom=0.135, wspace=0.10)

for c, key in enumerate(["aime", "fresh"]):
    g = outer[c].subgridspec(2, 1, height_ratios=[6.2, 0.9], hspace=0.08)
    ax, sx = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    d = data[key]
    cx = X[:-1]

    for y in np.arange(0.5, 0.95, 0.1):
        ax.axhline(y, color=HAIR, lw=0.6, zorder=0)
    ax.axvspan(9.6, 11.6, color="#F6F6F8", lw=0, zorder=0)

    ours, resid = d["top896"][:-1, 0], d["resid"][:-1, 0]
    ax.fill_between(cx, resid, ours, where=ours >= resid, interpolate=True, color=OURS, alpha=0.10, lw=0, zorder=1)
    ax.fill_between(cx, resid, ours, where=ours < resid, interpolate=True, color=WARN, alpha=0.12, lw=0, zorder=1)

    ax.plot(cx, d["length"][:-1, 0], color=LEN, lw=0.9, ls=(0, (1, 1.6)), zorder=2)
    ax.plot(cx, d["rand896"][:-1, 0], color=RAND, lw=0.9, ls=(0, (3.5, 2)), zorder=2)
    ax.plot(cx, d["top128"][:-1, 0], color=OURS_LIGHT, lw=1.0, zorder=3)
    ax.plot(cx, resid, color=RESID, lw=1.3, zorder=4)
    ax.plot(cx, ours, color=OURS, lw=2.0, zorder=5, solid_capstyle="round")
    ax.plot(cx, ours, "o", color=OURS, ms=3.0, mec="white", mew=0.7, zorder=6)

    # +answer column: dot with 95% CI whisker
    for s, col, dx, ms in [("resid", RESID, -0.32, 3.0), ("top128", OURS_LIGHT, 0.0, 2.6), ("top896", OURS, 0.32, 3.4)]:
        e, lo, hi = d[s][-1]
        ax.plot([X[-1] + dx] * 2, [lo, hi], color=col, lw=0.9, solid_capstyle="round", zorder=4)
        ax.plot(X[-1] + dx, e, "o", color=col, ms=ms, mec="white", mew=0.6, zorder=5)
    ax.plot(X[-1], d["rand896"][-1, 0], "_", color=RAND, ms=6, mew=1.0, zorder=3)
    ax.plot(X[-1], d["length"][-1, 0], "_", color=LEN, ms=6, mew=1.0, zorder=3)

    ax.set_xlim(-0.4, 11.6)
    ax.set_ylim(0.42, 0.94)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if c:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("AUROC  ·  GPT-5.1 answer is wrong", color=MUTED, labelpad=6)
    name, sub = META[key]
    t = ax.text(0.0, 1.02, name, transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom", **BOLD)
    ax.annotate(sub, xy=(1, 0), xycoords=t, xytext=(6, 0), textcoords="offset points",
                fontsize=7, color=MUTED, va="bottom")
    ax.text(X[-1], 0.43, "full\ntrajectory", ha="center", va="bottom", fontsize=6, color=MUTED, linespacing=1.1)

    # significance strip: selected heads minus residual, paired 95% CI
    for row, (s, col) in enumerate([("d128", OURS_LIGHT), ("d896", OURS)]):
        a = d[s]
        for xi, (e, lo, hi) in zip(X, a):
            if lo > 0:
                sx.plot(xi, row, "o", color=col, ms=4.0, mec=col, zorder=3)
            elif hi < 0:
                sx.plot(xi, row, "o", color=WARN, ms=4.0, mec=WARN, zorder=3)
            else:
                sx.plot(xi, row, "o", color="white", ms=3.4, mec="#C8C8CE", mew=0.9, zorder=3)
        sx.axhline(row, color=HAIR, lw=0.5, zorder=1)
    sx.set_xlim(ax.get_xlim())
    sx.set_ylim(-0.7, 1.7)
    sx.set_yticks([1, 0])
    sx.set_yticklabels(["attn + DeltaNet", "attn only"] if c == 0 else [], fontsize=6.3, color=MUTED)
    sx.set_xticks(X)
    sx.set_xticklabels(["0", ".1", ".2", ".3", ".4", ".5", ".6", ".7", ".8", ".9", "+ans"], fontsize=6.5)
    for sp in sx.spines.values():
        sp.set_visible(False)
    sx.axvspan(9.6, 11.6, color="#F6F6F8", lw=0, zorder=0)

L = 0.02
fig.text(L, 0.975, "Before the answer appears, five selected heads detect GPT-5.1's errors better than the residual stream",
         fontsize=10, color=INK, va="top", **BOLD)
fig.text(L, 0.915, "Qwen3.5-9B reads a growing fraction of each GPT-5.1 solution, and a linear probe predicts whether the final answer is wrong "
         "(5-fold CV).\nShaded gap: selected heads above (blue) or below (red) the residual stream. Whiskers at +ans: 95% bootstrap CI.",
         fontsize=6.8, color=MUTED, va="top", linespacing=1.35)
fig.text(0.098, 0.03, r"fraction of GPT-5.1 reasoning steps read  $\rightarrow$", ha="left", fontsize=6.8, color=MUTED)
strip_keys = [
    Line2D([], [], ls="none", marker="o", ms=4.0, color=OURS, label="heads beat residual"),
    Line2D([], [], ls="none", marker="o", ms=4.0, color=WARN, label="residual beats heads"),
    Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec="#C8C8CE", mew=0.9, label="not significant  (paired 95% CI)"),
]
fig.legend(handles=strip_keys, loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=3, frameon=False,
           fontsize=6.4, handletextpad=0.3, columnspacing=1.4, labelcolor=MUTED)

handles = [
    Line2D([], [], color=OURS, lw=2.0, marker="o", ms=3, mec="white", label="selected heads · attn + DeltaNet"),
    Line2D([], [], color=OURS_LIGHT, lw=1.0, label="selected heads · attn only"),
    Line2D([], [], color=RESID, lw=1.3, label="residual stream"),
    Line2D([], [], color=RAND, lw=0.9, ls=(0, (3.5, 2)), label="5 random heads"),
    Line2D([], [], color=LEN, lw=0.9, ls=(0, (1, 1.6)), label="length only"),
]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L - 0.006, 0.845), ncol=5, frameon=False,
           fontsize=6.5, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, labelcolor=INK)

stem = HERE / "early_warning_qwen35_K5_v2"
for ext in ("svg", "pdf"):
    fig.savefig(f"{stem}.{ext}")
fig.savefig(f"{stem}.png", dpi=400)
print("saved", stem)
