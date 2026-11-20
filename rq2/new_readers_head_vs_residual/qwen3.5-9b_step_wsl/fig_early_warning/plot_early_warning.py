"""Early-warning figure: Qwen3.5-9B reads GPT-5.1 solutions step by step.

Claim: a probe on 5 selected heads (attention + Gated DeltaNet) flags GPT-5.1's
wrong answers earlier than the residual-stream probe; attention heads alone do
not; once the final answer is visible every method converges.

Inputs: the step-curve and paired-bootstrap text outputs of probe_head_step*.py
(K = 5). Writes source_data.csv and the figure as SVG / PDF / PNG.
"""
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
mpl.rcParams.update({
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
})

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
K = 5

BLUE = "#0F4D92"        # selected heads, attention + DeltaNet (ours)
BLUE_LIGHT = "#7FA7D6"  # selected heads, attention only
BLACK = "#272727"       # residual stream
GREY = "#8F8F8F"        # random heads
GREY_LIGHT = "#BDBDBD"  # length baseline

POINTS = ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "answer"]
X = np.r_[np.arange(10), 10.9]
NUM = r"([+-]?\d\.\d+) \[([+-]?\d\.\d+),([+-]?\d\.\d+)\]"


def read_curves(path):
    """Return {point: [(est, lo, hi) for top, rand, resid, length]} and header n / wrong %."""
    text = path.read_text()
    head = re.search(r"n=(\d+), ([\d.]+)% wrong", text)
    out = {}
    for line in text.splitlines():
        tok = line.split()
        if tok and tok[0] in POINTS:
            vals = re.findall(NUM, line)
            out[tok[0]] = [tuple(map(float, v)) for v in vals[:4]]
    assert len(out) == len(POINTS), path
    return out, int(head.group(1)), float(head.group(2))


def read_paired(path):
    """Return {point: [(est, lo, hi) for top-rand, top-resid, resid-rand]}."""
    out = {}
    for line in path.read_text().splitlines():
        tok = line.split()
        if tok and tok[0] in POINTS:
            out[tok[0]] = [tuple(map(float, v)) for v in re.findall(NUM, line)[:3]]
    assert len(out) == len(POINTS), path
    return out


def arr(d, i):
    return np.array([d[p][i] for p in POINTS])  # shape (11, 3): est, lo, hi


DATASETS = [("aime", "AIME"), ("fresh", "Fresh-2025")]
data = {}
for key, _ in DATASETS:
    c896, n, wrong = read_curves(DATA / f"r_step896_{key}_K{K}.txt")
    c128, _, _ = read_curves(DATA / f"r_step_{key}_K{K}.txt")
    p896 = read_paired(DATA / f"r_paired896_{key}_K{K}.txt")
    p128 = read_paired(DATA / f"r_paired_{key}_K{K}.txt")
    # residual and length curves are identical in both runs; keep one copy
    assert np.allclose(arr(c896, 2), arr(c128, 2)) and np.allclose(arr(c896, 3), arr(c128, 3))
    data[key] = dict(n=n, wrong=wrong,
                     top896=arr(c896, 0), rand896=arr(c896, 1), top128=arr(c128, 0),
                     resid=arr(c896, 2), length=arr(c896, 3),
                     d896=arr(p896, 1), d128=arr(p128, 1))

# source data ---------------------------------------------------------------
rows = ["dataset,point,series,estimate,ci_low,ci_high"]
for key, _ in DATASETS:
    for s in ["top896", "rand896", "top128", "resid", "length", "d896", "d128"]:
        for p, (e, lo, hi) in zip(POINTS, data[key][s]):
            rows.append(f"{key},{p},{s},{e:.3f},{lo:.3f},{hi:.3f}")
(HERE / "source_data.csv").write_text("\n".join(rows) + "\n")

# figure --------------------------------------------------------------------
fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1], hspace=0.12, wspace=0.12,
                      left=0.075, right=0.985, top=0.86, bottom=0.095)
axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
for c in range(2):
    axes[0, c].sharex(axes[1, c])
axes[0, 1].sharey(axes[0, 0])
axes[1, 1].sharey(axes[1, 0])

curve = X[:-1]
ans = X[-1]

def draw_series(ax, a, color, label, ls="-", marker="o", ms=3.2, lw=1.3, band=False, z=3, ans_err=False, dx=0.0):
    ax.plot(curve, a[:-1, 0], ls=ls, color=color, lw=lw, marker=marker, ms=ms,
            mec="white", mew=0.5, label=label, zorder=z)
    if band:
        ax.fill_between(curve, a[:-1, 1], a[:-1, 2], color=color, alpha=0.13, lw=0, zorder=1)
    if ans_err:
        ax.errorbar(ans + dx, a[-1, 0], yerr=[[a[-1, 0] - a[-1, 1]], [a[-1, 2] - a[-1, 0]]],
                    color=color, lw=1.0, capsize=2, zorder=z - 1)
    ax.plot(ans + dx, a[-1, 0], marker=marker, ms=ms + 0.6, color=color, mec="white", mew=0.5,
            ls="none", zorder=z + 1)

for c, (key, name) in enumerate(DATASETS):
    d = data[key]
    ax = axes[0, c]
    draw_series(ax, d["length"], GREY_LIGHT, "Length baseline (log tokens, log steps)",
                ls=(0, (1, 1.5)), marker="^", ms=2.6, lw=1.0, z=2)
    draw_series(ax, d["rand896"], GREY, f"{K} random heads (mean of 10 draws)",
                ls=(0, (4, 2)), marker="o", ms=2.6, lw=1.0, z=3)
    draw_series(ax, d["top128"], BLUE_LIGHT, f"{K} selected heads, attention layers only",
                marker="s", ms=2.6, lw=1.0, z=4)
    draw_series(ax, d["resid"], BLACK, "Residual stream (best layer)",
                marker="D", ms=2.8, band=True, z=5, ans_err=True, dx=-0.18)
    draw_series(ax, d["top896"], BLUE, f"{K} selected heads, attention + DeltaNet",
                marker="o", ms=3.4, lw=1.6, band=True, z=6, ans_err=True, dx=0.18)
    ax.axhline(0.5, color=GREY_LIGHT, lw=0.6, zorder=0)
    ax.axvline(9.95, color=GREY_LIGHT, lw=0.6, ls=":", zorder=0)
    ax.set_title(f"{name}   (n = {d['n']} solutions, {d['wrong']:.0f}% wrong)", loc="left", pad=3)
    ax.tick_params(labelbottom=False)
    ax.set_ylim(0.40, 0.95)
    ax.set_yticks(np.arange(0.4, 0.96, 0.1))

    # paired differences: selected heads minus residual stream
    bx = axes[1, c]
    bx.axhline(0, color=GREY, lw=0.7, zorder=0)
    bx.axvline(9.95, color=GREY_LIGHT, lw=0.6, ls=":", zorder=0)
    for s, color, dx, mk in [("d128", BLUE_LIGHT, -0.16, "s"), ("d896", BLUE, 0.16, "o")]:
        a = d[s]
        sig = (a[:, 1] > 0) | (a[:, 2] < 0)
        bx.errorbar(X + dx, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]],
                    fmt="none", ecolor=color, elinewidth=0.9, capsize=1.6, zorder=2)
        bx.plot(X[sig] + dx, a[sig, 0], mk, color=color, ms=3.4, mec=color, zorder=3)
        bx.plot(X[~sig] + dx, a[~sig, 0], mk, color="white", ms=3.4, mec=color, mew=0.9, zorder=3)
    bx.set_ylim(-0.12, 0.21)
    bx.set_yticks([-0.1, 0, 0.1, 0.2])
    bx.set_xticks(X)
    bx.set_xticklabels([p.replace("answer", "+answer").replace(".0", "") if p == "0.0" else
                        p.replace("answer", "+answer") for p in POINTS])
    bx.set_xlim(-0.5, 11.4)

axes[0, 1].tick_params(labelleft=False)
axes[1, 1].tick_params(labelleft=False)
axes[0, 0].set_ylabel("AUROC for GPT-5.1 answer wrong")
axes[1, 0].set_ylabel("Δ AUROC\n(selected heads − residual)")
fig.supxlabel("Fraction of GPT-5.1 reasoning steps read by Qwen3.5-9B (final-answer step withheld until +answer)",
              fontsize=7, y=0.025)

for ax, lab in zip(axes.flat, "abcd"):
    ax.text(-0.02 if ax in axes[:, 0] else -0.01, 1.02, lab, transform=ax.transAxes,
            fontsize=8, fontweight="bold", ha="right", va="bottom")

h, l = axes[0, 0].get_legend_handles_labels()
order = [4, 3, 2, 1, 0]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=3,
           bbox_to_anchor=(0.53, 1.0), handlelength=2.6, columnspacing=1.6, handletextpad=0.5)
axes[1, 1].text(0.99, 0.96, "filled: paired 95% CI excludes 0", transform=axes[1, 1].transAxes,
                ha="right", va="top", fontsize=6.3, color=BLACK)

stem = HERE / "early_warning_qwen35_K5"
fig.savefig(f"{stem}.svg")
fig.savefig(f"{stem}.pdf")
fig.savefig(f"{stem}.png", dpi=600)
print("saved", stem)
