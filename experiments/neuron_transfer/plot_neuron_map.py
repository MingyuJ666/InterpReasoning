"""Verify and plot Figure 4 (AIME -> Omni-MATH single-neuron and few-neuron probe transfer) from saved summaries.

CPU-only, requires only numpy and matplotlib. Prints every marker reported in Figure 4 (including the Qwen3.5-9B
top-1 AIME neuron reaching 0.829 AUROC on Omni-MATH and the Llama-3.1-8B top-5 neuron probe reaching 0.765 AUROC)
and writes `out/rq2_neuron_map.pdf`.

Usage (from repository root):
  python experiments/neuron_transfer/plot_neuron_map.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
MODELS = [("Llama-3.1-8B", "llama", 16), ("Qwen3-8B", "qwen3", 24), ("Qwen3.5-9B", "qwen35", 20)]
LLAMA_K50 = {"aime": 0.8512, "omnimath": 0.7499}
INK, TICK, GREYD, BLUE = "#242428", "#6B7280", "#C4C8CF", "#8FB0CF"
MK = [("o", "#DB8A6A", 4.5), ("s", "#D3CAA4", 4.1), ("^", "#8DB8AD", 4.7), ("v", "#6F93BD", 4.7), ("D", INK, 4.0)]
LEG = ["Random neuron", "Top 1,500 on AIME", "Top-1 neuron", "Top-5 probe", "Top-20 probe", "Top-50 probe", "Residual probe"]


def load_points(folder):
    d = json.load(open(DATA / folder / "data_math.json"))
    s = np.array(d["scatter"])
    top = s[:1500]
    pr = d["probe"]
    k = {kk: (pr["aime"][i], pr["omnimath"][i]) for i, kk in enumerate(pr["ks"])}
    if folder == "llama":
        k[50] = (LLAMA_K50["aime"], LLAMA_K50["omnimath"])
    elif 50 not in k:
        p50 = json.load(open(DATA / folder / "probe_k50.json"))
        i = p50["ks"].index(50)
        k[50] = (p50["aime"][i], p50["omnimath"][i])
    big = [(top[0, 0], top[0, 1]), k[5], k[20], k[50], (d["resid_ref"]["aime"], d["resid_ref"]["omnimath"])]
    return d, s, big


def main():
    plt.rcParams.update({"font.size": 6.8, "axes.edgecolor": INK, "text.color": INK})
    fig = plt.figure(figsize=(455.24 / 72, 1.70))
    gs = fig.add_gridspec(1, 3, left=0.078, right=0.995, top=0.788, bottom=0.175, wspace=0.059)
    XL, YL = (0.5, 0.936), (0.36, 1.023)
    labels = ["Top-1", "Top-5", "Top-20", "Top-50", "Resid"]

    for j, (name, folder, layer) in enumerate(MODELS):
        d, s, big = load_points(folder)
        top, rnd = s[:1500], s[1500:]
        top0 = d["top"][0]
        print(
            f"{name:13s} ({d['n_neurons']:,} neurons; top-1 = L{top0['layer']} U{top0['unit']}): "
            + "  ".join(f"{lb} AIME={a:.3f}/Omni={o:.3f}" for lb, (a, o) in zip(labels, big))
        )
        ax = fig.add_subplot(gs[0, j])
        ax.plot([0.5, 0.93], [0.5, 0.93], color="#B9C0CC", lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.axhline(0.5, color="#B9C0CC", lw=0.5, zorder=1)
        ax.scatter(rnd[:, 0], rnd[:, 1], s=1.5, color=GREYD, lw=0, zorder=2, rasterized=True)
        ax.scatter(top[1:, 0], top[1:, 1], s=2.0, color=BLUE, alpha=0.85, lw=0, zorder=3, rasterized=True)
        for (x, y), (m, c, ms) in list(zip(big, MK))[::-1]:
            ax.plot([x], [y], marker=m, ms=ms, mfc=c, mec=INK, mew=0.6, ls="none", zorder=6)
        xs = [0.588, 0.6445, 0.700, 0.756, 0.8125]
        for x, (m, c, ms), (a, o) in zip(xs, MK, big):
            ax.plot([x], [0.983], marker=m, ms=ms * 0.8, mfc=c, mec=INK, mew=0.5, ls="none", zorder=7, clip_on=False)
            ax.text(x, 0.926, f"{a:.3f}", ha="center", va="center", fontsize=6.0, color=INK, zorder=7)
            ax.text(x, 0.875, f"{o:.3f}", ha="center", va="center", fontsize=6.0, color=INK, zorder=7)
        ax.text(xs[-1] + 0.011, 0.981, f"L{layer}", ha="left", va="center", fontsize=5.6, color=INK, zorder=7)
        ax.text(0.508, 0.926, "AIME", ha="left", va="center", fontsize=6.0, color=TICK, zorder=7)
        ax.text(0.508, 0.875, "Omni", ha="left", va="center", fontsize=6.0, color=TICK, zorder=7)
        ax.set_xlim(*XL)
        ax.set_ylim(*YL)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("AUROC on Omni-MATH\n(not used to pick)", fontsize=6.8, linespacing=1.0)
        ax.grid(True, ls="-", lw=0.35, color="#EEF0F3")
        ax.set_axisbelow(True)
        ax.tick_params(pad=1.2, labelsize=6.0, length=2)
        ax.set_title(f"{name} · {d['n_neurons']:,} neurons in total", fontsize=7.2, pad=2.5, color=INK)

    fig.text(0.531, 0.0, "AUROC on AIME (neurons are picked here)", ha="center", va="bottom", fontsize=6.9, color=INK)
    H = [
        Line2D([], [], marker="o", ms=2.4, color=GREYD, ls="none"),
        Line2D([], [], marker="o", ms=2.8, color=BLUE, ls="none"),
    ] + [Line2D([], [], marker=m, ms=ms, mfc=c, mec=INK, mew=0.6, ls="none") for m, c, ms in MK]
    fig.legend(H, LEG, loc="upper center", ncol=7, bbox_to_anchor=(0.532, 1.012), handlelength=1.0, columnspacing=1.3,
               handletextpad=0.35, fontsize=6.5, borderaxespad=0.1)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "rq2_neuron_map.pdf", dpi=600)
    print(f"Wrote {OUT / 'rq2_neuron_map.pdf'}")


if __name__ == "__main__":
    main()
