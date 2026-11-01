"""Does the probe generalize across AIME years, or lean on memorized / era-specific problems? Prints only; CPU only.

Trajectory-level outcome probes (same features / classifier as train_probe.py):
  A. pooled 5-fold CV scores, AUROC broken down by year bin and by problem number (difficulty proxy);
     within-bin AUROC can't come from reading difficulty differences between bins
  B. temporal split: train on years <= cutoff, test on later years; compared with the pooled-CV AUROC
     on the same test problems (difference = cost of never seeing that era, beyond random-split CV)

Problem ids index di-zhang-fdu/AIME_1983_2024 (see extract/gen_traj.py), which gives Year and Problem Number.

Usage (from gpt51_crv/):
  python -m experiments.probe_by_year out/aime_gpt-5.1_none
"""
import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

from extract.gen_traj import HF_DATASETS
from train_probe import clf, cv_scores, load_steps, to_traj

YEAR_BINS = [(1983, 1999), (2000, 2009), (2010, 2019), (2020, 2024)]
PNUM_BINS = [(1, 5), (6, 10), (11, 15)]
CUTOFFS = [2009, 2014, 2019]


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24])
    args = ap.parse_args()
    d = Path(args.out_dir)

    S, layers = load_steps(d, "outcome")
    T = to_traj(S)
    ids = np.array([int(g.split(":")[1]) for g in T["group"]])
    ds = load_dataset(HF_DATASETS["aime"][0], split="train")
    year = np.array(ds["Year"])[ids]
    pnum = np.array(ds["Problem Number"])[ids]
    y, g = T["y"], T["group"]

    li = [list(layers).index(l) for l in args.layers]
    scores = {"problem number (raw)": pnum.astype(float),
              "year (raw)": year.astype(float),
              "ent_mean@avg (raw)": T["ent_mean@avg"],
              "n_steps (raw)": T["n_steps"]}
    for i, l in zip(li, args.layers):
        scores[f"probe L{l} (CV)"] = cv_scores(T["hidden_last@final"][:, i], y, g)

    print(f"\n== {d.name}: {len(y)} trajectories, {y.mean():.1%} wrong ==")
    print("\n-- A. AUROC within bins (pooled CV scores; raw scores as-is)")
    for col, bins in [("year", YEAR_BINS), ("problem #", PNUM_BINS)]:
        v = year if col == "year" else pnum
        masks = [(f"{lo}-{hi}", (v >= lo) & (v <= hi)) for lo, hi in bins] + [("all", np.ones(len(y), bool))]
        print(f"\n{col:24s}" + "".join(f"{n:>11s}" for n, _ in masks))
        print(f"{'n / %wrong':24s}" + "".join(f"{f'{m.sum()}/{y[m].mean():.0%}':>11s}" for _, m in masks))
        for name, s in scores.items():
            print(f"{name:24s}" + "".join(f"{auc(y[m], s[m]):11.3f}" for _, m in masks))

    print("\n-- B. temporal split: train <= cutoff, test > cutoff (AUROC on the test years)")
    print(f"{'features':24s}" + "".join(f"{f'<={c} | CV':>17s}" for c in CUTOFFS))
    print(f"{'n train / test':24s}" + "".join(f"{f'{(year <= c).sum()}/{(year > c).sum()}':>17s}" for c in CUTOFFS))
    for i, l in zip(li, args.layers):
        X, cells = T["hidden_last@final"][:, i], []
        for c in CUTOFFS:
            tr, te = year <= c, year > c
            s = clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            cells.append(f"{auc(y[te], s):.3f} | {auc(y[te], scores[f'probe L{l} (CV)'][te]):.3f}")
        print(f"{f'probe L{l}':24s}" + "".join(f"{c:>17s}" for c in cells))
    # reverse direction: train on recent, test on old
    print(f"\n{'reverse (train > c)':24s}" + "".join(f"{f'test <={c}':>17s}" for c in CUTOFFS))
    for i, l in zip(li, args.layers):
        X = T["hidden_last@final"][:, i]
        cells = [auc(y[year <= c], clf().fit(X[year > c], y[year > c]).predict_proba(X[year <= c])[:, 1])
                 for c in CUTOFFS]
        print(f"{f'probe L{l}':24s}" + "".join(f"{c:17.3f}" for c in cells))


if __name__ == "__main__":
    main()
