"""Outcome probes on CRV attribution-graph features (extract/extract_graphs.py). Prints only; saves nothing.

Everything is evaluated on the same trajectories (those with graph features in graph_feats.jsonl), next to
train_probe.py's baselines and hidden-state probe, with the same grouped 5-fold CV.
Graph features scale with prompt length, so the prompt's token count is reported as a baseline too.

Usage:
  python train_probe_graph.py out/aime_gpt-5.1_none
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extract.extract_graphs import FEATURE_NAMES
from train_probe import cv_scores, load_steps, row, to_traj


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--layer", type=int, default=16, help="hidden_states layer for the hidden-state probe")
    args = ap.parse_args()
    d = Path(args.out_dir)

    recs = [r for r in map(json.loads, open(d / "graph_feats.jsonl"))]
    ok = [r for r in recs if "feats" in r]
    skipped = {}
    for r in recs:
        if "skipped" in r:
            skipped[r["skipped"]] = skipped.get(r["skipped"], 0) + 1
    print(f"graph_feats.jsonl: {len(ok)} with features, skipped {skipped or 0}")

    S, layers = load_steps(d, "outcome")
    T = to_traj(S)
    pos = {g: i for i, g in enumerate(T["group"])}
    rows = np.array([pos[f"{d.name}:{r['id']}"] for r in ok])
    y, g = T["y"][rows], T["group"][rows]
    G = np.nan_to_num(np.array([r["feats"] for r in ok]), posinf=0.0, neginf=0.0)
    H = T["hidden_last@final"][rows, list(layers).index(args.layer)]

    print(f"\n== trajectory-level CV on {d.name} (graph subset): {len(y)} rows, {y.sum()} wrong ({y.mean():.1%}) ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    row("prompt tokens (raw score)", y, np.array([r["n_tokens"] for r in ok], dtype=float), False)
    row("ent_mean@avg (raw score)", y, T["ent_mean@avg"][rows], False)
    row(f"hidden_last@final L{args.layer}", y, cv_scores(H, y, g), True)
    row("graph feats (LR)", y, cv_scores(G, y, g, make=lr), True)
    row("graph feats (GBM)", y, cv_scores(G, y, g, make=gbm), True)
    row(f"graph + hidden L{args.layer} (LR)", y, cv_scores(np.concatenate([G, H], 1), y, g), True)

    coef = lr().fit(G, y)[-1].coef_[0]
    print("\ngraph features with largest |coef| (standardized LR, fit on all; + = more likely wrong):")
    for i in np.argsort(-np.abs(coef))[:10]:
        print(f"  {FEATURE_NAMES[i]:30s} {coef[i]:+.2f}")


if __name__ == "__main__":
    main()
