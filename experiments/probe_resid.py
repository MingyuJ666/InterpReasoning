"""Baseline for probe_heads.py: train_probe.py's whole-layer residual-stream probe, reported the same way. Prints only; CPU only.

Features: hidden_last@final (residual stream at the trajectory's last token, answer included) from prefill_feats.npz,
one probe per layer. Rows are the problems probe_heads.py uses (those with at least one parsed step), so the AUROCs
compare directly with its per-head / top-K numbers.
1. Per-layer AUROC, 5-fold CV on set A.
2. Optional set B: train on A, test on B, per layer.

Usage (from gpt51_crv/):
  python -m experiments.probe_resid out/omnimath_gpt-5.1_none                          # A only
  python -m experiments.probe_resid out/aime_gpt-5.1_none out/fresh_gpt-5.1_none  # A -> B
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from extract.gen_traj import load_crv
from train_probe import clf, cv_scores, load_steps, to_traj


def resid_feats(d):
    """hidden_last@final [problems, n_layers, d_model], y (1 = GPT wrong), layers; rows = probe_heads.py's rows."""
    S, layers = load_steps(d)
    T = to_traj(S)
    pos = {g: i for i, g in enumerate(T["group"])}
    rows = [pos[f"{Path(d).name}:{e['expression_id']}"] for e in load_crv(d) if e["step_expressions"]]
    return T["hidden_last@final"][rows], T["y"][rows], [int(l) for l in layers]


Xa, ya, layers = resid_feats(sys.argv[1])
name_a = Path(sys.argv[1]).name
groups = np.arange(len(ya))  # one row per problem
print(f"\n{name_a}: n={len(ya)}, {ya.mean():.1%} wrong")
print(f"\nresidual-stream probe per layer, 5-fold CV on {name_a} (AUROC)")
print("  ".join(f"L{l}:{roc_auc_score(ya, cv_scores(Xa[:, i], ya, groups)):.3f}"
                for i, l in enumerate(layers) if l > 0))

if len(sys.argv) > 2:
    Xb, yb, _ = resid_feats(sys.argv[2])
    name_b = Path(sys.argv[2]).name
    print(f"\n{name_b}: n={len(yb)}, {yb.mean():.1%} wrong")
    print(f"\nresidual-stream probe per layer, train {name_a} -> test {name_b} (AUROC)")
    print("  ".join(f"L{l}:{roc_auc_score(yb, clf().fit(Xa[:, i], ya).predict_proba(Xb[:, i])[:, 1]):.3f}"
                    for i, l in enumerate(layers) if l > 0))
