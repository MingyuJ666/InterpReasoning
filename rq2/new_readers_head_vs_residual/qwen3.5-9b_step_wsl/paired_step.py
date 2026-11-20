"""Paired bootstrap of AUROC differences between the probe_head_step curves, from the cached features.
Same folds, random-head draws and bootstrap resamples as probe_head_step.main. Prints point estimate and 95% CI of
top-K minus rand-K, top-K minus resid, resid minus rand-K at every progress point.
Usage (from gpt51_crv/): python -m experiments.paired_step out/aime_gpt-5.1_none"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import importlib, os
mod = importlib.import_module(os.environ.get("STEP_MOD", "experiments.probe_head_step"))
HEAD_DIM, FRACS, curve_point, length_feats = mod.HEAD_DIM, mod.FRACS, mod.curve_point, mod.length_feats
CACHE = getattr(mod, "CACHE", "head_step_feats.npz")

d = Path(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 20; n_rand, n_boot = 10, 1000
f = np.load(d / CACHE); heads, resid, y = f["heads"], f["resid"], f["y"]
lens, _ = length_feats(d)
labels = [f"{x:.1f}" for x in FRACS] + ["answer"]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
rng = np.random.default_rng(0)
boot = np.random.default_rng(1).integers(0, len(y), (n_boot, len(y)))


def boot_auc(S):  # S [draws, n] -> [B] AUROC averaged over draws, per resample
    yb = y[boot]; r = rankdata(S[:, boot], axis=-1); n1 = yb.sum(1)
    return (((r * yb).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * (yb.shape[1] - n1))).mean(0)


print(f"{d.name}: K={K}, n={len(y)}, paired 95% CI from {n_boot} bootstraps (same resamples for every curve)")
print(f"{'progress':>9s}  {'top - rand':>24s}  {'top - resid':>24s}  {'resid - rand':>24s}")
for p, lab in enumerate(labels):
    H = heads[p].reshape(len(y), -1, HEAD_DIM).astype(np.float32)
    S = curve_point(H, resid[p].astype(np.float32), lens[p], y, folds, K, n_rand, rng)
    a = {k: boot_auc(S[k]) for k in ["heads top-K", "heads rand-K", "resid"]}
    row = []
    for x, z in [("heads top-K", "heads rand-K"), ("heads top-K", "resid"), ("resid", "heads rand-K")]:
        dd = a[x] - a[z]; lo, hi = np.percentile(dd, [2.5, 97.5])
        row.append(f"{dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}")
    print(f"{lab:>9s}  " + "  ".join(f"{r:>24s}" for r in row), flush=True)
