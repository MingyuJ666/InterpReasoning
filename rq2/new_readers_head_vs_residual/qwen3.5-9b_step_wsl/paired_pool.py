"""Pooled paired test over all pre-answer progress points (0.0-0.9), plus a regularization check for the residual.
Same folds, head/layer selection, classifier and bootstrap resamples as probe_head_step / paired_step.
For each bootstrap resample: mean over the 10 pre-answer points of AUROC(top-K) - AUROC(resid).
Residual check: refit the in-fold best layer with C in {0.001, 0.003, 0.03, 0.1} as well as the default 0.01,
and report the curve for the C that is best on the TEST data (hindsight, so optimistic for the residual).
Usage: STEP_MOD=experiments.probe_head_step_all896 python -m experiments.paired_pool out/aime_gpt-5.1_none 5"""
import sys, os, importlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
mod = importlib.import_module(os.environ.get("STEP_MOD", "experiments.probe_head_step"))
HEAD_DIM, FRACS, rank_on_half, fit_predict = mod.HEAD_DIM, mod.FRACS, mod.rank_on_half, mod.fit_predict
CACHE = getattr(mod, "CACHE", "head_step_feats.npz")
d = Path(sys.argv[1]); K = int(sys.argv[2]); n_boot = 1000
f = np.load(d / CACHE); heads, resid, y = f["heads"], f["resid"], f["y"]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
boot = np.random.default_rng(1).integers(0, len(y), (n_boot, len(y)))
CS = [0.001, 0.003, 0.01, 0.03, 0.1]

def boot_auc(s):
    yb = y[boot]; r = rankdata(s[boot], axis=-1); n1 = yb.sum(1)
    return ((r * yb).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * (yb.shape[1] - n1))

def fitC(C, Xtr, ytr, Xte):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]

print(f"{d.name} [{os.environ.get('STEP_MOD','probe_head_step').split('.')[-1]}]: K={K}, n={len(y)}", flush=True)
D_def, D_best = [], []
for p, fr in enumerate(FRACS):
    H = heads[p].reshape(len(y), -1, HEAD_DIM).astype(np.float32); R = resid[p].astype(np.float32)
    st = np.zeros(len(y)); sr = {C: np.zeros(len(y)) for C in CS}
    for tr, te in folds:
        Htr, Rtr = H[tr], R[tr]  # one copy per fold (indexing H[tr] inside the list made 896 copies)
        top = rank_on_half([Htr[:, j] for j in range(H.shape[1])], y[tr])[:K]
        bl = rank_on_half([Rtr[:, l] for l in range(R.shape[1])], y[tr])[0]
        del Htr
        st[te] = fit_predict(H[tr][:, top], y[tr], H[te][:, top])
        for C in CS:
            sr[C][te] = fitC(C, R[tr][:, bl], y[tr], R[te][:, bl])
    at = boot_auc(st); ar = {C: boot_auc(sr[C]) for C in CS}
    Cb = max(CS, key=lambda C: ar[C].mean())
    D_def.append(at - ar[0.01]); D_best.append(at - ar[Cb])
    print(f"  {fr:.1f}  top {at.mean():.3f}  resid(C=.01) {ar[0.01].mean():.3f}  resid(best C={Cb}) {ar[Cb].mean():.3f}"
          f"  | resid by C: " + " ".join(f"{ar[C].mean():.3f}" for C in CS), flush=True)
for name, D in [("vs resid C=0.01", D_def), ("vs resid hindsight-best C", D_best)]:
    D = np.array(D); m = D.mean(0); lo, hi = np.percentile(m, [2.5, 97.5])
    print(f"POOLED mean over 0.0-0.9, top-K {name}: {m.mean():+.3f} [{lo:+.3f},{hi:+.3f}]"
          f"{' *' if lo > 0 or hi < 0 else ''}   (points >0: {(D.mean(1) > 0).sum()}/{len(D)})", flush=True)
