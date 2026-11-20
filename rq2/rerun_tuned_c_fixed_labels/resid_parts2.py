"""Can the residual stream be cleaned up to match or beat the head probe? One reader, one dataset, one solution per problem.

All probes are train_probe.clf, 5 folds of problems (seed 0), every score held out; every transform (PCA, ICA, rankings)
is fit on the training fold only. Compared on the same folds:
  resid          : residual at the dataset's Table-1 layer (4096 dims)                      <- reference
  head20         : top-20 heads ranked on training rows (20 x 128 dims)
  rand20         : 20 random heads
  resid_all      : residual of all stored layers concatenated (is the head edge just "several layers"?)
  resid+head20   : both together (do heads add anything the residual lacks?)
  pcaK           : first K principal components (K = 16, 64, 256): drop low-variance directions
  pca256_sup20   : the 20 of 256 principal components with the best single-component AUROC on training rows
  ica256_sup20   : same with 256 FastICA components (non-Gaussian basis instead of variance basis)
  ica256_kurt20  : the 20 ICA components with the largest |excess kurtosis| (no labels used to choose)
  ica256_gauss20 : the 20 ICA components with the smallest |excess kurtosis| (control)
Also: Spearman correlation between a component's |kurtosis| and how far its own AUROC is from 0.5.
Usage: python resid_parts.py --code <reader code> --feat gpt/aime_gpt-5.1_none.npz --layer 32 --out parts_aime.json
"""
import argparse
import json
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import kurtosis, spearmanr
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--feat", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=16)
ap.add_argument("--boot", type=int, default=5000)
ap.add_argument("--raw", default=None, help="raw.jsonl with the current labels (correct) and, optionally, the group key")
ap.add_argument("--group_key", default=None)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


z = np.load(args.feat)
layers = [int(l) for l in z["layers"]]
XA = z["XR"].astype(np.float32)                     # [n, layers, d]
X = XA[:, layers.index(args.layer)]
XH = z["XH"]                                        # [n, heads, 128] float16
y = z["y"].astype(int)
g = np.arange(len(y))
if args.raw:
    import json as _json
    _raw = {r["id"]: r for r in map(_json.loads, open(args.raw))}
    _ids = z["ids"].astype(int)
    _y = np.array([int(not _raw[int(i)]["correct"]) for i in _ids])
    print(f"labels replaced from {args.raw}: {int((_y != y).sum())} differ", flush=True)
    y = _y
    if args.group_key:
        g = np.unique([str(_raw[int(i)][args.group_key]) for i in _ids], return_inverse=True)[1]
n, NH = len(y), XH.shape[1]
log(f"{args.feat}: {n} solutions, {y.mean():.3f} wrong, layer {args.layer}, {NH} heads")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def single_auc(F, yy):
    """AUROC of each column used alone as a score, folded to >= 0.5 (direction is free)."""
    a = np.array([roc_auc_score(yy, F[:, j]) for j in range(F.shape[1])])
    return np.abs(a - 0.5) + 0.5


def rank_heads(tr):
    a, b = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[a], tr[b]

    def one(j):
        return roc_auc_score(y[b], fs(XH[a, j].astype(np.float32), y[a], XH[b, j].astype(np.float32)))
    return np.argsort(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(one)(j) for j in range(NH)))[::-1][:args.K]


S, corr = {}, []
for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(y, y, g)):
    def put(name, v):
        S.setdefault(name, np.zeros(n))[te] = v
    put("resid", fs(X[tr], y[tr], X[te]))
    top = rank_heads(tr)
    hh = lambda idx, r: XH[r][:, idx].astype(np.float32).reshape(len(r), -1)  # noqa: E731
    put("head20", fs(hh(top, tr), y[tr], hh(top, te)))
    rnd = np.random.default_rng(args.seed + f).choice(NH, args.K, replace=False)
    put("rand20", fs(hh(rnd, tr), y[tr], hh(rnd, te)))
    put("resid_all", fs(XA[tr].reshape(len(tr), -1), y[tr], XA[te].reshape(len(te), -1)))
    put("resid+head20", fs(np.hstack([X[tr], hh(top, tr)]), y[tr], np.hstack([X[te], hh(top, te)])))
    sc = StandardScaler().fit(X[tr])
    Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
    NC = min(256, len(tr) - 1)
    pca = PCA(NC, random_state=0).fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
    for k in (16, 64, 256):
        put(f"pca{k}", fs(Ptr[:, :min(k, NC)], y[tr], Pte[:, :min(k, NC)]))
    sel = np.argsort(single_auc(Ptr, y[tr]))[::-1][:args.K]
    put("pca256_sup20", fs(Ptr[:, sel], y[tr], Pte[:, sel]))
    ica = FastICA(NC, whiten="unit-variance", max_iter=1000, tol=1e-3, random_state=0).fit(Ptr)  # rotation of the 256 PCs
    Itr, Ite = ica.transform(Ptr), ica.transform(Pte)
    sel = np.argsort(single_auc(Itr, y[tr]))[::-1][:args.K]
    put("ica256_sup20", fs(Itr[:, sel], y[tr], Ite[:, sel]))
    ku = np.abs(kurtosis(Itr, axis=0))
    put("ica256_kurt20", fs(Itr[:, np.argsort(ku)[::-1][:args.K]], y[tr], Ite[:, np.argsort(ku)[::-1][:args.K]]))
    put("ica256_gauss20", fs(Itr[:, np.argsort(ku)[:args.K]], y[tr], Ite[:, np.argsort(ku)[:args.K]]))
    corr.append((float(spearmanr(ku, single_auc(Ite, y[te])).correlation),
                 float(spearmanr(np.abs(kurtosis(Ptr, axis=0)), single_auc(Pte, y[te])).correlation),
                 float(np.median(ku)), float(np.median(np.abs(kurtosis(Ptr, axis=0))))))
    log(f"fold {f} done; ICA iterations {ica.n_iter_}")

rng = np.random.default_rng(0)
B = rng.integers(0, n, (args.boot, n))
B = [b for b in B if 0 < y[b].sum() < n]


def boot(a, b=None):
    v = [roc_auc_score(y[i], S[a][i]) - (roc_auc_score(y[i], S[b][i]) if b else 0) for i in B[:2000]]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


res = {"feat": args.feat, "n": int(n), "layer": args.layer, "methods": {},
       "kurtosis_vs_signal_spearman": {"ica": float(np.mean([c[0] for c in corr])), "pca": float(np.mean([c[1] for c in corr])),
                                       "median_abs_kurtosis_ica": float(np.mean([c[2] for c in corr])),
                                       "median_abs_kurtosis_pca": float(np.mean([c[3] for c in corr]))}}
for k in S:
    a = float(roc_auc_score(y, S[k]))
    d = {"auroc": a, "ci": boot(k)}
    line = f"{k:15s} AUROC {a:.3f} [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]"
    for ref in ("resid", "head20"):
        if k != ref:
            c = boot(k, ref)
            d[f"minus_{ref}"] = [a - float(roc_auc_score(y, S[ref])), *c]
            line += f"  vs {ref} {d[f'minus_{ref}'][0]:+.3f} [{c[0]:+.3f},{c[1]:+.3f}]"
    res["methods"][k] = d
    log(line)
log("kurtosis vs signal (Spearman, mean of folds): ICA %.3f, PCA %.3f; median |kurtosis| ICA %.2f, PCA %.2f"
    % tuple(res["kurtosis_vs_signal_spearman"].values()))
json.dump(res, open(args.out, "w"), indent=1)
log("PARTS_DONE")
