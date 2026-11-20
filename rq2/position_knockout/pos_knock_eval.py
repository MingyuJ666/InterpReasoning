"""Probes on the features of pos_knock.py. 5 folds of problems, seed 0, every score held out.
Per condition:
  reselect   20 heads ranked on that condition's training rows, probe trained on that condition   (main readout)
  refit      the clean run's 20 heads, probe retrained on that condition
  transfer   the clean run's 20 heads and the clean run's probe, scored on that condition's test rows
  resid      residual probe at --layer, trained on that condition
Metrics: pooled AUROC and within-problem AUROC (score minus the problem's mean), bootstrap over problems, differences to clean.
Also writes <out>.compact.npz: the heads any fold selected, per condition (float16), enough to refit every probe.
Usage: python pos_knock_eval.py --code . --dirs out/aime_dsv4s1_none ... --layer 32 --out pk_aime5.json
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()
F32 = np.float32


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


M = [np.load(Path(d) / "pk" / "meta.npz") for d in args.dirs]
conds = [str(c) for c in M[0]["conds"]]
ri = [int(x) for x in M[0]["rl"]].index(args.layer)
y = np.concatenate([m["y"] for m in M]).astype(int)
g = np.concatenate([m["ids"] for m in M]).astype(int)
XRall = np.concatenate([m["XR"][:, :, ri] for m in M]).astype(F32)         # [n, conds, d]
n = len(y)
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{n} solutions of {len(ug)} problems, {y.mean():.1%} wrong, conditions {conds}; skipped {sum(len(m['skipped']) for m in M)}; "
    f"median tokens {int(np.median(np.concatenate([m['T'] for m in M])))}, median question tokens {int(np.median(np.concatenate([m['nq'] for m in M])))}")
folds = []
for trg, teg in StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    folds.append((tr, te, tr[ia], tr[ib]))


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def load(c):
    return np.concatenate([np.load(Path(d) / "pk" / f"{c}.npy") for d in args.dirs])


def flat(X, rows, idx):
    return X[rows][:, idx].astype(F32).reshape(len(rows), -1)


S, sel, keep, clean_fit = {}, {}, {}, []
for ci, c in enumerate(conds):
    X = load(c)
    NH = X.shape[1]
    HPL = NH // 36
    S[f"reselect|{c}"], S[f"refit|{c}"], S[f"transfer|{c}"], S[f"resid|{c}"] = (np.zeros(n) for _ in range(4))
    sel[c] = []
    for f, (tr, te, a, b) in enumerate(folds):
        hs = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda j: roc_auc_score(y[b], fs(X[a, j].astype(F32), y[a], X[b, j].astype(F32))))(j) for j in range(NH))
        top = np.argsort(hs)[::-1][:args.K]
        sel[c].append(top.tolist())
        m = clf().fit(flat(X, tr, top), y[tr])
        S[f"reselect|{c}"][te] = m.predict_proba(flat(X, te, top))[:, 1]
        if c == "clean":
            clean_fit.append((top, m))
        ctop, cm = clean_fit[f]
        S[f"refit|{c}"][te] = fs(flat(X, tr, ctop), y[tr], flat(X, te, ctop))
        S[f"transfer|{c}"][te] = cm.predict_proba(flat(X, te, ctop))[:, 1]
        S[f"resid|{c}"][te] = fs(XRall[tr, ci], y[tr], XRall[te, ci])
    u = np.unique(np.concatenate(sel[c] + sel["clean"]))
    keep[c] = (u, X[:, u].copy())
    log(f"{c}: probes done; mean layer of the reselected heads {np.mean(np.concatenate(sel[c]) // HPL):.1f}")
    del X

np.savez(Path(args.out).with_suffix(".scores.npz"), ids=g, y=y, **{k.replace("|", "__").replace("@", "_at_"): v for k, v in S.items()})
np.savez(Path(args.out).with_suffix(".compact.npz"), ids=g, y=y, **{f"heads__{c.replace('@', '_at_')}": v[0] for c, v in keep.items()},
         **{f"X__{c.replace('@', '_at_')}": v[1] for c, v in keep.items()})
rows = [np.where(g == u)[0] for u in ug]
mixed = np.array([0 < y[r].sum() < len(r) for r in rows])
BG = [gi for gi in np.random.default_rng(0).integers(0, len(ug), (args.boot, len(ug))) if len(set(yg[gi])) == 2]


def metrics(s, gi):
    idx = np.concatenate([rows[i] for i in gi])
    mi = [i for i in gi if mixed[i]]
    return np.array([roc_auc_score(y[idx], s[idx]),
                     roc_auc_score(np.concatenate([y[rows[i]] for i in mi]), np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mi]))])


al = np.arange(len(ug))
full = {k: metrics(v, al) for k, v in S.items()}
bs = {k: np.array([metrics(v, gi) for gi in BG]) for k, v in S.items()}
log(f"bootstrap done; {int(mixed.sum())} problems have both right and wrong solutions")


def ci(v, b):
    return [[float(v[i]), float(np.percentile(b[:, i], 2.5)), float(np.percentile(b[:, i], 97.5))] for i in range(2)]


res = {"dirs": args.dirs, "n": int(n), "problems": int(len(ug)), "mixed_problems": int(mixed.sum()), "layer": args.layer, "conds": conds,
       "auroc": {}, "minus_clean": {}, "minus_ctrl": {}, "selected_heads": sel}
for k in S:
    r, c = k.split("|")
    res["auroc"][k] = ci(full[k], bs[k])
    line = f"{k:22s} pooled {full[k][0]:.3f}  within {full[k][1]:.3f}"
    for ref, key in ((f"reselect|clean" if r != "resid" else "resid|clean", "minus_clean"), (f"{r}|ctrl@0", "minus_ctrl")):
        if k != ref:
            res[key][k] = ci(full[k] - full[ref], bs[k] - bs[ref])
            d_ = res[key][k]
            line += f" | {key} pooled {d_[0][0]:+.3f} [{d_[0][1]:+.3f},{d_[0][2]:+.3f}] within {d_[1][0]:+.3f} [{d_[1][1]:+.3f},{d_[1][2]:+.3f}]"
    log(line)
p, q = "reselect|lastNoS@18", "reselect|noQ@18"
res["lastNoS18_minus_noQ18"] = ci(full[p] - full[q], bs[p] - bs[q])
log(f"{p} - {q}: within {res['lastNoS18_minus_noQ18'][1]}")
json.dump(res, open(args.out, "w"), indent=1)
log("PK_EVAL_DONE")
