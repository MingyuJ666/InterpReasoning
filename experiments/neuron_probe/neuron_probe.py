"""Neuron probe vs head probe. A neuron is one hidden unit of an MLP (one input coordinate of down_proj), read at the
last token. Built like the head probe: score every neuron on the training rows only, keep the best K, fit one probe on them.

Input: neuron_feats.npz from extract_neurons.py (one dir, or several dirs = several solutions of the same problems).
Probes (train_probe.clf, 5 folds of problems, seed 0, scores held out):
  resid                 residual at --layer
  head20 / headrand20   top-20 heads (ranked on training rows, as in the paper) / 20 random heads      (20 x 128 = 2560 inputs)
  neuron<K>             the K neurons with the best single-neuron AUROC on the training rows, K = 20, 128, 512, 2560
  neuronrand2560        2560 random neurons
  neuronlayer_best      all neurons of one layer, the layer picked on the training rows
Also: single-neuron AUROC distribution, and which layers the selected neurons come from.
With several solutions per problem also within-problem AUROC and problem-level AUROC .
Usage (repo root): python experiments/neuron_probe/neuron_probe.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out neu_aime.json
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
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()
F32 = np.float32
KS = (20, 128, 512, 2560)


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


Z = [np.load(Path(d) / "neuron_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
NN = np.concatenate([z["N"] for z in Z])             # [n, NL, neurons] float16
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
y = np.concatenate([z["y"] for z in Z]).astype(int)
g = np.concatenate([z["ids"] for z in Z]).astype(int)
n, NL, NU = NN.shape
NH = XH.shape[1]
multi = len(Z) > 1
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{' '.join(Path(d).name for d in args.dirs)}: {n} solutions of {len(ug)} problems, {y.mean():.3f} wrong, "
    f"{NL} layers x {NU} neurons = {NL * NU}, {NH} heads")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def col_auc(X, yy):
    """AUROC of every column used alone as a score (rank formula), for a [rows, cols] block."""
    r = np.argsort(np.argsort(X, axis=0), axis=0).astype(np.float64) + 1
    n1 = yy.sum()
    return (r[yy == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def neuron_auc(rows):
    out = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda l: col_auc(NN[rows, l].astype(F32), y[rows]))(l) for l in range(NL))
    return np.stack(out)                              # [NL, NU]


def take(rows, flat):
    """Activations of the neurons with flat indices `flat` (layer * NU + unit) for `rows`."""
    out = np.empty((len(rows), len(flat)), F32)
    for l in np.unique(flat // NU):
        m = flat // NU == l
        out[:, m] = NN[rows, l][:, flat[m] % NU]
    return out


names = ["resid", "head20", "headrand20"] + [f"neuron{k}" for k in KS] + ["neuronrand2560", "neuronlayer_best"]
S = {k: np.zeros(n) for k in names}
picked_layers, layer_pick, AUCte = {k: np.zeros(NL) for k in KS}, [], []
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    S["resid"][te] = fs(XR[tr], y[tr], XR[te])

    def head(j):
        return roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32)))
    top = np.argsort(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(head)(j) for j in range(NH)))[::-1][:args.K]
    rnd = np.random.default_rng(args.seed + f).choice(NH, args.K, replace=False)
    for k, idx in (("head20", top), ("headrand20", rnd)):
        hh = lambda r: XH[r][:, idx].astype(F32).reshape(len(r), -1)  # noqa: E731
        S[k][te] = fs(hh(tr), y[tr], hh(te))
    au = neuron_auc(tr)                               # ranking uses training rows only
    order = np.argsort(np.abs(au - 0.5).ravel())[::-1]
    for k in KS:
        sel = np.sort(order[:k])
        S[f"neuron{k}"][te] = fs(take(tr, sel), y[tr], take(te, sel))
        picked_layers[k] += np.bincount(sel // NU, minlength=NL)
    sel = np.sort(np.random.default_rng(args.seed + f).choice(NL * NU, 2560, replace=False))
    S["neuronrand2560"][te] = fs(take(tr, sel), y[tr], take(te, sel))

    def lay(l):
        X = NN[:, l].astype(F32)
        return roc_auc_score(y[b], fs(X[a], y[a], X[b]))
    inner = Parallel(n_jobs=min(args.jobs, 4), prefer="threads")(delayed(lay)(l) for l in range(NL))
    bl = int(np.argmax(inner))
    layer_pick.append(bl)
    X = NN[:, bl].astype(F32)
    S["neuronlayer_best"][te] = fs(X[tr], y[tr], X[te])
    AUCte.append(np.abs(neuron_auc(te) - 0.5) + 0.5)  # held-out single-neuron AUROC, direction free
    log(f"fold {f} done; best single neuron on training rows {np.abs(au - 0.5).max() + 0.5:.3f}; layer picked {bl}")

rows = [np.where(g == u)[0] for u in ug]
mixed = np.array([0 < y[r].sum() < len(r) for r in rows])
rng = np.random.default_rng(0)
BG = rng.integers(0, len(ug), (args.boot, len(ug)))


def metrics(s, gi):
    idx = np.concatenate([rows[i] for i in gi])
    out = {"pooled": roc_auc_score(y[idx], s[idx])}
    if multi:
        mi = [i for i in gi if mixed[i]]
        out["within"] = roc_auc_score(np.concatenate([y[rows[i]] for i in mi]), np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mi]))
        out["problem"] = roc_auc_score(yg[gi], [s[rows[i]].mean() for i in gi])
    return out


def summary(a, b=None):
    full, fb = metrics(S[a], np.arange(len(ug))), (metrics(S[b], np.arange(len(ug))) if b else None)
    bs = {k: [] for k in full}
    for gi in BG:
        if len(set(yg[gi])) < 2:
            continue
        m_, mb = metrics(S[a], gi), (metrics(S[b], gi) if b else None)
        for k in full:
            bs[k].append(m_[k] - (mb[k] if b else 0))
    return {k: [float(full[k] - (fb[k] if b else 0)), float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] for k in full}


res = {"dirs": args.dirs, "n": int(n), "problems": int(len(ug)), "layer": args.layer, "neurons": int(NL * NU), "methods": {}, "diff": {},
       "layer_picked": layer_pick, "picked_layers": {str(k): (v / 5).tolist() for k, v in picked_layers.items()}}
for k in names:
    res["methods"][k] = summary(k)
    log(f"{k:16s} " + "  ".join(f"{m_} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for m_, v in res["methods"][k].items()))
for a, b in [(f"neuron{k}", "head20") for k in KS] + [("neuronlayer_best", "head20"), ("neuron2560", "neuronrand2560"), ("head20", "headrand20"),
                                                     ("neuron2560", "resid"), ("head20", "resid")]:
    res["diff"][f"{a}-{b}"] = summary(a, b)
    log(f"diff {a} - {b}: " + "  ".join(f"{m_} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for m_, v in res["diff"][f"{a}-{b}"].items()))
A = np.mean(AUCte, 0)                                 # [NL, NU] held-out single-neuron AUROC
res["single_neuron"] = {"max": float(A.max()), "p99.9": float(np.percentile(A, 99.9)), "p99": float(np.percentile(A, 99)),
                        "median": float(np.median(A)), "share_above_0.6": float((A > 0.6).mean()), "share_above_0.7": float((A > 0.7).mean()),
                        "best_per_layer": A.max(1).tolist()}
log("single neuron, held-out AUROC: max %.3f, top 0.1%% %.3f, top 1%% %.3f, median %.3f; share above 0.6: %.4f, above 0.7: %.5f"
    % (A.max(), np.percentile(A, 99.9), np.percentile(A, 99), np.median(A), (A > 0.6).mean(), (A > 0.7).mean()))
log("best neuron per layer " + " ".join(f"{v:.2f}" for v in A.max(1)))
for k in (20, 2560):
    log(f"layers of the {k} selected neurons (mean count per fold) " + " ".join(f"{v / 5:.0f}" for v in picked_layers[k]))
json.dump(res, open(args.out, "w"), indent=1)
log("NEURON_PROBE_DONE")
