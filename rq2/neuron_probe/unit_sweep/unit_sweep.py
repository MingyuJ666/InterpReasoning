"""How many units does each inside readout need? Sweep the number of heads and the number of neurons, next to the residual.

Input: neuron_feats.npz (extract_neurons.py). 5 folds of problems, seed 0, every score held out; heads and neurons are
ranked on the training rows only (heads: a probe per head on half of the training rows scored on the other half, as in
the head probe; neurons: single-neuron AUROC), then the best K go into one train_probe.clf.
Usage: python unit_sweep.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out sweep_aime.json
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
ap.add_argument("--head_k", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100])
ap.add_argument("--neuron_k", type=int, nargs="+", default=[20, 128, 512, 2560, 5120, 10240, 20480])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()
F32 = np.float32


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


Z = [np.load(Path(d) / "neuron_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
NN = np.concatenate([z["N"] for z in Z])
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
y = np.concatenate([z["y"] for z in Z]).astype(int)
g = np.concatenate([z["ids"] for z in Z]).astype(int)
n, NL, NU = NN.shape
NH, HD = XH.shape[1], XH.shape[2]
multi = len(Z) > 1
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{' '.join(Path(d).name for d in args.dirs)}: {n} solutions of {len(ug)} problems, {NL * NU} neurons, {NH} heads x {HD}")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def col_auc(X, yy):
    r = np.argsort(np.argsort(X, axis=0), axis=0).astype(np.float64) + 1
    n1 = yy.sum()
    return (r[yy == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def take(rows, flat):
    out = np.empty((len(rows), len(flat)), F32)
    for l in np.unique(flat // NU):
        m = flat // NU == l
        out[:, m] = NN[rows, l][:, flat[m] % NU]
    return out


names = ["resid"] + [f"head{k}" for k in args.head_k] + [f"neuron{k}" for k in args.neuron_k]
S = {k: np.zeros(n) for k in names}
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    S["resid"][te] = fs(XR[tr], y[tr], XR[te])
    hs = Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(lambda j: roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32))))(j) for j in range(NH))
    ho = np.argsort(hs)[::-1]
    for k in args.head_k:
        hh = lambda r: XH[r][:, ho[:k]].astype(F32).reshape(len(r), -1)  # noqa: E731
        S[f"head{k}"][te] = fs(hh(tr), y[tr], hh(te))
    au = np.stack(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda l: col_auc(NN[tr, l].astype(F32), y[tr]))(l) for l in range(NL)))
    order = np.argsort(np.abs(au - 0.5).ravel())[::-1]
    for k in args.neuron_k:
        sel = np.sort(order[:k])
        S[f"neuron{k}"][te] = fs(take(tr, sel), y[tr], take(te, sel))
    log(f"fold {f} done")

rows = [np.where(g == u)[0] for u in ug]
mixed = np.array([0 < y[r].sum() < len(r) for r in rows])
BG = np.random.default_rng(0).integers(0, len(ug), (args.boot, len(ug)))


def metrics(s, gi):
    idx = np.concatenate([rows[i] for i in gi])
    out = {"pooled": roc_auc_score(y[idx], s[idx])}
    if multi:
        mi = [i for i in gi if mixed[i]]
        out["within"] = roc_auc_score(np.concatenate([y[rows[i]] for i in mi]), np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mi]))
    return out


def summary(a, b=None):
    al = np.arange(len(ug))
    full, fb = metrics(S[a], al), (metrics(S[b], al) if b else None)
    bs = {k: [] for k in full}
    for gi in BG:
        if len(set(yg[gi])) < 2:
            continue
        m_, mb = metrics(S[a], gi), (metrics(S[b], gi) if b else None)
        for k in full:
            bs[k].append(m_[k] - (mb[k] if b else 0))
    return {k: [float(full[k] - (fb[k] if b else 0)), float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] for k in full}


res = {"dirs": args.dirs, "n": int(n), "layer": args.layer, "inputs": {"resid": int(XR.shape[1])}, "methods": {}, "minus_head20": {}, "minus_resid": {}}
for k in names:
    res["methods"][k] = summary(k)
    res["inputs"][k] = int(k[4:]) * HD if k.startswith("head") else int(k[6:]) if k.startswith("neuron") else int(XR.shape[1])
    line = f"{k:12s} inputs {res['inputs'][k]:6d}  " + "  ".join(f"{m_} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for m_, v in res["methods"][k].items())
    for ref, key in (("head20", "minus_head20"), ("resid", "minus_resid")):
        if k != ref:
            d = summary(k, ref)
            res[key][k] = d
            line += f" | vs {ref} " + " ".join(f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for v in d.values())
    log(line)
json.dump(res, open(args.out, "w"), indent=1)
log("SWEEP_DONE")
