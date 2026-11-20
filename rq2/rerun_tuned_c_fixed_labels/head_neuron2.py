"""Do the head probe and the neuron probe read the same signal, and which side depends on the other?

Input: neuron_feats.npz (extract_neurons.py). 5 folds of problems, seed 0, every score held out; heads and neurons are
ranked on the training rows only (as in unit_sweep.py); every regression map is fit on training rows only.
  head20 / neuron512 / neuron2560           the probes of the paper (20 heads = 2560 inputs)
  head20b / neuron2560b                     heads ranked 21-40 / neurons ranked 2561-5120 (reference for score agreement)
  head20+neuron2560, head20+neuron512       both together
  Y|X                                       probe on Y after the part of Y that ridge regression predicts from X is removed
                                            (cross-fitted inside the training rows; test rows use the map fit on all training rows)
                                            X also = 20 random heads / 2560 random neurons as controls
Also: within-class Spearman correlation of held-out scores, held-out R2 of the regressions, layers of the selected units.
Usage: python head_neuron.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out hn_aime.json
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=6)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--raw", default=None, help="raw.jsonl with the current labels (correct) and, optionally, the group key")
ap.add_argument("--group_key", default=None)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()
F32 = np.float32
ALPHAS = np.logspace(0, 5, 6)


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


Z = [np.load(Path(d) / "neuron_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
NN = np.concatenate([z["N"] for z in Z])
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
y = np.concatenate([z["y"] for z in Z]).astype(int)
g = np.concatenate([z["ids"] for z in Z]).astype(int)
if args.raw:
    import json as _json
    _raw = {r["id"]: r for r in map(_json.loads, open(args.raw))}
    _ids = g.copy()
    _y = np.array([int(not _raw[int(i)]["correct"]) for i in _ids])
    print(f"labels replaced from {args.raw}: {int((_y != y).sum())} differ", flush=True)
    y = _y
    if args.group_key:
        g = np.unique([str(_raw[int(i)][args.group_key]) for i in _ids], return_inverse=True)[1]
n, NL, NU = NN.shape
NH, HD = XH.shape[1], XH.shape[2]
HPL = NH // NL                                       # heads per layer
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{' '.join(Path(d).name for d in args.dirs)}: {n} solutions of {len(ug)} problems, {NL * NU} neurons, {NH} heads x {HD}")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def col_auc(X, yy):
    r = np.argsort(np.argsort(X, axis=0), axis=0).astype(np.float64) + 1
    n1 = yy.sum()
    return (r[yy == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def neu(rows, flat):
    out = np.empty((len(rows), len(flat)), F32)
    for l in np.unique(flat // NU):
        m = flat // NU == l
        out[:, m] = NN[rows, l][:, flat[m] % NU]
    return out


def hed(rows, idx):
    return XH[rows][:, idx].astype(F32).reshape(len(rows), -1)


def remove(Ytr, Yte, Xtr, Xte, gtr):
    """Residual of Y after ridge regression on X. Training rows are cross-fitted (5 folds of problems), test rows use the
    map fit on all training rows. Returns residuals and the held-out R2 on the test rows (all outputs pooled)."""
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-6
    my, sy = Ytr.mean(0), Ytr.std(0) + 1e-6
    A, At = ((Xtr - mx) / sx).astype(np.float64), ((Xte - mx) / sx).astype(np.float64)
    B, Bt = ((Ytr - my) / sy).astype(np.float64), ((Yte - my) / sy).astype(np.float64)
    m = RidgeCV(alphas=ALPHAS).fit(A, B)
    al = float(m.alpha_)
    Rtr = np.empty_like(B)
    for a_, b_ in GroupKFold(5).split(A, groups=gtr):
        Rtr[b_] = B[b_] - RidgeCV(alphas=[al]).fit(A[a_], B[a_]).predict(A[b_])
    Rte = Bt - m.predict(At)
    return Rtr.astype(F32), Rte.astype(F32), float(1 - (Rte ** 2).sum() / (Bt ** 2).sum()), al


names = ["resid", "head20", "head20b", "headrand20", "neuron512", "neuron2560", "neuron2560b", "neuronrand2560",
         "head20+neuron2560", "head20+neuron512",
         "neuron2560|head20", "neuron2560|headrand20", "neuron512|head20", "neuron512|headrand20",
         "head20|neuron2560", "head20|neuronrand2560", "head20|neuron512"]
S = {k: np.zeros(n) for k in names}
R2 = {k: [] for k in names if "|" in k}
AL = {k: [] for k in names if "|" in k}
Lh, Ln512, Ln2560 = np.zeros(NL), np.zeros(NL), np.zeros(NL)
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    S["resid"][te] = fs(XR[tr], y[tr], XR[te])
    hs = Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(lambda j: roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32))))(j) for j in range(NH))
    ho = np.argsort(hs)[::-1]
    au = np.stack(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda l: col_auc(NN[tr, l].astype(F32), y[tr]))(l) for l in range(NL)))
    no = np.argsort(np.abs(au - 0.5).ravel())[::-1]
    rng = np.random.default_rng(args.seed + f)
    hsel = {"head20": ho[:args.K], "head20b": ho[args.K:2 * args.K], "headrand20": rng.choice(NH, args.K, replace=False)}
    nsel = {"neuron512": np.sort(no[:512]), "neuron2560": np.sort(no[:2560]), "neuron2560b": np.sort(no[2560:5120]),
            "neuronrand2560": np.sort(rng.choice(NL * NU, 2560, replace=False))}
    F = {k: (hed(tr, v), hed(te, v)) for k, v in hsel.items()}
    F.update({k: (neu(tr, v), neu(te, v)) for k, v in nsel.items()})
    for k, (a_, b_) in F.items():
        S[k][te] = fs(a_, y[tr], b_)
    for k in ("head20+neuron2560", "head20+neuron512"):
        p, q = k.split("+")
        S[k][te] = fs(np.hstack([F[p][0], F[q][0]]), y[tr], np.hstack([F[p][1], F[q][1]]))
    for k in R2:
        p, q = k.split("|")
        Rtr, Rte, r2, al = remove(F[p][0], F[p][1], F[q][0], F[q][1], g[tr])
        S[k][te] = fs(Rtr, y[tr], Rte)
        R2[k].append(r2)
        AL[k].append(al)
    Lh += np.bincount(hsel["head20"] // HPL, minlength=NL)
    Ln512 += np.bincount(nsel["neuron512"] // NU, minlength=NL)
    Ln2560 += np.bincount(nsel["neuron2560"] // NU, minlength=NL)
    log(f"fold {f} done; held-out R2 " + "  ".join(f"{k} {v[-1]:.2f}" for k, v in R2.items()))

np.savez(Path(args.out).with_suffix(".scores.npz"), ids=g, y=y, **{k.replace("|", "_given_").replace("+", "_plus_"): v for k, v in S.items()})
rows = [np.where(g == u)[0] for u in ug]
BG = np.random.default_rng(0).integers(0, len(ug), (args.boot, len(ug)))
BG = [gi for gi in BG if len(set(yg[gi])) == 2]


def auc(s, gi):
    idx = np.concatenate([rows[i] for i in gi])
    return roc_auc_score(y[idx], s[idx])


def summary(fn):
    v = fn(np.arange(len(ug)))
    bs = [fn(gi) for gi in BG]
    return [float(v), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def wcorr(p, q, gi):
    """Spearman correlation of two scores inside each class, averaged over the two classes."""
    idx = np.concatenate([rows[i] for i in gi])
    return float(np.mean([spearmanr(S[p][idx][y[idx] == c], S[q][idx][y[idx] == c]).correlation for c in (0, 1)]))


res = {"dirs": args.dirs, "n": int(n), "layer": args.layer, "auroc": {}, "diff": {}, "removed": {}, "corr": {},
       "r2": {k: float(np.mean(v)) for k, v in R2.items()}, "alpha": AL,
       "layers": {"head20": (Lh / 5).tolist(), "neuron512": (Ln512 / 5).tolist(), "neuron2560": (Ln2560 / 5).tolist()}}
for k in names:
    res["auroc"][k] = summary(lambda gi, k=k: auc(S[k], gi))
    log(f"{k:24s} AUROC {res['auroc'][k][0]:.3f} [{res['auroc'][k][1]:.3f},{res['auroc'][k][2]:.3f}]"
        + (f"   held-out R2 {res['r2'][k]:.2f}" if k in R2 else ""))
for p, q in (("head20+neuron2560", "head20"), ("head20+neuron2560", "neuron2560"), ("head20+neuron512", "head20"),
             ("head20+neuron512", "neuron512"), ("neuron2560", "head20"), ("head20", "resid"),
             ("neuron2560|head20", "neuron2560|headrand20"), ("head20|neuron2560", "head20|neuronrand2560")):
    res["diff"][f"{p} - {q}"] = summary(lambda gi, p=p, q=q: auc(S[p], gi) - auc(S[q], gi))
    d = res["diff"][f"{p} - {q}"]
    log(f"diff {p} - {q}: {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
for k in R2:                                         # share of the above-chance signal that is removed
    p = k.split("|")[0]
    res["removed"][k] = summary(lambda gi, k=k, p=p: (auc(S[p], gi) - auc(S[k], gi)) / max(auc(S[p], gi) - 0.5, 1e-6))
    d = res["removed"][k]
    log(f"removed {k:24s} {d[0]:.2f} [{d[1]:.2f},{d[2]:.2f}]")
for p, q in (("head20", "neuron2560"), ("head20", "neuron512"), ("head20", "head20b"), ("neuron2560", "neuron2560b"),
             ("head20", "headrand20"), ("neuron2560", "neuronrand2560"), ("head20", "resid"), ("neuron2560", "resid")):
    res["corr"][f"{p} ~ {q}"] = summary(lambda gi, p=p, q=q: wcorr(p, q, gi))
    d = res["corr"][f"{p} ~ {q}"]
    log(f"within-class Spearman {p} ~ {q}: {d[0]:.2f} [{d[1]:.2f},{d[2]:.2f}]")
for k, v in res["layers"].items():
    c = np.array(v)
    log(f"layers {k:10s} mean layer {(c * np.arange(NL)).sum() / c.sum():.1f}; per layer " + " ".join(f"{x:.0f}" for x in c))
json.dump(res, open(args.out, "w"), indent=1)
log("HEAD_NEURON_DONE")
