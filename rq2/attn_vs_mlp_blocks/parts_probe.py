"""Where can "this answer is wrong" be read: in what attention wrote to the last token, or in what the MLPs wrote?

Input: parts_feats.npz from extract_parts.py (one or several dirs; several dirs = several solutions of the same problems).
The residual at layer L is embedding + sum of attention outputs + sum of MLP outputs of the layers below L, so the two sums
are the two halves of the residual probe's input. Probes (train_probe.clf, 5 folds of problems, seed 0, scores held out):
  resid       residual at --layer                         head20 / rand20   top-20 heads (ranked on training rows) / 20 random heads
  attn_sum    sum of attention outputs below --layer      mlp_sum           sum of MLP outputs below --layer
  attn_L<l> / mlp_L<l>   one block's output (same size, same layer)  -> curve over layers
  attn_best / mlp_best   the single layer picked on the training rows only
With several solutions per problem also: within-problem AUROC (score minus the problem's mean score, problems whose
solutions disagree) and problem-level AUROC (mean score vs "most solutions wrong").
Usage: python parts_probe.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out parts_probe_aime.json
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


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


Z = [np.load(Path(d) / "parts_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
A = np.concatenate([z["A"] for z in Z])              # [n, NL, d] float16
M = np.concatenate([z["M"] for z in Z])
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
y = np.concatenate([z["y"] for z in Z]).astype(int)
g = np.concatenate([z["ids"] for z in Z]).astype(int)
n, NL, NH, L = len(y), A.shape[1], XH.shape[1], args.layer
multi = len(Z) > 1


def csum(T):
    out = np.zeros((n, T.shape[2]), F32)
    for l in range(L):
        out += T[:, l].astype(F32)
    return out


FE = {"resid": XR, "attn_sum": csum(A), "mlp_sum": csum(M)}
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{' '.join(Path(d).name for d in args.dirs)}: {n} solutions of {len(ug)} problems, {y.mean():.3f} wrong, layer {L}, "
    f"{NL} layers, {NH} heads")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


S = {k: np.zeros(n) for k in list(FE) + ["head20", "rand20", "attn_best", "mlp_best"]}
CUR = {"attn": np.zeros((NL, n)), "mlp": np.zeros((NL, n))}
chosen = {"attn": [], "mlp": []}
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    for k, X in FE.items():
        S[k][te] = fs(X[tr], y[tr], X[te])

    def head(j):
        return roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32)))
    top = np.argsort(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(head)(j) for j in range(NH)))[::-1][:args.K]
    rnd = np.random.default_rng(args.seed + f).choice(NH, args.K, replace=False)
    for k, idx in (("head20", top), ("rand20", rnd)):
        hh = lambda r: XH[r][:, idx].astype(F32).reshape(len(r), -1)  # noqa: E731
        S[k][te] = fs(hh(tr), y[tr], hh(te))
    for c, T in (("attn", A), ("mlp", M)):
        def one(l):
            X = T[:, l].astype(F32)
            return roc_auc_score(y[b], fs(X[a], y[a], X[b])), fs(X[tr], y[tr], X[te])
        out = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(one)(l) for l in range(NL))
        for l in range(NL):
            CUR[c][l, te] = out[l][1]
        best = int(np.argmax([o[0] for o in out]))
        chosen[c].append(best)
        S[f"{c}_best"][te] = out[best][1]
    log(f"fold {f} done; layer picked on training rows: attn {chosen['attn'][-1]}, mlp {chosen['mlp'][-1]}")

rows = [np.where(g == u)[0] for u in ug]
mixed = np.array([0 < y[r].sum() < len(r) for r in rows])
rng = np.random.default_rng(0)
BG = rng.integers(0, len(ug), (args.boot, len(ug)))


def metrics(s, gi):
    """AUROC over the solutions of problems gi; with several solutions per problem also within-problem and problem-level."""
    idx = np.concatenate([rows[i] for i in gi])
    out = {"pooled": roc_auc_score(y[idx], s[idx])}
    if multi:
        mi = [i for i in gi if mixed[i]]
        yy = np.concatenate([y[rows[i]] for i in mi])
        cc = np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mi])
        out["within"] = roc_auc_score(yy, cc)
        out["problem"] = roc_auc_score(yg[gi], [s[rows[i]].mean() for i in gi])
    return out


def summary(a, b=None):
    full = metrics(S[a], np.arange(len(ug)))
    if b:
        fb = metrics(S[b], np.arange(len(ug)))
    bs = {k: [] for k in full}
    for gi in BG:
        if len(set(yg[gi])) < 2:
            continue
        m = metrics(S[a], gi)
        mb = metrics(S[b], gi) if b else None
        for k in full:
            bs[k].append(m[k] - (mb[k] if b else 0))
    return {k: [float(full[k] - (fb[k] if b else 0)), float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))]
            for k in full}


for l in range(NL):
    S[f"attn_L{l}"], S[f"mlp_L{l}"] = CUR["attn"][l], CUR["mlp"][l]
res = {"dirs": args.dirs, "n": int(n), "problems": int(len(ug)), "mixed_problems": int(mixed.sum()), "layer": L,
       "chosen_layers": chosen, "methods": {}, "diff": {}, "curve": {}}
for k in ("resid", "head20", "rand20", "attn_sum", "mlp_sum", "attn_best", "mlp_best"):
    res["methods"][k] = summary(k)
    log(f"{k:10s} " + "  ".join(f"{m} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for m, v in res["methods"][k].items()))
for a, b in (("attn_sum", "mlp_sum"), ("attn_best", "mlp_best"), ("head20", "mlp_best"), ("head20", "attn_best"),
             ("head20", "resid"), ("attn_sum", "resid"), ("mlp_sum", "resid"), ("head20", "rand20")):
    res["diff"][f"{a}-{b}"] = summary(a, b)
    log(f"diff {a} - {b}: " + "  ".join(f"{m} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for m, v in res["diff"][f"{a}-{b}"].items()))
full = np.arange(len(ug))
for c in ("attn", "mlp"):
    res["curve"][c] = [{k: float(v) for k, v in metrics(S[f"{c}_L{l}"], full).items()} for l in range(NL)]
for m in res["curve"]["attn"][0]:
    log(f"curve {m:7s} attn " + " ".join(f"{r[m]:.2f}" for r in res["curve"]["attn"]))
    log(f"curve {m:7s} mlp  " + " ".join(f"{r[m]:.2f}" for r in res["curve"]["mlp"]))
    d = np.array([ra[m] - rm[m] for ra, rm in zip(res["curve"]["attn"], res["curve"]["mlp"])])
    log(f"curve {m:7s} attn - mlp: mean {d.mean():+.3f}, attention higher in {(d > 0).sum()} of {NL} layers")
json.dump(res, open(args.out, "w"), indent=1)
log("PARTS_PROBE_DONE")
