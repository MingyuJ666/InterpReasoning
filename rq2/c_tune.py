"""Does the head-vs-residual gap survive tuning C? Each readout is run with C = 0.01 and with C picked inside the training
fold (3 inner folds grouped by problem, best mean inner AUROC). Labels and fold groups come from --raw / --group_key.
Head and neuron rankings are unchanged (fixed C, training rows only). 5 folds of problems, seed 0, scores held out.
Usage: python rq2/c_tune.py --dirs out/lexam_gpt-5.1_none --layer 36 --raw out/lexam_gpt-5.1_none/raw.jsonl --group_key dataset_id --out ct_lexam.json
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--group_key", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
GRID = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]
F32, t0 = np.float32, time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def clf(C=0.01):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def fs(Xtr, ytr, Xte, C=0.01):
    return clf(C).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


Z = [np.load(Path(d) / "neuron_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
NN = np.concatenate([z["N"] for z in Z])
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
ids = np.concatenate([z["ids"] for z in Z]).astype(int)
y_old = np.concatenate([z["y"] for z in Z]).astype(int)
raw = {r["id"]: r for r in map(json.loads, open(args.raw))}
y = np.array([int(not raw[int(i)]["correct"]) for i in ids])
g = np.unique([str(raw[int(i)][args.group_key]) for i in ids], return_inverse=True)[1] if args.group_key else ids.copy()
n, NL, NU = NN.shape
NH = XH.shape[1]
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{args.dirs}: {n} solutions of {len(ug)} problems, {y.mean():.3f} wrong, {int((y != y_old).sum())} labels differ from the feature file")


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


def tuned(Xtr, ytr, gtr, Xte):
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=args.seed).split(Xtr, ytr, gtr))
    r = Parallel(n_jobs=args.jobs)(delayed(lambda C, a, b: roc_auc_score(ytr[b], fs(Xtr[a], ytr[a], Xtr[b], C)))(C, a, b)
                                   for C in GRID for a, b in inner)
    m = np.array(r).reshape(len(GRID), 3).mean(1)
    C = GRID[int(np.argmax(m))]
    return fs(Xtr, ytr, Xte, C), C, m.tolist()


M = ["resid", "head20", "headrand20", "neuron2560"]
S = {f"{k}_{v}": np.zeros(n) for k in M for v in ("fixed", "tuned")}
picked = {k: [] for k in M}
inner_curve = {k: [] for k in M}
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    hs = Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(lambda j: roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32))))(j) for j in range(NH))
    top = np.argsort(hs)[::-1][:20]
    rnd = np.random.default_rng(args.seed + f).choice(NH, 20, replace=False)
    au = np.stack([col_auc(NN[tr, l].astype(F32), y[tr]) for l in range(NL)])
    sel = np.sort(np.argsort(np.abs(au - 0.5).ravel())[::-1][:2560])
    hh = lambda r, idx: XH[r][:, idx].astype(F32).reshape(len(r), -1)  # noqa: E731
    feats = {"resid": (XR[tr], XR[te]), "head20": (hh(tr, top), hh(te, top)), "headrand20": (hh(tr, rnd), hh(te, rnd)),
             "neuron2560": (take(tr, sel), take(te, sel))}
    for k, (A, B) in feats.items():
        S[f"{k}_fixed"][te] = fs(A, y[tr], B)
        S[f"{k}_tuned"][te], C, m = tuned(A, y[tr], g[tr], B)
        picked[k].append(C); inner_curve[k].append(m)
    log(f"fold {f} done; C picked " + " ".join(f"{k}={picked[k][-1]:g}" for k in M))

rows = [np.where(g == u)[0] for u in ug]
BG = np.random.default_rng(0).integers(0, len(ug), (args.boot, len(ug)))
BI = [np.concatenate([rows[i] for i in b]) for b in BG]


def stat(fn):
    v = [fn(i) for i in BI]
    return [float(fn(np.arange(n))), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


A = lambda k: (lambda i: roc_auc_score(y[i], S[k][i]))  # noqa: E731
D = lambda p, q: (lambda i: roc_auc_score(y[i], S[p][i]) - roc_auc_score(y[i], S[q][i]))  # noqa: E731
res = {"dirs": args.dirs, "n": int(n), "problems": int(len(ug)), "layer": args.layer, "grid": GRID, "picked_C": picked,
       "inner_auc": inner_curve, "auc": {k: stat(A(k)) for k in S}, "diff": {}}
for k in M:
    res["diff"][f"{k}: tuned - fixed"] = stat(D(f"{k}_tuned", f"{k}_fixed"))
for v in ("fixed", "tuned"):
    for k in ("head20", "headrand20", "neuron2560"):
        res["diff"][f"{k} - resid ({v})"] = stat(D(f"{k}_{v}", f"resid_{v}"))
    res["diff"][f"head20 - headrand20 ({v})"] = stat(D(f"head20_{v}", f"headrand20_{v}"))
json.dump(res, open(args.out, "w"), indent=1)
np.savez_compressed(args.out.replace(".json", ".scores.npz"), y=y, ids=ids, g=g, **S)
for k, v in res["auc"].items():
    log(f"{k:18s} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]")
for k, v in res["diff"].items():
    log(f"{k:32s} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
log("DONE")
