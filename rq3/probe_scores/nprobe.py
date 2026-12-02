"""Out-of-fold neuron-probe scores for the RQ3 replay (DeepSeek, five solutions per problem).

Same outer protocol as the head-probe scores it replaces (glm_gen/q35_ds_probe.py, redo_replay.py answer point):
five folds of problems, StratifiedKFold(seed 0) on the problem-level majority label, probe = StandardScaler +
LogisticRegression(C=0.01, balanced), i.e. train_probe.clf. Neurons are ranked on the training rows only by
|single-neuron AUROC - 0.5| (the paper's neuron probe), and the top N are concatenated.

  S_n<N>   fixed N
  S_nsel   N picked inside each outer training fold by an inner five-fold search over --grid (the Table 1 protocol)

Input, one file per sample of the same problems:
  --fmt npz : neuron_feats npz with N [n, layers, units], y, ids            (Qwen3-8B, local backup)
  --fmt npy : <name>.npy memmap [n, layers, units] + <name>_meta.json        (Qwen3.5-9B, Colab cache)
Output <out>.scores.npz (rows sample-major, problems in id order: row k*NPB+i), <out>.json, optional <out>.top.npz.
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
ap.add_argument("--fmt", choices=["npz", "npy"], required=True); ap.add_argument("--files", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=6)
ap.add_argument("--fixed", default="1,5,20,50,128,512,2560,5120"); ap.add_argument("--grid", default="20,128,512,2560,5120")
ap.add_argument("--save_top", type=int, default=0); ap.add_argument("--no_inner", action="store_true")
args = ap.parse_args()
FIXED = [int(x) for x in args.fixed.split(",")]; GRID = [int(x) for x in args.grid.split(",")]
ALLN = sorted(set(FIXED) | set(GRID)); F32 = np.float32; t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))


parts, ys, ids0 = [], [], None
for f in args.files:
    if args.fmt == "npz":
        z = np.load(f); N, y_, i_ = z["N"], z["y"].astype(int), np.asarray(z["ids"])
    else:
        N = np.load(f, mmap_mode="r"); m = json.load(open(f[:-4] + "_meta.json")); y_, i_ = np.array(m["y"], int), np.array(m["ids"])
    o = np.argsort(i_, kind="stable")
    if ids0 is None:
        ids0 = i_[o]
    assert np.array_equal(i_[o], ids0), f"{f}: problem ids differ between samples"
    parts.append(np.ascontiguousarray(N[o])); ys.append(y_[o])
    log(f"loaded {Path(f).name}: {parts[-1].shape}")
NN = np.concatenate(parts); del parts
y = np.concatenate(ys); NS, NPB = len(ys), len(ids0); g = np.tile(ids0, NS)
n, NL, NU = NN.shape
ug = np.unique(g); yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{n} solutions = {NS} x {NPB} problems, {y.mean():.3f} wrong, {NL} x {NU} = {NL * NU} neurons; fixed N {FIXED}; grid {GRID}")


def col_auc(X, yy):
    """AUROC of every column used alone as a score (same tie handling as neuron_probe.py: rank = position in the sort)."""
    o = np.argsort(X, axis=0)
    n1 = yy.sum()
    r = (yy[o] * np.arange(1, len(yy) + 1, dtype=np.float64)[:, None]).sum(0)
    return (r - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def rank(rows):
    au = np.stack(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda l: col_auc(NN[rows, l].astype(F32), y[rows]))(l) for l in range(NL)))
    return np.argsort(np.abs(au - 0.5).ravel())[::-1], au


def take(rows, flat):
    out = np.empty((len(rows), len(flat)), F32)
    for l in np.unique(flat // NU):
        m = flat // NU == l
        out[:, m] = NN[rows, l][:, flat[m] % NU]
    return out


def fit_scores(tr, te, order, sizes):
    big = np.sort(order[:max(sizes)]); Xtr, Xte = take(tr, big), take(te, big); res = {}

    def one(k):
        m = np.isin(big, order[:k])
        return k, clf().fit(Xtr[:, m], y[tr]).predict_proba(Xte[:, m])[:, 1]
    for k, s in Parallel(n_jobs=min(args.jobs, len(sizes)), prefer="threads")(delayed(one)(k) for k in sizes):
        res[k] = s
    return res


S = {k: np.zeros(n) for k in ALLN}; S["sel"] = np.zeros(n)
selN, inner_auc, picked, top_union, best_single = [], [], {k: np.zeros(NL) for k in ALLN}, set(), []
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    order, au = rank(tr)
    best_single.append((int(order[0] // NU), int(order[0] % NU), float(abs(au.ravel()[order[0]] - 0.5) + 0.5)))
    out = fit_scores(tr, te, order, ALLN)
    for k in ALLN:
        S[k][te] = out[k]; picked[k] += np.bincount(order[:k] // NU, minlength=NL)
    if args.save_top:
        top_union |= set(order[:args.save_top].tolist())
    if args.no_inner:
        kstar, va = GRID[0], np.zeros(len(GRID))
    else:
        va = np.zeros((5, len(GRID)))
        for j, (ia, ib) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(y[tr], y[tr], g[tr])):
            a, b = tr[ia], tr[ib]
            o_in, _ = rank(a)
            r = fit_scores(a, b, o_in, GRID)
            va[j] = [roc_auc_score(y[b], r[k]) for k in GRID]
        va = va.mean(0); kstar = GRID[int(np.argmax(va))]
    S["sel"][te] = S[kstar][te]; selN.append(kstar); inner_auc.append(np.asarray(va).tolist())
    log(f"fold {f}: best single neuron L{best_single[-1][0]}/{best_single[-1][1]} train AUROC {best_single[-1][2]:.3f}; inner AUROC "
        + " ".join(f"{k}:{v:.3f}" for k, v in zip(GRID, np.atleast_1d(va))) + f" -> N = {kstar}")

rows = [np.where(g == u)[0] for u in ug]
mixed = [i for i in range(len(ug)) if 0 < y[rows[i]].sum() < len(rows[i])]


def metrics(s):
    out = {"pooled": float(roc_auc_score(y, s)), "problem": float(roc_auc_score(yg, [s[r].mean() for r in rows]))}
    if mixed:
        out["within"] = float(roc_auc_score(np.concatenate([y[rows[i]] for i in mixed]), np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mixed])))
    return out


res = {"files": args.files, "n": int(n), "problems": int(NPB), "neurons": int(NL * NU), "selN": selN, "grid": GRID, "inner_auc": inner_auc,
       "best_single_train": best_single, "methods": {}, "picked_layers": {str(k): (v / 5).tolist() for k, v in picked.items()}}
for k in ALLN + ["sel"]:
    res["methods"][str(k)] = metrics(S[k])
    log(f"neuron {str(k):>5s}: " + "  ".join(f"{a} {v:.3f}" for a, v in res["methods"][str(k)].items()))
np.savez(args.out + ".scores.npz", y=y, ids=g, selN=np.array(selN), **{f"S_n{k}": S[k] for k in ALLN}, S_nsel=S["sel"])
json.dump(res, open(args.out + ".json", "w"), indent=1)
if args.save_top:
    flat = np.array(sorted(top_union))
    np.savez(args.out + ".top.npz", flat=flat, NU=NU, X=take(np.arange(n), flat).astype(np.float16), y=y, ids=g)
    log(f"saved reduced features: {len(flat)} neurons (union of the top {args.save_top} of each outer fold)")
log("NPROBE_DONE")
