"""Full-read top-20 head probe of Qwen3.5-9B (896 heads) on DeepSeek's 5 solutions per problem. Same protocol as the
answer point of redo_replay.py: 5 folds of problems (seed 0), heads ranked on a grouped 2-way split of the training rows,
train_probe.clf. Input: <dir>/<ds>_s<k>.npz from q35_full_judge.py (X, y, ids, p_no). Output <out>.scores.npz with
y, ids (sample-major order, rows k*NPB+i), S_head20, S_rand20, judge (p_no).
Usage: python q35_ds_probe.py --code <dir with train_probe.py> --dir resA --ds aime --out q35ds_aime"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--ds", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=20); ap.add_argument("--K", type=int, default=20)
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402
t0 = time.time(); F32 = np.float32
Z = [np.load(Path(args.dir) / f"{args.ds}_s{k}.npz") for k in range(1, 6)]
ids0 = Z[0]["ids"]
assert all(np.array_equal(z["ids"], ids0) for z in Z)
X = np.concatenate([z["X"] for z in Z]); y = np.concatenate([z["y"] for z in Z]).astype(int)
g = np.concatenate([z["ids"] for z in Z]); judge = np.concatenate([z["p_no"] for z in Z]); n, NH = len(y), X.shape[1]
ug = np.unique(g); yg = np.array([int(round(y[g == u].mean())) for u in ug])
print(f"{args.ds}: {n} solutions of {len(ug)} problems, {y.mean():.1%} wrong, {NH} heads x {X.shape[2]}", flush=True)
fit = lambda A, ya, B: clf().fit(A, ya).predict_proba(B)[:, 1]  # noqa: E731
S = {"head20": np.zeros(n), "rand20": np.zeros(n)}
rng = np.random.default_rng(0)
for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ytr, gtr = y[tr], g[tr]
    a, b = next(StratifiedGroupKFold(2, shuffle=True, random_state=0).split(ytr, ytr, gtr))
    Xtr = X[tr].astype(F32)
    au = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda j: roc_auc_score(ytr[b], fit(Xtr[a, j], ytr[a], Xtr[b, j])))(j) for j in range(NH))
    Xte = X[te].astype(F32)
    for name, h in (("head20", np.argsort(au)[::-1][:args.K]), ("rand20", rng.choice(NH, args.K, replace=False))):
        S[name][te] = fit(Xtr[:, h].reshape(len(tr), -1), ytr, Xte[:, h].reshape(len(te), -1))
    print(f"  fold {f} done {time.time() - t0:.0f}s", flush=True)
np.savez(args.out + ".scores.npz", y=y, ids=g, S_head20=S["head20"], S_rand20=S["rand20"], judge=judge)
ok = ~np.isnan(judge)
print(f"Q35DS_DONE {args.ds}: head20 AUROC {roc_auc_score(y, S['head20']):.3f}  rand20 {roc_auc_score(y, S['rand20']):.3f}  judge {roc_auc_score(y[ok], judge[ok]):.3f}", flush=True)
