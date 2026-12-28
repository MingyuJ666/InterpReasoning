"""Within-dataset verification with nested 5-fold cross-validation (Section 3 & Appendix C.2, D.2).

Protocol:
- Outer 5-fold question-disjoint splits (seed 0), grouped by string `dataset_id` on LEXam and integer `id` elsewhere.
- Classifier: StandardScaler + L2 LogisticRegression(C=0.01, class_weight="balanced"), solved in float64 via
  exact primal/Gram Newton-IRLS (tol=1e-9).
- Residual Probe: inner 5-fold CV on each outer training split selects the residual layer by mean validation AUROC.
- Top-K Head Probe: each inner training split ranks heads on a grouped 2-way split; inner 5-fold CV selects
  K in {5, 10, 20, 50, 100, Full} by mean validation AUROC, then re-ranks and refits on the full outer training split.
- Top-N Neuron Probe (optional, via --neuron_file): each inner training split ranks neurons by |AUROC - 0.5|;
  inner 5-fold CV selects N in {20, 128, 512, 2560, 5120, 10240, 20480, Full} by mean validation AUROC,
  then re-ranks and refits on the full outer training split.
- Evaluation: AUROC from pooled out-of-fold predictions across the five outer test folds.

Usage (from repository root):
  python -m rq1.table2_nested_cv out/aime_gpt-5.1_none --head_file head_feats_all.npz
  python -m rq1.table2_nested_cv out/lexam_gpt-5.1_none --head_file head_feats_all.npz --group_key dataset_id
"""
import argparse
import json
import os
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "4")

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from train_probe import load_steps, to_traj

HEAD_GRID = (5, 10, 20, 50, 100)
NEURON_GRID = (20, 128, 512, 2560, 5120, 10240, 20480)
PAPER_C = 0.01


def group_folds(y, groups, n_splits, seed):
    unique = np.unique(groups)
    labels = np.array([int(round(y[groups == g].mean())) for g in unique])
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = []
    for a, b in splitter.split(unique, labels):
        tr = np.flatnonzero(np.isin(groups, unique[a]))
        va = np.flatnonzero(np.isin(groups, unique[b]))
        folds.append((tr, va))
    return folds


def _standardize(Xtr, Xte):
    tr = np.asarray(Xtr, dtype=np.float64)
    te = np.asarray(Xte, dtype=np.float64)
    mean = tr.mean(axis=0)
    var = tr.var(axis=0)
    eps = np.finfo(np.float64).eps
    n = tr.shape[0]
    scale = np.where(var <= n * eps * var + (n * mean * eps) ** 2, 1.0, np.sqrt(var))
    return (tr - mean) / scale, (te - mean) / scale


def fit_prob(Xtr, ytr, Xte, C=PAPER_C, max_iter=100, tol=1e-9):
    X, Xt = _standardize(Xtr, Xte)
    y = np.asarray(ytr, dtype=np.float64)
    n, p = X.shape
    counts = np.bincount(y.astype(np.int64), minlength=2).astype(np.float64)
    weights = n / (2.0 * counts[y.astype(np.int64)])
    lam = 1.0 / C
    wide = p >= n
    gram = X @ X.T if wide else None
    coef = np.zeros(n if wide else p, dtype=np.float64)
    intercept = 0.0
    z = np.zeros(n, dtype=np.float64)

    def obj(c, cur_z):
        norm2 = float(c @ (gram @ c)) if wide else float(c @ c)
        return float((weights * (np.logaddexp(0.0, cur_z) - y * cur_z)).sum()) + 0.5 * lam * norm2

    loss = obj(coef, z)
    for _ in range(max_iter):
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        # Exact expit for precision
        prob = np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.minimum(z, 500.0))), np.exp(np.maximum(z, -500.0)) / (1.0 + np.exp(np.maximum(z, -500.0))))
        curv = np.maximum(prob * (1.0 - prob), 1e-14)
        r = weights * curv
        if wide:
            sys_mat = gram.copy()
            sys_mat[np.diag_indices_from(sys_mat)] += lam / r
            target = z + (y - prob) / curv
            uv = np.linalg.solve(sys_mat, np.column_stack([target, np.ones(n)]))
            cand_b = float(uv[:, 0].sum() / uv[:, 1].sum())
            cand_c = uv[:, 0] - uv[:, 1] * cand_b
            cand_z = gram @ cand_c + cand_b
        else:
            hess = np.empty((p + 1, p + 1), dtype=np.float64)
            hess[:p, :p] = X.T @ (r[:, None] * X)
            hess[:p, :p][np.diag_indices(p)] += lam
            hess[:p, p] = hess[p, :p] = X.T @ r
            hess[p, p] = r.sum()
            res = weights * (prob - y)
            grad = np.append(X.T @ res + lam * coef, res.sum())
            step = np.linalg.solve(hess, grad)
            cand_c = coef - step[:p]
            cand_b = intercept - float(step[p])
            cand_z = X @ cand_c + cand_b
        dc, db, dz = cand_c - coef, cand_b - intercept, cand_z - z
        frac = 1.0
        for _ in range(40):
            nc, nb, nz = coef + frac * dc, intercept + frac * db, z + frac * dz
            nl = obj(nc, nz)
            if nl <= loss + 1e-12 * max(1.0, abs(loss)):
                break
            frac *= 0.5
        step_max = float(np.max(np.abs(nz - z)))
        coef, intercept, z, loss = nc, nb, nz, nl
        if step_max < tol:
            break
    logits = ((Xt @ X.T) @ coef + intercept) if wide else (Xt @ coef + intercept)
    return np.where(logits >= 0, 1.0 / (1.0 + np.exp(-np.minimum(logits, 500.0))), np.exp(np.maximum(logits, -500.0)) / (1.0 + np.exp(np.maximum(logits, -500.0))))


def _expit(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.minimum(x, 500.0))), np.exp(np.maximum(x, -500.0)) / (1.0 + np.exp(np.maximum(x, -500.0))))


def rank_heads(X, y, groups, rows, seed, batch_size=128):
    a, b = next(StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(rows, y[rows], groups[rows]))
    fa, fb = rows[a], rows[b]
    Htr, Hva = X[fa], X[fb]
    ytr, yva = y[fa].astype(np.float64), y[fb]
    n, nh, d = Htr.shape
    counts = np.bincount(y[fa].astype(np.int64), minlength=2).astype(np.float64)
    w = n / (2.0 * counts[y[fa].astype(np.int64)])
    lam = 1.0 / PAPER_C
    eps = np.finfo(np.float64).eps
    scores = np.empty(nh, dtype=np.float64)
    wide = d >= n
    idx_n = np.arange(n)
    idx_d = np.arange(d)
    ones_n = np.ones(n, dtype=np.float64)
    for st in range(0, nh, batch_size):
        ed = min(st + batch_size, nh)
        bs = ed - st
        Xtr = np.ascontiguousarray(Htr[:, st:ed].transpose(1, 0, 2), dtype=np.float64)
        Xva = np.ascontiguousarray(Hva[:, st:ed].transpose(1, 0, 2), dtype=np.float64)
        mean = Xtr.mean(axis=1, keepdims=True)
        var = Xtr.var(axis=1, keepdims=True)
        scale = np.where(var <= n * eps * var + (n * mean * eps) ** 2, 1.0, np.sqrt(var))
        Xtr = (Xtr - mean) / scale
        Xva = (Xva - mean) / scale
        z = np.zeros((bs, n), dtype=np.float64)
        loss = (w[None, :] * (np.logaddexp(0.0, z) - ytr[None, :] * z)).sum(axis=1)
        done = np.zeros(bs, dtype=bool)
        if wide:
            gram = Xtr @ Xtr.transpose(0, 2, 1)
            coef = np.zeros((bs, n), dtype=np.float64)
            icpt = np.zeros(bs, dtype=np.float64)
            for _ in range(100):
                prob = _expit(z)
                curv = np.maximum(prob * (1.0 - prob), 1e-14)
                r = w[None, :] * curv
                sys_m = gram.copy()
                sys_m[:, idx_n, idx_n] += lam / r
                tgt = z + (ytr[None, :] - prob) / curv
                rhs = np.stack([tgt, np.broadcast_to(ones_n, (bs, n))], axis=2)
                uv = np.linalg.solve(sys_m, rhs)
                cb = uv[:, :, 0].sum(axis=1) / uv[:, :, 1].sum(axis=1)
                cc = uv[:, :, 0] - uv[:, :, 1] * cb[:, None]
                cz = (gram @ cc[..., None])[..., 0] + cb[:, None]
                dc, db, dz = np.where(done[:, None], 0.0, cc - coef), np.where(done, 0.0, cb - icpt), np.where(done[:, None], 0.0, cz - z)
                frac = np.ones(bs, dtype=np.float64)
                for _ in range(40):
                    nc, nb, nz = coef + frac[:, None] * dc, icpt + frac * db, z + frac[:, None] * dz
                    norm2 = (nc * (gram @ nc[..., None])[..., 0]).sum(axis=1)
                    nl = (w[None, :] * (np.logaddexp(0.0, nz) - ytr[None, :] * nz)).sum(axis=1) + 0.5 * lam * norm2
                    ok = nl <= loss + 1e-12 * np.maximum(1.0, np.abs(loss))
                    if np.all(ok):
                        break
                    frac[~ok] *= 0.5
                done |= np.max(np.abs(nz - z), axis=1) < 1e-9
                coef, icpt, z, loss = nc, nb, nz, nl
                if np.all(done):
                    break
            logits = ((Xva @ Xtr.transpose(0, 2, 1)) @ coef[..., None])[..., 0] + icpt[:, None]
        else:
            A = np.concatenate([Xtr, np.ones((bs, n, 1), dtype=np.float64)], axis=2)
            AT = A.transpose(0, 2, 1)
            coef = np.zeros((bs, d + 1), dtype=np.float64)
            for _ in range(100):
                prob = _expit(z)
                res = w[None, :] * (prob - ytr[None, :])
                grad = (AT @ res[..., None])[..., 0]
                grad[:, :d] += lam * coef[:, :d]
                r = w[None, :] * np.maximum(prob * (1.0 - prob), 1e-14)
                hess = AT @ (r[:, :, None] * A)
                hess[:, idx_d, idx_d] += lam
                step = np.linalg.solve(hess, grad[..., None])[..., 0]
                step[done] = 0.0
                dz = (A @ step[..., None])[..., 0]
                frac = np.ones(bs, dtype=np.float64)
                for _ in range(40):
                    nc = coef - frac[:, None] * step
                    nz = z - frac[:, None] * dz
                    nl = (w[None, :] * (np.logaddexp(0.0, nz) - ytr[None, :] * nz)).sum(axis=1) + 0.5 * lam * (nc[:, :d] ** 2).sum(axis=1)
                    ok = nl <= loss + 1e-12 * np.maximum(1.0, np.abs(loss))
                    if np.all(ok):
                        break
                    frac[~ok] *= 0.5
                done |= np.max(np.abs(nz - z), axis=1) < 1e-9
                coef, z, loss = nc, nz, nl
                if np.all(done):
                    break
            logits = (Xva @ coef[:, :d, None])[..., 0] + coef[:, d, None]
        pva = _expit(logits)
        for j in range(bs):
            scores[st + j] = roc_auc_score(yva, pva[j])
    return np.lexsort((np.arange(nh), -scores))


def col_auc_tied(block, y_pos, n1, n0):
    b = np.asarray(block, dtype=np.float64)
    m, u = b.shape
    o = np.argsort(b, axis=0, kind="mergesort")
    s = np.take_along_axis(b, o, axis=0)
    p_sorted = y_pos[o]
    ranks_pos = np.empty(u, dtype=np.float64)
    for j in range(u):
        sj = s[:, j]
        if np.all(sj[1:] != sj[:-1]):
            ranks_pos[j] = np.flatnonzero(p_sorted[:, j]).sum() + n1
        else:
            starts = np.concatenate(([0], np.flatnonzero(sj[1:] != sj[:-1]) + 1, [m]))
            avg = 0.5 * (starts[:-1] + starts[1:] + 1.0)
            ranks_pos[j] = np.repeat(avg, np.diff(starts))[p_sorted[:, j]].sum()
    return (ranks_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def rank_neurons(NN, y, rows, jobs):
    yy = y[rows]
    pos = yy == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    au = np.stack(
        Parallel(n_jobs=jobs, prefer="threads")(
            delayed(lambda l: col_auc_tied(NN[rows, l], pos, n1, n0))(l) for l in range(NN.shape[1])
        )
    )
    flat_scores = np.abs(au - 0.5).ravel()
    return np.lexsort((np.arange(len(flat_scores)), -flat_scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--raw_file", default=None, help="optional path to raw.jsonl (defaults to <out_dir>/raw.jsonl)")
    ap.add_argument("--head_file", default="head_feats.npz")
    ap.add_argument("--neuron_file", default=None, help="optional neuron_feats.npz or .npy memmap")
    ap.add_argument("--group_key", default=None, help="e.g. dataset_id for LEXam")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.out_dir)
    raw_path = Path(args.raw_file) if args.raw_file else (d / "raw.jsonl")
    raw = {int(r["id"]): r for r in map(json.loads, open(raw_path))}
    res = {"dataset": d.name, "seed": args.seed}

    def make_groups(ids):
        if args.group_key:
            return np.array([str(raw[int(i)][args.group_key]) for i in ids])
        return np.array([int(i) for i in ids], dtype=np.int64)

    # ---- Residual probe (nested layer selection by mean inner-fold AUROC)
    if (d / "prefill_feats.npz").exists():
        S, layers = load_steps(d)
        T = to_traj(S)
        tids = np.array([int(g.rsplit(":", 1)[1]) for g in T["group"]])
        y = np.array([int(not raw[int(i)]["correct"]) for i in tids])
        grp = make_groups(tids)
        R = T["hidden_last@final"].astype(np.float32)
        outer = group_folds(y, grp, 5, args.seed)
        s_nested = np.zeros(len(y))
        chosen_layers = []
        for tr, te in outer:
            inner = group_folds(y[tr], grp[tr], 5, args.seed)
            mean_aucs = [
                float(np.mean([
                    roc_auc_score(y[tr[iva]], fit_prob(R[tr[itr], li], y[tr[itr]], R[tr[iva], li]))
                    for itr, iva in inner
                ]))
                for li in range(R.shape[1])
            ]
            best_li = int(np.argmax(mean_aucs))
            chosen_layers.append(int(layers[best_li]))
            s_nested[te] = fit_prob(R[tr, best_li], y[tr], R[te, best_li])
        res["residual_nested_auroc"] = float(roc_auc_score(y, s_nested))
        res["residual_chosen_layers"] = chosen_layers
        print(f"{d.name} Residual Probe (nested CV): {res['residual_nested_auroc']:.3f}  layers={chosen_layers}")

    # ---- Top-K Head probe (K in {5, 10, 20, 50, 100, Full}, per-inner-split ranking)
    hp = d / args.head_file
    if hp.exists():
        H = np.load(hp)
        ids = H["ids"].astype(int)
        X = H["X"].reshape(len(ids), -1, H["X"].shape[-1])
        y = np.array([int(not raw[int(i)]["correct"]) for i in ids])
        grp = make_groups(ids)
        nh = X.shape[1]
        k_grid = [k for k in HEAD_GRID if k < nh] + [nh]
        outer = group_folds(y, grp, 5, args.seed)
        s_sel, s_k20 = np.zeros(len(y)), np.zeros(len(y))
        chosen_k = []
        for tr, te in outer:
            inner = group_folds(y[tr], grp[tr], 5, args.seed)
            fold_scores = {k: [] for k in k_grid}
            for itr, iva in inner:
                it, iv = tr[itr], tr[iva]
                inner_order = rank_heads(X, y, grp, it, args.seed)
                for k in k_grid:
                    hk = np.sort(inner_order[:k])
                    p = fit_prob(
                        X[it][:, hk].reshape(len(it), -1),
                        y[it],
                        X[iv][:, hk].reshape(len(iv), -1),
                    )
                    fold_scores[k].append(roc_auc_score(y[iv], p))
            bk = min(k_grid, key=lambda k: (-float(np.mean(fold_scores[k])), k))
            chosen_k.append(int(bk))
            outer_order = rank_heads(X, y, grp, tr, args.seed)
            hk_sel = np.sort(outer_order[:bk])
            hk_20 = np.sort(outer_order[: min(20, nh)])
            s_sel[te] = fit_prob(
                X[tr][:, hk_sel].reshape(len(tr), -1),
                y[tr],
                X[te][:, hk_sel].reshape(len(te), -1),
            )
            s_k20[te] = fit_prob(
                X[tr][:, hk_20].reshape(len(tr), -1),
                y[tr],
                X[te][:, hk_20].reshape(len(te), -1),
            )
        res["head_nested_auroc"] = float(roc_auc_score(y, s_sel))
        res["head_k20_auroc"] = float(roc_auc_score(y, s_k20))
        res["head_chosen_K"] = chosen_k
        print(f"{d.name} Top-K Head Probe (nested CV): {res['head_nested_auroc']:.3f} (chosen K={chosen_k}; fixed K=20: {res['head_k20_auroc']:.3f})")

    # ---- Top-N Neuron probe (N in {20, 128, 512, 2560, 5120, 10240, 20480, Full}, per-inner-split ranking)
    if args.neuron_file:
        np_path = Path(args.neuron_file)
        if np_path.suffix == ".npz":
            z = np.load(np_path)
            NN, ids = z["N"], z["ids"].astype(int)
        else:
            NN = np.load(np_path, mmap_mode="r")
            meta = json.load(open(str(np_path)[:-4] + "_meta.json"))
            ids = np.array([int(i) for i in meta["ids"]])
        y = np.array([int(not raw[int(i)]["correct"]) for i in ids])
        grp = make_groups(ids)
        nl, nu = NN.shape[1], NN.shape[2]
        tot = nl * nu
        n_grid = [k for k in NEURON_GRID if k < tot] + [tot]

        def take(rows, flat):
            cols = np.sort(flat)
            out = np.empty((len(rows), len(cols)), np.float32)
            for l in np.unique(cols // nu):
                m = cols // nu == l
                out[:, m] = NN[rows, l][:, cols[m] % nu]
            return out

        outer = group_folds(y, grp, 5, args.seed)
        s_nsel = np.zeros(len(y))
        chosen_n = []
        for tr, te in outer:
            inner = group_folds(y[tr], grp[tr], 5, args.seed)
            fold_scores = {k: [] for k in n_grid}
            for itr, iva in inner:
                it, iv = tr[itr], tr[iva]
                inner_order = rank_neurons(NN, y, it, args.jobs)
                for k in n_grid:
                    sel = inner_order[:k]
                    fold_scores[k].append(roc_auc_score(y[iv], fit_prob(take(it, sel), y[it], take(iv, sel))))
            bn = min(n_grid, key=lambda k: (-float(np.mean(fold_scores[k])), k))
            chosen_n.append(int(bn))
            outer_order = rank_neurons(NN, y, tr, args.jobs)
            s_nsel[te] = fit_prob(take(tr, outer_order[:bn]), y[tr], take(te, outer_order[:bn]))
        res["neuron_nested_auroc"] = float(roc_auc_score(y, s_nsel))
        res["neuron_chosen_N"] = chosen_n
        print(f"{d.name} Top-N Neuron Probe (nested CV): {res['neuron_nested_auroc']:.3f}  chosen N={chosen_n}")

    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
