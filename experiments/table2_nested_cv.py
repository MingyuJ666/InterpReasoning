"""Table 2 within-dataset evaluation with nested 5-fold cross-validation (no test-fold hyperparameter selection).

Protocol (Section 2 & Appendix B.2):
- Outer 5-fold StratifiedGroupKFold (seed 0), grouped by `dataset_id` on LEXam and by problem `id` elsewhere.
- Classifier: StandardScaler + L2 LogisticRegression(C=0.01, class_weight="balanced").
- Best Residual Probe: inner 5-fold CV inside each outer training fold selects the residual layer.
- Top-K Head Probe: heads ranked on a 2-way split of each outer training fold; inner 5-fold CV selects
  K in {5, 10, 20, 40, 80, All}. Fixed K=20 is also reported.
- Top-N Neuron Probe (optional, when --neuron_file or --neuron_npy is passed): neurons ranked on each outer
  training fold by |AUROC - 0.5|; inner 5-fold CV selects N in {20, 128, 512, 2560, 5120, 10240, 20480, Full}.

Usage (from repository root):
  python -m experiments.table2_nested_cv out/aime_gpt-5.1_none --head_file head_feats_all.npz
  python -m experiments.table2_nested_cv out/lexam_gpt-5.1_none --head_file head_feats_all.npz --group_key dataset_id
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from train_probe import clf, load_steps, to_traj


def make_splits(k, y, groups, seed):
    if len(np.unique(groups)) < len(y):
        return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def fit_prob(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def col_auc(X, yy):
    o = np.argsort(X, axis=0)
    n1 = int(yy.sum())
    r = (yy[o] * np.arange(1, len(yy) + 1, dtype=np.float64)[:, None]).sum(0)
    return (r - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--head_file", default="head_feats.npz")
    ap.add_argument("--neuron_file", default=None, help="optional neuron_feats.npz or .npy memmap")
    ap.add_argument("--group_key", default=None, help="e.g. dataset_id for LEXam")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.out_dir)
    raw = {int(r["id"]): r for r in map(json.loads, open(d / "raw.jsonl"))}
    res = {"dataset": d.name, "seed": args.seed}

    # ---- Residual probe (nested layer selection)
    if (d / "prefill_feats.npz").exists():
        S, layers = load_steps(d)
        T = to_traj(S)
        tids = np.array([int(g.rsplit(":", 1)[1]) for g in T["group"]])
        y = np.array([int(not raw[int(i)]["correct"]) for i in tids])
        grp = np.array([str(raw[int(i)][args.group_key]) if args.group_key else str(i) for i in tids])
        R = T["hidden_last@final"].astype(np.float32)
        outer = make_splits(5, y, grp, args.seed)
        s_nested = np.zeros(len(y))
        chosen_layers = []
        for tr, te in outer:
            inner = make_splits(5, y[tr], grp[tr], args.seed + 1)
            layer_aucs = []
            for li in range(R.shape[1]):
                si = np.zeros(len(tr))
                for itr, ite in inner:
                    si[ite] = fit_prob(R[tr[itr], li], y[tr[itr]], R[tr[ite], li])
                layer_aucs.append(roc_auc_score(y[tr], si))
            best_li = int(np.argmax(layer_aucs))
            chosen_layers.append(int(layers[best_li]))
            s_nested[te] = fit_prob(R[tr, best_li], y[tr], R[te, best_li])
        res["residual_nested_auroc"] = float(roc_auc_score(y, s_nested))
        res["residual_chosen_layers"] = chosen_layers
        print(f"{d.name} Best Residual Probe (nested CV): {res['residual_nested_auroc']:.3f}  layers={chosen_layers}")

    # ---- Head probe (nested K selection + fixed K=20)
    hp = d / args.head_file
    if hp.exists():
        H = np.load(hp)
        ids = H["ids"].astype(int)
        X = H["X"].reshape(len(ids), -1, H["X"].shape[-1])
        y = np.array([int(not raw[int(i)]["correct"]) for i in ids])
        grp = np.array([str(raw[int(i)][args.group_key]) if args.group_key else str(i) for i in ids])
        NH = X.shape[1]
        k_grid = [k for k in (5, 10, 20, 40, 80) if k < NH] + [NH]
        outer = make_splits(5, y, grp, args.seed)
        s_sel, s_k20 = np.zeros(len(y)), np.zeros(len(y))
        chosen_k = []
        for tr, te in outer:
            Xtr, Xte = X[tr].astype(np.float32), X[te].astype(np.float32)
            a, b = make_splits(2, y[tr], grp[tr], args.seed)[0]
            au = Parallel(n_jobs=args.jobs, prefer="threads")(
                delayed(lambda j: roc_auc_score(y[tr][b], fit_prob(Xtr[a, j], y[tr][a], Xtr[b, j])))(j)
                for j in range(NH)
            )
            order = np.argsort(au)[::-1]
            inner = make_splits(5, y[tr], grp[tr], args.seed + 1)
            k_aucs = []
            for k in k_grid:
                hk = order[:k]
                si = np.zeros(len(tr))
                for itr, ite in inner:
                    si[ite] = fit_prob(
                        Xtr[itr][:, hk].reshape(len(itr), -1),
                        y[tr][itr],
                        Xtr[ite][:, hk].reshape(len(ite), -1),
                    )
                k_aucs.append(roc_auc_score(y[tr], si))
            bk = k_grid[int(np.argmax(k_aucs))]
            chosen_k.append(int(bk))
            s_sel[te] = fit_prob(Xtr[:, order[:bk]].reshape(len(tr), -1), y[tr], Xte[:, order[:bk]].reshape(len(te), -1))
            s_k20[te] = fit_prob(Xtr[:, order[:20]].reshape(len(tr), -1), y[tr], Xte[:, order[:20]].reshape(len(te), -1))
        res["head_nested_auroc"] = float(roc_auc_score(y, s_sel))
        res["head_k20_auroc"] = float(roc_auc_score(y, s_k20))
        res["head_chosen_K"] = chosen_k
        print(f"{d.name} Top-K Head Probe (nested CV): {res['head_nested_auroc']:.3f} (chosen K={chosen_k}; fixed K=20: {res['head_k20_auroc']:.3f})")

    # ---- Neuron probe (optional nested N selection)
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
        grp = np.array([str(raw[int(i)][args.group_key]) if args.group_key else str(i) for i in ids])
        NL, NU = NN.shape[1], NN.shape[2]
        tot = NL * NU
        n_grid = [k for k in (20, 128, 512, 2560, 5120, 10240, 20480) if k < tot]

        def take(rows, flat):
            out = np.empty((len(rows), len(flat)), np.float32)
            for l in np.unique(flat // NU):
                m = flat // NU == l
                out[:, m] = NN[rows, l][:, flat[m] % NU]
            return out

        outer = make_splits(5, y, grp, args.seed)
        s_nsel = np.zeros(len(y))
        chosen_n = []
        for tr, te in outer:
            au = np.stack(
                Parallel(n_jobs=args.jobs, prefer="threads")(
                    delayed(lambda l: col_auc(NN[tr, l].astype(np.float32), y[tr]))(l) for l in range(NL)
                )
            )
            order = np.argsort(np.abs(au - 0.5).ravel())[::-1]
            inner = make_splits(5, y[tr], grp[tr], args.seed + 1)
            big = np.sort(order[: max(n_grid)])
            Xtr_big = take(tr, big)
            n_aucs = []
            for k in n_grid:
                mk = np.isin(big, order[:k])
                si = np.zeros(len(tr))
                for itr, ite in inner:
                    si[ite] = fit_prob(Xtr_big[itr][:, mk], y[tr][itr], Xtr_big[ite][:, mk])
                n_aucs.append(roc_auc_score(y[tr], si))
            bn = n_grid[int(np.argmax(n_aucs))]
            chosen_n.append(int(bn))
            cols = np.sort(order[:bn])
            s_nsel[te] = fit_prob(take(tr, cols), y[tr], take(te, cols))
        res["neuron_nested_auroc"] = float(roc_auc_score(y, s_nsel))
        res["neuron_chosen_N"] = chosen_n
        print(f"{d.name} Top-N Neuron Probe (nested CV): {res['neuron_nested_auroc']:.3f}  chosen N={chosen_n}")

    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
