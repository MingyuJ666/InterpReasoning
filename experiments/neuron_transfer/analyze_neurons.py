"""Score every MLP neuron on AIME and evaluate fixed-sign transfer to Omni-MATH and Fresh-2025 (Figure 4).

Neurons are selected and their error-prediction sign is fixed on AIME only; Omni-MATH and Fresh-2025 are
strictly held out (no selection and no fitting on target datasets).

Usage (from repository root):
  NV_REPO=. NV_MODEL=Qwen/Qwen3.5-9B NV_RESID_LAYER=20 NEURON_DS=aime,omnimath,fresh NEURON_OUT=data_math.json \
      python experiments/neuron_transfer/analyze_neurons.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NV_REPO", ".")).resolve()
CACHE = Path(os.environ.get("NV_CACHE", HERE / "cache"))
MODEL = os.environ["NV_MODEL"]
RESID_LAYER = int(os.environ.get("NV_RESID_LAYER", 16))
sys.path.insert(0, str(REPO))
from train_probe import clf  # noqa: E402

DS = os.environ.get("NEURON_DS", "aime,omnimath,fresh").split(",")
OUT = os.environ.get("NEURON_OUT", "data_math.json")
NAMES = {
    "aime": "AIME 1983-2024",
    "omnimath": "Omni-MATH",
    "fresh": "Fresh-2025",
    "medxpertqa": "MedXpertQA",
    "lexam": "LEXam",
}
NTOP, NPERM, KS = 40, 20, [1, 5, 20, 50, 100, 500]
rng = np.random.default_rng(0)


def load(ds):
    meta = json.load(open(CACHE / f"{ds}_meta.json"))
    return np.load(CACHE / f"{ds}.npy", mmap_mode="r"), np.array(meta["y"]), meta["ids"]


def aucs(X, y, perms=()):
    n1, n0 = y.sum(), len(y) - y.sum()
    out, pmax = [], np.zeros(len(perms))
    for l in range(X.shape[1]):
        R = rankdata(np.asarray(X[:, l], dtype=np.float32), axis=0)
        out.append((R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0))
        for p, yp in enumerate(perms):
            a = (R[yp == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
            pmax[p] = max(pmax[p], np.abs(a - 0.5).max())
    return np.stack(out), pmax


def token_lengths(ds, ids):
    from transformers import AutoTokenizer
    from extract.gen_traj import load_crv

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = {
        str(e["expression_id"]): e["step_expressions"][-1]["formatted_assistant_content_after"]
        for e in load_crv(REPO / "out" / f"{ds}_gpt-5.1_none")
        if e["step_expressions"]
    }
    return np.array([len(tok(text[i], add_special_tokens=False)["input_ids"]) for i in ids])


def resid_ref(layer=RESID_LAYER):
    from train_probe import cv_scores, load_steps, to_traj

    T = {}
    for ds in DS:
        S, layers = load_steps(REPO / "out" / f"{ds}_gpt-5.1_none")
        T[ds] = to_traj(S)
    li = list(layers).index(layer)
    Xa, ya = T["aime"]["hidden_last@final"][:, li], T["aime"]["y"]
    ref = {"aime": roc_auc_score(ya, cv_scores(Xa, ya, T["aime"]["group"]))}
    m = clf().fit(Xa, ya)
    for ds in DS[1:]:
        ref[ds] = roc_auc_score(T[ds]["y"], m.predict_proba(T[ds]["hidden_last@final"][:, li])[:, 1])
    return {k: round(float(v), 4) for k, v in ref.items()}


def main():
    data = {ds: load(ds) for ds in DS}
    Xa, ya, _ = data["aime"]
    perms = [rng.permutation(ya) for _ in range(NPERM)]
    A, Lens = {}, {}
    for ds in DS:
        X, y, ids = data[ds]
        A[ds], pm = aucs(X, y, perms if ds == "aime" else ())
        if ds == "aime":
            null = pm
        Lens[ds] = np.log(token_lengths(ds, ids))
        print(f"{ds}: n={len(y)}, max|auc-.5|={np.abs(A[ds] - .5).max():.3f}", flush=True)

    L, U = A["aime"].shape
    sgn = np.sign(A["aime"] - 0.5)
    directed = {ds: np.where(sgn > 0, A[ds], 1 - A[ds]) for ds in DS}
    order = np.argsort(-np.abs(A["aime"] - 0.5), axis=None, kind="stable")
    top = [divmod(int(i), U) for i in order[:NTOP]]

    flat = lambda X, cols: np.asarray(X.reshape(len(X), -1)[:, cols], dtype=np.float32)  # noqa: E731
    Xa_flat = Xa.reshape(len(Xa), -1)
    cv = {k: np.zeros(len(ya)) for k in KS}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ya)), ya, np.arange(len(ya))):
        a_tr, _ = aucs(Xa[tr], ya[tr])
        o = np.argsort(-np.abs(a_tr - 0.5), axis=None, kind="stable")
        for k in KS:
            cols = np.sort(o[:k])
            cv[k][te] = clf().fit(flat(Xa_flat[tr], cols), ya[tr]).predict_proba(flat(Xa_flat[te], cols))[:, 1]
    probe = {"aime": [roc_auc_score(ya, cv[k]) for k in KS]}
    for ds in DS[1:]:
        X, y, _ = data[ds]
        probe[ds] = []
        for k in KS:
            cols = np.sort(order[:k])
            m = clf().fit(flat(Xa_flat, cols), ya)
            probe[ds].append(roc_auc_score(y, m.predict_proba(flat(X.reshape(len(X), -1), cols))[:, 1]))
    print("top-k probe", {d: np.round(v, 3).tolist() for d, v in probe.items()}, flush=True)

    rows = []
    for l, u in top:
        r = {"layer": l, "unit": u, "sign": int(sgn[l, u]), "auc": {}, "len_corr": {}}
        for ds in DS:
            X, _, _ = data[ds]
            v = np.asarray(X[:, l, u], dtype=np.float32)
            r["auc"][ds] = round(float(directed[ds][l, u]), 4)
            r["len_corr"][ds] = round(float(np.corrcoef(v, Lens[ds])[0, 1]), 3)
        rows.append(r)

    pick = np.concatenate([order[:1500], rng.choice(L * U, 1500, replace=False)])
    scatter = [
        [
            round(float(0.5 + abs(A["aime"].flat[i] - 0.5)), 4),
            round(float(directed["omnimath"].flat[i]), 4),
            round(float(directed["fresh"].flat[i]), 4),
            int(i // U),
            int(i % U),
        ]
        for i in pick
    ]

    out = {
        "datasets": DS,
        "names": NAMES,
        "n": {ds: int(len(data[ds][1])) for ds in DS},
        "wrong_rate": {ds: round(float(data[ds][1].mean()), 4) for ds in DS},
        "n_neurons": int(L * U),
        "null_max": (0.5 + null).round(4).tolist(),
        "len_auc": {ds: round(float(roc_auc_score(data[ds][1], Lens[ds])), 4) for ds in DS},
        "top": rows,
        "scatter": scatter,
        "probe": {"ks": KS, **{d: np.round(v, 4).tolist() for d, v in probe.items()}},
        "resid_ref": resid_ref(),
        "resid_layer": RESID_LAYER,
        "model": Path(MODEL).name,
        "shape": f"{L}x{U:,}",
    }
    json.dump(out, open(HERE / OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
