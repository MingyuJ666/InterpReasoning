"""Cross-dataset transfer evaluation (Table 3): train probes on AIME (or pooled math), score held-out target datasets.

Nothing from the target datasets is used for training or hyperparameter selection (layer, heads).
- Residual Probe: layer selected by 5-fold grouped CV on the source set(s), then fitted on all source rows.
- Head Probe: top-K heads ranked on a 2-way split of the source rows, then fitted on all source rows.

Usage (from repository root):
  python -m experiments.ood_eval --src out/aime_gpt-5.1_none \
      --tgt out/fresh_gpt-5.1_none out/omnimath_gpt-5.1_none out/lexam_gpt-5.1_none out/medxpertqa_gpt-5.1_none \
      --head_file head_feats_all.npz --seeds 0 --out ood_aime.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from train_probe import clf, load_steps, to_traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--tgt", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--head_file", default="head_feats.npz")
    ap.add_argument("--out", default="ood_eval.json")
    args = ap.parse_args()

    def resid(d):
        S, layers = load_steps(Path(d))
        T = to_traj(S)
        return T["hidden_last@final"].astype(np.float32), T["y"], T["group"], [int(l) for l in layers]

    def heads(d):
        p = Path(d)
        raw = {int(r["id"]): int(not r["correct"]) for r in map(json.loads, open(p / "raw.jsonl"))}
        H = np.load(p / args.head_file)
        X = H["X"].astype(np.float32)
        y = np.array([raw[int(i)] for i in H["ids"]])
        return X.reshape(len(X), -1, X.shape[-1]), y

    def score(model, Xt):
        plain = model.predict_proba(Xt)[:, 1]
        tn = model[-1].decision_function(StandardScaler().fit_transform(Xt))
        return plain, tn

    Xs, ys, gs, layers = zip(*[resid(d) for d in args.src])
    assert all(l == layers[0] for l in layers)
    layers = layers[0]
    XS, yS, gS = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
    TG = {Path(d).name.split("_")[0]: resid(d) for d in args.tgt}
    res = {
        "src": [Path(d).name for d in args.src],
        "n_src": int(len(yS)),
        "src_wrong": float(yS.mean()),
        "tgt": {k: {"n": int(len(v[1])), "wrong": float(v[1].mean())} for k, v in TG.items()},
        "layers": layers,
        "seeds": args.seeds,
        "K": args.K,
        "resid_src_cv": {},
        "resid_tgt_by_layer": {},
        "resid": {},
        "heads": {},
    }

    for seed in args.seeds:
        cv = []
        for li in range(len(layers)):
            s = np.zeros(len(yS))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(XS[:, li], yS, gS):
                s[te] = clf().fit(XS[tr, li], yS[tr]).predict_proba(XS[te, li])[:, 1]
            cv.append(roc_auc_score(yS, s))
        res["resid_src_cv"][seed] = cv
        best = int(np.argmax(cv))
        res["resid"][seed] = {"layer": layers[best], "src_cv": cv[best]}

    fits = {li: clf().fit(XS[:, li], yS) for li in range(len(layers))}
    for k, (Xt, yt, _, _) in TG.items():
        byl = {}
        for li, l in enumerate(layers):
            p, tn = score(fits[li], Xt[:, li])
            byl[l] = {"auc": roc_auc_score(yt, p), "auc_tgtnorm": roc_auc_score(yt, tn)}
        res["resid_tgt_by_layer"][k] = byl
        for seed in args.seeds:
            l = res["resid"][seed]["layer"]
            res["resid"][seed][k] = byl[l]

    del XS, Xs
    hs = [heads(d) for d in args.src]
    XH, yH = np.concatenate([h[0] for h in hs]), np.concatenate([h[1] for h in hs])
    del hs
    NH = XH.shape[1]
    res["n_heads"] = int(NH)
    HT = {Path(d).name.split("_")[0]: heads(d) for d in args.tgt}

    def fit_eval(h):
        m = clf().fit(XH[:, h].reshape(len(yH), -1), yH)
        out = {}
        for k, (Xt, yt) in HT.items():
            p, tn = score(m, Xt[:, h].reshape(len(yt), -1))
            out[k] = {"auc": roc_auc_score(yt, p), "auc_tgtnorm": roc_auc_score(yt, tn)}
        return out

    for seed in args.seeds:
        tr, te = next(StratifiedKFold(2, shuffle=True, random_state=seed).split(XH[:, 0], yH))
        auc = [roc_auc_score(yH[te], clf().fit(XH[tr, j], yH[tr]).predict_proba(XH[te, j])[:, 1]) for j in range(NH)]
        order = np.argsort(auc)[::-1]
        top = order[: args.K]
        rng = np.random.default_rng(seed)
        rand = [fit_eval(rng.choice(NH, args.K, replace=False)) for _ in range(5)]
        res["heads"][seed] = {
            "top_heads": top.tolist(),
            "top": fit_eval(top),
            "random": {k: {m: float(np.mean([x[k][m] for x in rand])) for m in ["auc", "auc_tgtnorm"]} for k in HT},
        }

    for k in HT:
        rv = [res["resid"][s][k]["auc"] for s in args.seeds]
        hv = [res["heads"][s]["top"][k]["auc"] for s in args.seeds]
        print(
            f"TABLE3 {k:10s}: Residual {rv[0]:.3f} (L{res['resid'][args.seeds[0]]['layer']})   "
            f"Head K={args.K} {hv[0]:.3f}",
            flush=True,
        )
    json.dump(res, open(args.out, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
