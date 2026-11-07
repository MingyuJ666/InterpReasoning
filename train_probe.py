"""Train correctness probes on prefill features (extract_prefill.py). Prints only; saves nothing.

Label (positive class = WRONG, as in CRV): final answer != gold (from raw.jsonl; no judge needed).
Evaluated per trajectory only, at the trajectory's last token with the final answer included
(no pre-answer read positions: intermediate steps are used only for the nll/ent @avg baselines).

"answer-invalid rule" scores pred = 0, non-integer or > 999 as wrong: what a probe could learn from the answer alone.

Probes use only hidden_last (residual stream at a step's last token); nll/ent are raw-score baselines.
CV is grouped by problem. With two dirs, also reports transfer (train on one, test on the other).

--prm_subset: CV is still fit on all trajectories, but every metric is computed only on the trajectories
Qwen2.5-Math-PRM scored (ids in <dir>/prm_scores.jsonl from baseline/prm.py; long ones are skipped there),
and the PRM's own scores are added as rows, so probe and PRM are compared on the same rows.

Usage:
  python train_probe.py out/aime_gpt-5.1_none
  python train_probe.py out/aime_gpt-5.1_none out/aime2025_gpt-5.1_none
  python train_probe.py out/aime_gpt-5.1_none --prm_subset
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCALARS = ["rel_pos", "nll_mean", "nll_max", "ent_mean"]


def answer_invalid(pred, source=None, n_choices=None):
    """1 if pred can't be an AIME answer we'd accept: 0, non-integer, or outside 1..999."""
    if source == "lexam":
        return int(str(pred) not in {str(i) for i in range(n_choices)})
    if source == "medxpertqa":
        return int(pred not in tuple("ABCDEFGHIJ"))
    try:
        v = float(str(pred))
        return int(not (v.is_integer() and 1 <= v <= 999))
    except ValueError:
        return 1


def load_steps(d):
    """Per-step rows from prefill_feats.npz; y = trajectory outcome (1 = final answer wrong). Feed to to_traj."""
    d = Path(d)
    f = np.load(d / "prefill_feats.npz")
    raw = {r["id"]: r for r in map(json.loads, open(d / "raw.jsonl"))}
    out = {k: f[k] for k in f.files if k != "layers"}
    out["ans_invalid"] = np.array([answer_invalid(raw[e]["pred"], raw[e].get("source"), raw[e].get("n_choices")) for e in out["expr_id"]], dtype=np.float32)
    out["y"] = np.array([not raw[e]["correct"] for e in out["expr_id"]], dtype=int)
    out["group"] = np.array([f"{d.name}:{e}" for e in out["expr_id"]])
    return out, f["layers"]


def to_traj(S):
    """Collapse steps to one row per trajectory: last-step hidden_last + mean of scalar baselines."""
    groups, idx = np.unique(S["group"], return_inverse=True)
    T = {"group": groups, "y": np.zeros(len(groups), int)}
    T["hidden_last@final"] = np.stack([S["hidden_last"][idx == g][-1].astype(np.float32) for g in range(len(groups))])
    for k in SCALARS:
        v = S[k].astype(np.float32)
        T[k + "@final"] = np.stack([v[idx == g][-1] for g in range(len(groups))])
        T[k + "@avg"] = np.stack([v[idx == g].mean(0) for g in range(len(groups))])
    T["y"] = np.array([S["y"][idx == g][0] for g in range(len(groups))])
    T["n_steps"] = np.bincount(idx).astype(np.float32)
    T["ans_invalid"] = np.array([S["ans_invalid"][idx == g][0] for g in range(len(groups))])
    return T


def row(name, y, s, learned):
    """Accuracy (probe prob >= 0.5; n/a for raw scores) + threshold-free metrics."""
    fpr, tpr, _ = roc_curve(y, s)
    acc = f"{((s >= 0.5) == y).mean():.3f}" if learned else "  -  "
    print(f"{name:32s} {acc}  {roc_auc_score(y, s):.3f}  {average_precision_score(y, s):.3f}  "
          f"{fpr[np.searchsorted(tpr, 0.95)]:.3f}")


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))


def cv_scores(X, y, groups, k=5, make=clf):
    s = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, groups):
        s[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def traj_sets(T, layers):
    yield "answer-invalid rule", T["ans_invalid"][:, None], False
    yield "n_steps (raw score)", T["n_steps"][:, None], False
    for agg in ["final", "avg"]:
        yield f"nll_mean@{agg} (raw score)", T[f"nll_mean@{agg}"][:, None], False
        yield f"ent_mean@{agg} (raw score)", T[f"ent_mean@{agg}"][:, None], False
    for li, l in enumerate(layers):
        yield f"hidden_last@final L{l}", T["hidden_last@final"][:, li], True


def report(title, sets, y, groups, mask=None, extra=()):
    """mask: evaluate only these rows (fit still uses all). extra: (name, scores-on-masked-rows) raw-score rows."""
    m = np.ones(len(y), bool) if mask is None else mask
    print(f"\n== {title}: {m.sum()}/{len(y)} rows, {y[m].sum()} wrong ({y[m].mean():.1%}), {len(set(groups[m]))} problems ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    for name, s in extra:
        row(name, y[m], s, False)
    for name, X, learned in sets:
        row(name, y[m], (cv_scores(X, y, groups) if learned else X[:, 0])[m], learned)


def transfer(title, sets_a, sets_b, ya, yb):
    print(f"\n== transfer {title} ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    sets_b = {n: X for n, X, _ in sets_b}
    for name, XA, learned in sets_a:
        if learned:
            row(name, yb, clf().fit(XA, ya).predict_proba(sets_b[name])[:, 1], True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="first dir = train/CV set; optional second = transfer test set")
    ap.add_argument("--prm_subset", action="store_true", help="evaluate only on PRM-scored trajectories, with PRM rows")
    args = ap.parse_args()

    S, layers = load_steps(args.dirs[0])
    T = to_traj(S)
    name = Path(args.dirs[0]).name
    report(f"trajectory-level CV on {name}", traj_sets(T, layers), T["y"], T["group"])
    if args.prm_subset:
        prm = {f"{name}:{r['id']}": r for r in map(json.loads, open(Path(args.dirs[0]) / "prm_scores.jsonl"))}
        mask = np.array([g in prm for g in T["group"]])
        kept = T["group"][mask]
        assert all(prm[g]["wrong"] == yv for g, yv in zip(kept, T["y"][mask])), "PRM labels disagree with raw.jsonl"
        extra = [(f"PRM {k} (raw score)", np.array([prm[g][f"prm_{k}"] for g in kept])) for k in ["min", "last"]]
        report(f"trajectory-level CV on {name}, PRM-scored subset", traj_sets(T, layers), T["y"], T["group"], mask, extra)

    if len(args.dirs) > 1:
        T2 = to_traj(load_steps(args.dirs[1])[0])
        transfer(f"(trajectory) {Path(args.dirs[0]).name} -> {Path(args.dirs[1]).name}",
                 traj_sets(T, layers), traj_sets(T2, layers), T["y"], T2["y"])


if __name__ == "__main__":
    main()
