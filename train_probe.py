"""Train correctness probes on prefill features (extract_prefill.py). Prints only; saves nothing.

Labels (positive class = WRONG, as in CRV):
  --label outcome  final answer != gold (from raw.jsonl; no judge needed)
                   evaluated per trajectory (hidden state at the last token of the last step before the answer)
                   and per step (every step inherits its trajectory's label: "will this end wrong?")
  --label step     per-step judge labels from crv_steps.labeled.json (judge_steps.py)

Each trajectory's first step that states the final answer (\boxed / "final answer") and all later steps are dropped,
so the probe can't just judge the answer itself (--keep_answer restores them, for the ablation).
"answer-invalid rule" scores pred = 0, non-integer or > 999 as wrong: what a probe could learn from the answer alone.

Probes use only hidden_last (residual stream at a step's last token); nll/ent are raw-score baselines.
CV is grouped by problem. With two dirs, also reports transfer (train on one, test on the other).

Usage:
  python train_probe.py out/aime_gpt-5.1_none
  python train_probe.py out/aime_gpt-5.1_none out/aime2025_gpt-5.1_none
  python train_probe.py --keep_answer out/aime_gpt-5.1_none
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


def answer_invalid(pred):
    """1 if pred can't be an AIME answer we'd accept: 0, non-integer, or outside 1..999."""
    try:
        v = float(str(pred))
        return int(not (v.is_integer() and 1 <= v <= 999))
    except ValueError:
        return 1


def pre_answer_mask(d, expr_id, step_number):
    """True for steps strictly before the first step that states the final answer."""
    from extract.gen_traj import answer_step, load_crv
    first = {e["expression_id"]: answer_step(e) for e in load_crv(d)}
    return np.array([s < first[e] for e, s in zip(expr_id, step_number)])


def step_labels(d, label, expr_id, step_number, pre_answer=True):
    """y per step (1 = wrong) and a keep mask: labeled, and (if pre_answer) before the answer is stated."""
    d = Path(d)
    if label == "outcome":
        wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
        y = np.array([wrong[e] for e in expr_id], dtype=object)
    else:
        lab = {(e["expression_id"], s["step_number"]): s.get("step_label")
               for e in json.load(open(d / "crv_steps.labeled.json")) for s in e["step_expressions"]}
        y = np.array([None if lab.get((e, s)) is None else not lab[(e, s)]
                      for e, s in zip(expr_id, step_number)], dtype=object)
    keep = np.array([v is not None for v in y])
    if pre_answer:
        keep &= pre_answer_mask(d, expr_id, step_number)
    return y, keep


def load_steps(d, label, pre_answer=True):
    """Per-step rows: features from prefill_feats.npz, y per --label."""
    d = Path(d)
    f = np.load(d / "prefill_feats.npz")
    raw = {r["id"]: r for r in map(json.loads, open(d / "raw.jsonl"))}
    y, keep = step_labels(d, label, f["expr_id"], f["step_number"], pre_answer)
    out = {k: f[k][keep] for k in f.files if k != "layers"}
    out["ans_invalid"] = np.array([answer_invalid(raw[e]["pred"]) for e in out["expr_id"]], dtype=np.float32)
    out["y"] = y[keep].astype(int)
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


def step_sets(D, layers):
    for k in SCALARS:
        yield f"{k} (raw score)", D[k][:, None], False
    yield "nll+ent+pos (LR)", np.stack([D[k] for k in SCALARS], 1), True
    for li, l in enumerate(layers):
        yield f"hidden_last L{l}", D["hidden_last"][:, li].astype(np.float32), True


def traj_sets(T, layers):
    yield "answer-invalid rule", T["ans_invalid"][:, None], False
    yield "n_steps (raw score)", T["n_steps"][:, None], False
    for agg in ["final", "avg"]:
        yield f"nll_mean@{agg} (raw score)", T[f"nll_mean@{agg}"][:, None], False
        yield f"ent_mean@{agg} (raw score)", T[f"ent_mean@{agg}"][:, None], False
    for li, l in enumerate(layers):
        yield f"hidden_last@final L{l}", T["hidden_last@final"][:, li], True


def report(title, sets, y, groups):
    print(f"\n== {title}: {len(y)} rows, {y.sum()} wrong ({y.mean():.1%}), {len(set(groups))} problems ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    for name, X, learned in sets:
        row(name, y, cv_scores(X, y, groups) if learned else X[:, 0], learned)


def transfer(title, sets_a, sets_b, ya, yb):
    print(f"\n== transfer {title} ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    sets_b = {n: X for n, X, _ in sets_b}
    for name, XA, learned in sets_a:
        if learned:
            row(name, yb, clf().fit(XA, ya).predict_proba(sets_b[name])[:, 1], True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="outcome", choices=["outcome", "step"])
    ap.add_argument("--keep_answer", action="store_true", help="keep the answer-stating step(s) (ablation)")
    ap.add_argument("dirs", nargs="+", help="first dir = train/CV set; optional second = transfer test set")
    args = ap.parse_args()
    pre_answer = not args.keep_answer

    S, layers = load_steps(args.dirs[0], args.label, pre_answer)
    if args.label == "outcome":
        T = to_traj(S)
        report(f"trajectory-level CV on {Path(args.dirs[0]).name}", traj_sets(T, layers), T["y"], T["group"])
    report(f"step-level CV on {Path(args.dirs[0]).name}", step_sets(S, layers), S["y"], S["group"])

    if len(args.dirs) > 1:
        S2, _ = load_steps(args.dirs[1], args.label, pre_answer)
        name = f"{Path(args.dirs[0]).name} -> {Path(args.dirs[1]).name}"
        if args.label == "outcome":
            T2 = to_traj(S2)
            transfer(f"(trajectory) {name}", traj_sets(T, layers), traj_sets(T2, layers), T["y"], T2["y"])
        transfer(f"(step) {name}", step_sets(S, layers), step_sets(S2, layers), S["y"], S2["y"])


if __name__ == "__main__":
    main()
