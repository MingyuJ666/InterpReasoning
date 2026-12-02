"""RQ3 replay: probe-weighted voting and on-demand (adaptive) sampling on DeepSeek's five solutions per problem.

Solutions are drawn one at a time in five rotated orders. Fixed budget: equal vote vs. probe-weighted vote of the first k.
On demand: stop when the confidence statistic passes a threshold (agreement-only = Beta rule on answer counts; probe /
head / judge / stated confidence = lead of the top answer's summed weight 1 - p). Accuracy is read at 1.5, 2, 2.5 and 3
solutions on average and averaged ("main"). Intervals: 2,000 bootstrap resamples of problems.

Inputs: ../out/<ds>_dsv4s<k>_none/raw.jsonl and the out-of-fold scores in scores/ (see README.md).
Run from anywhere: python rq3/replay.py [nsel|n20|n512|...]   (needs numpy and scipy; about 10 minutes)
Output: results/replay_<key>.json and the printed log. In the output "probe" is the neuron probe, "head" the 20-head probe.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta

import sys
D = Path(__file__).resolve().parent; ROOT = D.parent; SC = D / "scores"
KEY = sys.argv[1] if len(sys.argv) > 1 else "nsel"      # which neuron-probe score: nsel, n20, n512, ...
NS, NB = 5, 2000
GRID = np.array([1.5, 2.0, 2.5, 3.0])
norm = lambda p: None if p is None else str(p).replace(" ", "").strip()  # noqa: E731


def trace(pred, okk, Wt, kind):
    """For every problem i, window w and number of draws j: confidence statistic and whether the current answer is right."""
    n = len(pred); M = np.zeros((n, NS, NS)); A = np.zeros((n, NS, NS))
    for i in range(n):
        for w in range(NS):
            ans = {}
            for d in range(NS):
                j = (w + d) % NS
                if pred[i][j] is not None:
                    a = ans.setdefault(pred[i][j], {"w": 0.0, "c": 0, "ok": okk[i, j], "first": len(ans)})
                    a["w"] += Wt[i, j]; a["c"] += 1
                if not ans:
                    M[i, w, d], A[i, w, d] = -1, 0
                    continue
                key = "c" if kind == "beta" else "w"
                r = sorted(ans.values(), key=lambda a: (-a[key], a["first"]))
                top, sec = r[0][key], (r[1][key] if len(r) > 1 else 0)
                M[i, w, d] = beta.sf(0.5, top + 1, sec + 1) if kind == "beta" else top - sec
                A[i, w, d] = r[0]["ok"]
    return M, A


def points(M, A, taus):
    """Per problem (mean over windows): cost and accuracy at every threshold. Shapes [n, T]."""
    stop = (M[:, :, None, :NS - 1] < taus[None, None, :, None]).cumprod(-1).sum(-1)      # index of the stopping draw
    acc = np.take_along_axis(A[:, :, None, :].repeat(len(taus), 2), stop[..., None], -1)[..., 0]
    return (stop + 1).mean(1), acc.mean(1)


def at_cost(cost, acc, grid):
    o = np.argsort(cost, kind="stable"); c, a = cost[o], acc[o]
    cu, idx = np.unique(c, return_index=True)
    au = np.array([a[c == v].max() for v in cu])                                          # best point at each cost
    return np.interp(grid, cu, au)


def cost_for(cost, acc, target):
    o = np.argsort(cost, kind="stable"); c, a = cost[o], acc[o]
    hit = np.where(a >= target - 1e-12)[0]
    return float(c[hit[0]]) if len(hit) else float("nan")


def load(reader, ds, NPB, ids):
    sh = lambda v: np.asarray(v).reshape(NS, NPB).T  # noqa: E731
    zn = np.load(SC / "neuron" / f"{reader}_{ds.replace('500', '')}.scores.npz")
    assert np.array_equal(zn["ids"][:NPB], ids)
    if reader == "qwen35":
        z = np.load(SC / "head" / f"q35ds_{ds}.scores.npz")
        assert np.array_equal(z["ids"][:NPB], ids) and np.array_equal(z["y"], zn["y"])
        return zn["y"], sh(zn["S_" + KEY]), sh(z["S_head20"]), sh(z["judge"])
    z = np.load(SC / "head" / f"redo_{reader}_{ds}.scores.npz")
    assert np.array_equal(z["y"], zn["y"])
    jf = [SC / "judge_qwen3" / f"{ds}_s{k}.npz" for k in range(1, 6)]
    if not all(f.exists() for f in jf):                       # Qwen3-8B judge scores are not in the repo (see README)
        return zn["y"], sh(zn["S_" + KEY]), sh(z["S_head20"][-1]), None
    zs = [np.load(f) for f in jf]
    assert all(np.array_equal(q["ids"], ids) for q in zs)
    return zn["y"], sh(zn["S_" + KEY]), sh(z["S_head20"][-1]), np.stack([q["p_no_m"] for q in zs], 1)


out = {}
JOBS = [(r, d) for r in ("qwen3", "qwen35") for d in ("aime", "fresh")] + [("qwen35", "lexam500"), ("qwen35", "medxpertqa500")]
JOBS = [j for j in JOBS if (SC / "neuron" / f"{j[0]}_{j[1].replace('500', '')}.scores.npz").exists()]
for reader, ds in JOBS:
    raw = [sorted(map(json.loads, open(ROOT / f"out/{ds}_dsv4s{k + 1}_none/raw.jsonl")), key=lambda r: r["id"]) for k in range(NS)]
    NPB = len(raw[0]); ids = np.array([r["id"] for r in raw[0]])
    pred = [[norm(raw[k][i]["pred"]) for k in range(NS)] for i in range(NPB)]
    okk = np.array([[bool(raw[k][i]["correct"]) for k in range(NS)] for i in range(NPB)])
    y, P, PH, J = load(reader, ds, NPB, ids)
    assert np.array_equal(np.asarray(y).reshape(NS, NPB).T.astype(bool), ~okk)
    Wt = {"probe": 1 - P, "head": 1 - PH}
    if J is not None:
        Wt["judge"] = 1 - np.nan_to_num(J, nan=0.5)
    sp = SC / "selfconf" / f"{ds}_verbal.jsonl"
    if sp.exists():
        sc = {(d["sample"], d["id"]): d["conf"] for d in map(json.loads, open(sp))}
        Wt["self"] = np.array([[sc[(k + 1, int(ids[i]))] / 100 for k in range(NS)] for i in range(NPB)])
    T = {"vote": trace(pred, okk, np.ones_like(P), "beta")}
    for s, w_ in Wt.items():
        T[s] = trace(pred, okk, w_, "w")
    # per-problem cost / accuracy at every threshold
    PT = {}
    for s, (M, A) in T.items():
        v = np.unique(M); taus = np.concatenate([[-np.inf], (v[:-1] + v[1:]) / 2, [np.inf]])
        if len(taus) > 400:
            taus = np.concatenate([[-np.inf], np.quantile(M, np.linspace(0, 1, 399)), [np.inf]])
        PT[s] = points(M, A, taus) + (taus,)
    FIX = {"fix_vote": np.stack([T["vote"][1][:, :, k].mean(1) for k in range(NS)], 1), "fix_probe": np.stack([T["probe"][1][:, :, k].mean(1) for k in range(NS)], 1),
           "fix_head": np.stack([T["head"][1][:, :, k].mean(1) for k in range(NS)], 1)}
    KS = np.arange(1, NS + 1.0)

    def stats(rows):
        r = {}
        for s in PT:
            c, a = PT[s][0][rows].mean(0), PT[s][1][rows].mean(0)
            r[s] = at_cost(c, a, GRID)
        for s in FIX:
            r[s] = np.interp(GRID, KS, FIX[s][rows].mean(0))
        return r

    def need(rows):
        c, a = PT["probe"][0][rows].mean(0), PT["probe"][1][rows].mean(0); fv = FIX["fix_vote"][rows].mean(0)
        return np.array([cost_for(c, a, fv[2]), cost_for(c, a, fv[4])])

    al = np.arange(NPB); full = stats(al); nd = need(al)
    bs = np.random.default_rng(0).integers(0, NPB, (NB, NPB))
    B = [stats(b) for b in bs]; NDB = np.array([need(b) for b in bs])
    res = {"n": NPB, "acc_one": float(okk.mean()), "fix_vote": FIX["fix_vote"].mean(0).tolist(), "fix_probe": FIX["fix_probe"].mean(0).tolist(), "fix_head": FIX["fix_head"].mean(0).tolist(),
           "curves": {s: {"cost": PT[s][0].mean(0).tolist(), "acc": PT[s][1].mean(0).tolist()} for s in PT},
           "at_cost": {s: full[s].tolist() for s in full}, "main": {s: float(full[s].mean()) for s in full},
           "need_for_vote3": [float(nd[0])] + np.nanpercentile(NDB[:, 0], [2.5, 97.5]).tolist(),
           "need_for_vote5": [float(nd[1])] + np.nanpercentile(NDB[:, 1], [2.5, 97.5]).tolist(), "need_nan": np.isnan(NDB).mean(0).tolist()}
    print(f"== {reader} {ds}: {NPB} problems, one-solution accuracy {okk.mean():.3f}")
    print("   fixed k=1..5  head-weighted " + " ".join(f"{100 * v:.1f}" for v in res["fix_head"]))
    print("   fixed k=1..5  vote " + " ".join(f"{100 * v:.1f}" for v in res["fix_vote"]) + "   probe-weighted " + " ".join(f"{100 * v:.1f}" for v in res["fix_probe"]))
    print("   accuracy at 1.5/2/2.5/3 samples (mean):")
    for s in full:
        print(f"     {s:10s} " + " ".join(f"{100 * v:5.1f}" for v in full[s]) + f"   ({100 * full[s].mean():.1f})")
    res["diff"] = {}
    for a_, b_ in [("probe", "vote"), ("probe", "fix_probe"), ("probe", "fix_vote"), ("vote", "fix_vote"), ("fix_probe", "fix_vote"), ("probe", "head"), ("fix_probe", "fix_head")] + [("probe", x) for x in ("judge", "self") if x in full]:
        d = np.array([r[a_].mean() - r[b_].mean() for r in B]); v = full[a_].mean() - full[b_].mean()
        res["diff"][f"{a_}-{b_}"] = [float(v), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        print(f"     {a_} - {b_}: {100 * v:+.1f} [{100 * np.percentile(d, 2.5):+.1f},{100 * np.percentile(d, 97.5):+.1f}]")
    for kk in (3, 5):
        d3 = np.array([FIX["fix_probe"][b][:, kk - 1].mean() - FIX["fix_vote"][b][:, kk - 1].mean() for b in bs]); v3 = FIX["fix_probe"][:, kk - 1].mean() - FIX["fix_vote"][:, kk - 1].mean()
        res["diff"][f"fix_probe-fix_vote@k{kk}"] = [float(v3), float(np.percentile(d3, 2.5)), float(np.percentile(d3, 97.5))]
        print(f"     fixed k={kk}: probe-weighted - vote {100 * v3:+.1f} [{100 * np.percentile(d3, 2.5):+.1f},{100 * np.percentile(d3, 97.5):+.1f}]")
    ch, ah = PT["head"][0].mean(0), PT["head"][1].mean(0); res["need_head_vote5"] = cost_for(ch, ah, FIX["fix_vote"].mean(0)[4])
    print(f"   (head probe needs {res['need_head_vote5']:.2f} for vote-of-5)")
    print(f"   samples needed by on-demand probe to match fixed vote-of-3: {nd[0]:.2f} [{res['need_for_vote3'][1]:.2f},{res['need_for_vote3'][2]:.2f}]"
          f"   vote-of-5: {nd[1]:.2f} [{res['need_for_vote5'][1]:.2f},{res['need_for_vote5'][2]:.2f}]  (not reached in {res['need_nan']} of resamples)")
    # robustness: thresholds chosen on training folds
    fold = np.random.default_rng(0).permutation(NPB) % 5; res["crossfit"] = {}
    for s in ("probe", "vote"):
        cst, acc, _ = PT[s]
        for tgt in (2.0, 3.0):
            cc, aa = np.zeros(NPB), np.zeros(NPB)
            for f in range(5):
                tr, te = fold != f, fold == f
                t = np.argmin(np.abs(cst[tr].mean(0) - tgt)); cc[te], aa[te] = cst[te, t], acc[te, t]
            res["crossfit"][f"{s}@{tgt}"] = [float(cc.mean()), float(aa.mean())]
            print(f"   cross-fitted threshold, {s} target {tgt}: {cc.mean():.2f} samples, accuracy {100 * aa.mean():.1f}")
    out[f"{reader}|{ds}"] = res
json.dump(out, open(D / "results" / f"replay_{KEY}.json", "w"), indent=1)
