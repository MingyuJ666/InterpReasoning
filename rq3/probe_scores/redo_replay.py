"""Interrupt-and-redo replay with several independent solutions per problem (no API).
A redo = the next independent solution of the same problem. The reader checks a solution at 10%, ..., 90% of its steps and
stops it at the first point whose level u <= a (u = share of the training folds' correct solutions scoring at least as
high, cross-fitted); a stopped solution costs the tokens generated so far. After 4 redos the last solution is accepted.
Gates: head20, resid, text (TF-IDF of the prefix), length, qonly (head20 at 0%), random, fullread (head20 after the whole
solution; costs the whole solution). References: single, majority vote of 3 / 5, pass@5.
Usage (cwd = reader code dir): python redo_replay.py out/aime_dsv4s1_none ... out/aime_dsv4s5_none --out redo_aime.json
"""
import argparse
import importlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=20)
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()
sys.path.insert(0, ".")
mod = importlib.import_module("experiments.probe_head_step")
from train_probe import clf  # noqa: E402
from extract.gen_traj import load_crv  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

t0 = time.time()
F32 = np.float32
FR = list(mod.FRACS)
P = len(FR)                                              # points 0..P-1 before the answer; index P = whole solution
NS = len(args.dirs)


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


tok = AutoTokenizer.from_pretrained(mod.MODEL)
H, R, Y, G, POS, TXT, PRED = [], [], [], [], [], [], []
for d in map(Path, args.dirs):
    f = np.load(d / "head_step_feats.npz")
    raw = {r["id"]: r for r in map(json.loads, open(d / "raw.jsonl"))}
    pos, txt, eids = [], [], []
    for e in load_crv(d):
        enc, p_, _ = mod.read_positions(tok, e)
        if p_ is None:
            continue
        full = e["step_expressions"][-1]["formatted_assistant_content_after"]
        off = enc["offset_mapping"][0]
        pos.append(p_)
        txt.append([full[:int(off[t, 1])] for t in p_[:P]])
        eids.append(e["expression_id"])
    assert np.array_equal(np.array(eids), f["ids"])
    H.append(f["heads"].reshape(P + 1, len(eids), -1, mod.HEAD_DIM))
    R.append(f["resid"][:P])
    Y.append(f["y"].astype(int))
    G.append(f["ids"])
    POS.append(np.array(pos))
    TXT += txt
    PRED += [str(raw[i].get("pred")) for i in eids]
    log(f"loaded {d.name}: {len(eids)} solutions")
ids0 = G[0]
assert all(np.array_equal(g_, ids0) for g_ in G), "the dirs must hold the same problems in the same order"
NPB = len(ids0)
heads, resid = np.concatenate(H, 1), np.concatenate(R, 1)
del H, R
y, g, pos = np.concatenate(Y), np.concatenate(G), np.concatenate(POS)
n = len(y)
lens = np.log1p(pos[:, :P] - pos[:, :1] + 1)[..., None]
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{n} solutions of {len(ug)} problems, {y.mean():.1%} wrong, {heads.shape[2]} heads, {resid.shape[2]} residual layers kept")


def fit_lr(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def fit_text(ttr, ytr, tte, C=None):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=200000)
    A, B = v.fit_transform(ttr), v.transform(tte)
    if C is None:
        m = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], cv=3, max_iter=2000, class_weight="balanced", scoring="roc_auc").fit(A, ytr)
        return m.predict_proba(B)[:, 1], float(m.C_[0])
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(A, ytr).predict_proba(B)[:, 1], C


def level(inner, ytr, s):
    c = np.sort(inner[ytr == 0])
    return 1 - np.searchsorted(c, s, side="left") / len(c)


def rank(blocks, ytr, gtr):
    a, b = next(StratifiedGroupKFold(2, shuffle=True, random_state=0).split(ytr, ytr, gtr))
    au = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(lambda X: roc_auc_score(ytr[b], fit_lr(X[a], ytr[a], X[b])))(X) for X in blocks)
    return np.argsort(au)[::-1]


folds = []
for trg, teg in StratifiedKFold(5, shuffle=True, random_state=0).split(ug, yg):
    folds.append((np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]))
M = ["head20", "resid", "length", "text"]
S = {m: np.zeros((P + 1, n)) for m in M}
U = {m: np.ones((P + 1, n)) for m in M}
for p in range(P + 1):
    for tr, te in folds:
        ytr, gtr = y[tr], g[tr]
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(ytr, ytr, gtr))
        Htr = heads[p][tr].astype(F32)
        top = rank([Htr[:, j] for j in range(Htr.shape[1])], ytr, gtr)[:args.K]
        feats = {"head20": (Htr[:, top].reshape(len(tr), -1), heads[p][te][:, top].astype(F32).reshape(len(te), -1))}
        del Htr
        if p < P:
            Rtr = resid[p][tr].astype(F32)
            bl = rank([Rtr[:, l] for l in range(Rtr.shape[1])], ytr, gtr)[0]
            feats["resid"] = (Rtr[:, bl], resid[p][te][:, bl].astype(F32))
            feats["length"] = (lens[tr, p], lens[te, p])
        for m, (A, B) in feats.items():
            S[m][p, te] = fit_lr(A, ytr, B)
            cf = np.zeros(len(tr))
            for a_, b_ in inner:
                cf[b_] = fit_lr(A[a_], ytr[a_], A[b_])
            U[m][p, te] = level(cf, ytr, S[m][p, te])
        if p < P:
            ttr, tte = [TXT[i][p] for i in tr], [TXT[i][p] for i in te]
            S["text"][p, te], C = fit_text(ttr, ytr, tte)
            cf = np.zeros(len(tr))
            for a_, b_ in inner:
                cf[b_], _ = fit_text([ttr[i] for i in a_], ytr[a_], [ttr[i] for i in b_], C)
            U["text"][p, te] = level(cf, ytr, S["text"][p, te])
    log(f"point {'answer' if p == P else FR[p]}: AUROC " + "  ".join(f"{m} {roc_auc_score(y, S[m][p]):.3f}" for m in M if p < P or m == "head20"))
np.savez(Path(args.out).with_suffix(".scores.npz"), y=y, ids=g, pos=pos, **{f"S_{m}": S[m] for m in M}, **{f"U_{m}": U[m] for m in M})

# ---- replay. Arrays [problems, samples, ...]; rows are ordered dir by dir with identical problem order
sh = lambda a: a.reshape(NS, NPB, *a.shape[1:]).swapaxes(0, 1)  # noqa: E731
ok = 1 - sh(y)                                                   # [NPB, NS] 1 = correct
tk = sh((pos[:, :P + 1] - pos[:, :1]).astype(float))             # tokens generated up to each point; [:, :, P] = whole solution
base = tk[:, :, P].mean()                                        # tokens of one whole solution, on average
rng = np.random.default_rng(0)
UG = {m: sh(U[m][1:P].T) for m in M}                             # [NPB, NS, P-1] levels at 10% .. 90%
UG["qonly"] = np.repeat(sh(U["head20"][0])[:, :, None], P - 1, 2)
UG["random"] = rng.random((NPB, NS, P - 1))
UF = sh(U["head20"][P])                                          # level after the whole solution
GATES = ["head20", "resid", "text", "length", "qonly", "random", "fullread"]
GRID = np.concatenate([[-1.0], np.geomspace(0.002, 0.9, 70)])
BUDGETS = [1.25, 1.5, 2.0]


def replay(gate, a):
    """Per problem: accuracy and tokens, averaged over the NS rotations of the sample order."""
    acc, cost = np.zeros(NPB), np.zeros(NPB)
    for r in range(NS):
        alive = np.ones(NPB, bool)
        for j in range(NS):
            k = (r + j) % NS
            if gate == "fullread":
                stop, spent = UF[:, k] <= a, tk[:, k, P]
            else:
                hit = UG[gate][:, k] <= a
                stop = hit.any(1)
                spent = np.where(stop, tk[:, k, 1:P][np.arange(NPB), hit.argmax(1)], tk[:, k, P])
            if j == NS - 1:
                stop, spent = np.zeros(NPB, bool), tk[:, k, P]
            cost += alive * spent
            acc += alive * ~stop * ok[:, k]
            alive &= stop
    return acc / NS, cost / NS / base


RP = {m: [replay(m, a) for a in GRID] for m in GATES}
predg = np.array(PRED, dtype=object).reshape(NS, NPB).T


def vote(kk):
    out = np.zeros(NPB)
    for r in range(NS):
        ks = [(r + j) % NS for j in range(kk)]
        for i in range(NPB):
            top = Counter(predg[i, ks]).most_common(1)[0][0]
            out[i] += ok[i, next(k for k in ks if predg[i, k] == top)]
    return out / NS


REF = {"single": (ok.mean(1), np.ones(NPB)), "vote3": (vote(3), np.full(NPB, 3.0)), "vote5": (vote(NS), np.full(NPB, float(NS))),
       "pass@5": (ok.max(1).astype(float), np.full(NPB, float(NS)))}


def pick(m, idx, budget):
    """Operating point with the largest spend within the budget."""
    best = None
    for (acc, cost), a in zip(RP[m], GRID):
        c = cost[idx].mean()
        if c <= budget and (best is None or c >= best[1]):
            best = (acc[idx].mean(), c, a)
    return best


al = np.arange(NPB)
BS = np.random.default_rng(1).integers(0, NPB, (args.boot, NPB))
res = {"dirs": args.dirs, "problems": int(NPB), "samples": NS, "wrong": float(y.mean()), "tokens_per_solution": float(base),
       "auroc_head20": [float(roc_auc_score(y, S["head20"][p])) for p in range(P + 1)], "ref": {}, "gate": {}, "diff": {}}
for k, (acc, cost) in REF.items():
    b = [acc[i].mean() for i in BS]
    res["ref"][k] = [float(acc.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(cost.mean())]
    log(f"reference {k:7s} accuracy {acc.mean():.3f} [{res['ref'][k][1]:.3f},{res['ref'][k][2]:.3f}]  cost {cost.mean():.2f}")
for B in BUDGETS:
    full = {m: pick(m, al, B) for m in GATES}
    boot = {m: np.array([pick(m, i, B)[0] for i in BS]) for m in GATES}
    sb = np.array([REF["single"][0][i].mean() for i in BS])
    for m in GATES:
        acc, c, a = full[m]
        res["gate"][f"{m}@{B}"] = {"accuracy": float(acc), "ci": [float(np.percentile(boot[m], 2.5)), float(np.percentile(boot[m], 97.5))], "cost": float(c), "a": float(a)}
        d1 = boot[m] - sb
        line = f"budget {B:.2f} {m:8s} accuracy {acc:.3f}  cost {c:.2f} | minus single {acc - REF['single'][0].mean():+.3f} [{np.percentile(d1, 2.5):+.3f},{np.percentile(d1, 97.5):+.3f}]"
        res["diff"][f"{m}-single@{B}"] = [float(acc - REF["single"][0].mean()), float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]
        if m != "head20":
            d2 = boot["head20"] - boot[m]
            res["diff"][f"head20-{m}@{B}"] = [float(full["head20"][0] - acc), float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]
            line += f" | head20 minus it {full['head20'][0] - acc:+.3f} [{np.percentile(d2, 2.5):+.3f},{np.percentile(d2, 97.5):+.3f}]"
        log(line)
res["curve"] = {m: [[float(c.mean()), float(a_.mean())] for a_, c in RP[m]] for m in GATES}
json.dump(res, open(args.out, "w"), indent=1)
log("REDO_DONE")
