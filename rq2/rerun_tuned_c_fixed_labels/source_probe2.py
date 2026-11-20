"""Where does the "this answer is wrong" signal come from: the words on the page, the first layer, or later computation?

Input: neuron_feats.npz (extract_neurons.py) + the text of the same solutions (jsonl with id, question, response).
5 folds of problems, seed 0, every score held out; every selection / vectorizer is fit on the training rows only.
  head20, resid                      the probes of the paper
  text_q / text_r / text_qr          TF-IDF (1-2 grams) of question / response / both -> logistic regression (C by inner CV); no reader
  length                             log lengths of question and response, lines, share of digits
  headL<l>                           all heads of layer l (4096 inputs); layer 0 = weighted sum of token embeddings, no context yet
  neuronL<l>                         the 2560 best neurons of layer l (ranked on training rows)
  a&b                                second-stage logistic regression on the two held-out scores (5 folds of problems, seed 1)
With several solutions per problem (several --dirs) also the within-problem AUROC (score minus the problem's mean score).
Usage: python source_probe.py --code . --dirs out/aime_gpt-5.1_none --text lab_text/aime.jsonl --layer 32 --out src_aime.json
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--text", nargs="+", required=True, help="one jsonl per dir, same order")
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--group_key", default=None, help="field of the text file to group folds by (LEXam: dataset_id)")
ap.add_argument("--neuron_layers", type=int, nargs="+", default=[0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 35])
ap.add_argument("--K", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=6)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--raw", default=None, help="raw.jsonl with the current labels (correct) and, optionally, the group key")
args = ap.parse_args()
sys.path.insert(0, args.code)
from train_probe import clf  # noqa: E402

t0 = time.time()
F32 = np.float32


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


Z = [np.load(Path(d) / "neuron_feats.npz") for d in args.dirs]
layers = [int(l) for l in Z[0]["layers"]]
NN = np.concatenate([z["N"] for z in Z])
XH = np.concatenate([z["XH"] for z in Z])
XR = np.concatenate([z["XR"][:, layers.index(args.layer)] for z in Z]).astype(F32)
y = np.concatenate([z["y"] for z in Z]).astype(int)
ids = np.concatenate([z["ids"] for z in Z]).astype(int)
n, NL, NU = NN.shape
NH = XH.shape[1]
HPL = NH // NL
Q, R, G = [], [], []
for z, tf in zip(Z, args.text):
    T = {int(r["id"]): r for r in map(json.loads, open(tf))}
    for i, yy in zip(z["ids"].astype(int), z["y"].astype(int)):
        r = T[int(i)]
        assert args.raw or int(not (r["correct"] in (True, "True", "true", 1))) == yy, (tf, i)
        Q.append(str(r.get("question", "")))
        R.append(str(r.get("response", "")))
        G.append(r[args.group_key] if args.group_key else int(i))
Q, R = np.array(Q, object), np.array(R, object)
if args.raw:
    _raw = {int(r["id"]): r for r in map(json.loads, open(args.raw))}
    _y = np.array([int(not _raw[int(i)]["correct"]) for i in ids])
    print(f"labels replaced from {args.raw}: {int((_y != y).sum())} differ", flush=True)
    y = _y
    assert all(str(_raw[int(i)].get("response", "")) == r_ for i, r_ in zip(ids, R)), "text file and raw file hold different responses"
g = np.unique(np.array(G), return_inverse=True)[1]
multi = len(Z) > 1
ug = np.unique(g)
yg = np.array([int(round(y[g == u].mean())) for u in ug])
log(f"{' '.join(Path(d).name for d in args.dirs)}: {n} solutions of {len(ug)} groups, {y.mean():.3f} wrong, text matched")


def fs(Xtr, ytr, Xte):
    return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def col_auc(X, yy):
    r = np.argsort(np.argsort(X, axis=0), axis=0).astype(np.float64) + 1
    n1 = yy.sum()
    return (r[yy == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))


def tfidf(tr, te, cols):
    A, B = [], []
    for c in cols:
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300000, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        A.append(v.fit_transform(c[tr]))
        B.append(v.transform(c[te]))
    m = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc",
                             class_weight="balanced", max_iter=3000, n_jobs=args.jobs).fit(hstack(A).tocsr(), y[tr])
    return m.predict_proba(hstack(B).tocsr())[:, 1]


def lens(rows):
    f = [[np.log1p(len(q)), np.log1p(len(r)), np.log1p(r.count("\n")), sum(ch.isdigit() for ch in r) / max(len(r), 1)] for q, r in zip(Q[rows], R[rows])]
    return np.array(f, F32)


S = {}


def put(k, te, v):
    S.setdefault(k, np.zeros(n))[te] = v


for f, (trg, teg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(ug, yg)):
    tr, te = np.where(np.isin(g, ug[trg]))[0], np.where(np.isin(g, ug[teg]))[0]
    ia, ib = next(StratifiedGroupKFold(2, shuffle=True, random_state=args.seed).split(tr, y[tr], g[tr]))
    a, b = tr[ia], tr[ib]
    put("resid", te, fs(XR[tr], y[tr], XR[te]))
    hs = Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(lambda j: roc_auc_score(y[b], fs(XH[a, j].astype(F32), y[a], XH[b, j].astype(F32))))(j) for j in range(NH))
    top = np.argsort(hs)[::-1][:args.K]
    hh = lambda r, idx: XH[r][:, idx].astype(F32).reshape(len(r), -1)  # noqa: E731
    put("head20", te, fs(hh(tr, top), y[tr], hh(te, top)))
    for k, cols in (("text_q", [Q]), ("text_r", [R]), ("text_qr", [Q, R])):
        put(k, te, tfidf(tr, te, cols))
    put("length", te, make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(lens(tr), y[tr]).predict_proba(lens(te))[:, 1])
    out = Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(lambda l: fs(hh(tr, np.arange(l * HPL, (l + 1) * HPL)), y[tr], hh(te, np.arange(l * HPL, (l + 1) * HPL))))(l) for l in range(NL))
    for l in range(NL):
        put(f"headL{l}", te, out[l])
    for l in args.neuron_layers:
        Xl = NN[:, l].astype(F32)
        sel = np.argsort(np.abs(col_auc(Xl[tr], y[tr]) - 0.5))[::-1][:2560]
        put(f"neuronL{l}", te, fs(Xl[tr][:, sel], y[tr], Xl[te][:, sel]))
    log(f"fold {f} done")


def stage2(p, q):
    """Held-out second-stage combination of two held-out scores."""
    lg = lambda s: np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))  # noqa: E731
    X, out = np.c_[lg(S[p]), lg(S[q])], np.zeros(n)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(X, y, g):
        out[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


for p, q in (("head20", "text_qr"), ("head20", "headL0"), ("headL0", "text_qr"), ("text_q", "text_r")):
    S[f"{p}&{q}"] = stage2(p, q)
np.savez(Path(args.out).with_suffix(".scores.npz"), ids=ids, g=g, y=y, **{k.replace("&", "_and_"): v for k, v in S.items()})
rows = [np.where(g == u)[0] for u in ug]
mixed = np.array([0 < y[r].sum() < len(r) for r in rows])
BG = [gi for gi in np.random.default_rng(0).integers(0, len(ug), (args.boot, len(ug))) if len(set(yg[gi])) == 2]


def metrics(s, gi):
    idx = np.concatenate([rows[i] for i in gi])
    out = {"pooled": roc_auc_score(y[idx], s[idx])}
    if multi:
        mi = [i for i in gi if mixed[i]]
        out["within"] = roc_auc_score(np.concatenate([y[rows[i]] for i in mi]), np.concatenate([s[rows[i]] - s[rows[i]].mean() for i in mi]))
    return out


def summary(a, b=None):
    al = np.arange(len(ug))
    full, fb = metrics(S[a], al), (metrics(S[b], al) if b else None)
    bs = {k: [] for k in full}
    for gi in BG:
        m_, mb = metrics(S[a], gi), (metrics(S[b], gi) if b else None)
        for k in full:
            bs[k].append(m_[k] - (mb[k] if b else 0))
    return {k: [float(full[k] - (fb[k] if b else 0)), float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] for k in full}


def wcorr(p, q):
    return float(np.mean([spearmanr(S[p][y == c], S[q][y == c]).correlation for c in (0, 1)]))


main = ["resid", "head20", "headL0", "neuronL0", "text_qr", "text_q", "text_r", "length",
        "head20&text_qr", "head20&headL0", "headL0&text_qr", "text_q&text_r"]
res = {"dirs": args.dirs, "n": int(n), "groups": int(len(ug)), "layer": args.layer, "methods": {}, "diff": {}, "corr": {}, "curve": {}}
for k in main:
    res["methods"][k] = summary(k)
    log(f"{k:18s} " + "  ".join(f"{m_} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for m_, v in res["methods"][k].items()))
for p, q in (("head20", "text_qr"), ("head20&text_qr", "head20"), ("head20&text_qr", "text_qr"), ("head20", "headL0"),
             ("head20&headL0", "head20"), ("headL0", "text_qr"), ("headL0&text_qr", "headL0"), ("text_r", "text_q"), ("text_qr", "text_q"),
             ("head20", "text_r"), ("head20", "length")):
    res["diff"][f"{p} - {q}"] = summary(p, q)
    log(f"diff {p} - {q}: " + "  ".join(f"{m_} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for m_, v in res["diff"][f"{p} - {q}"].items()))
for p, q in (("head20", "text_qr"), ("head20", "headL0"), ("headL0", "text_qr"), ("head20", "text_q"), ("head20", "text_r"), ("head20", "resid")):
    res["corr"][f"{p} ~ {q}"] = wcorr(p, q)
    log(f"within-class Spearman {p} ~ {q}: {res['corr'][f'{p} ~ {q}']:.2f}")
al = np.arange(len(ug))
res["curve"]["head"] = [{k: float(v) for k, v in metrics(S[f"headL{l}"], al).items()} for l in range(NL)]
res["curve"]["neuron"] = {str(l): {k: float(v) for k, v in metrics(S[f"neuronL{l}"], al).items()} for l in args.neuron_layers}
for m_ in res["curve"]["head"][0]:
    log(f"curve {m_:6s} heads of layer 0..{NL - 1}: " + " ".join(f"{r[m_]:.2f}" for r in res["curve"]["head"]))
    log(f"curve {m_:6s} neurons of layers {args.neuron_layers}: " + " ".join(f"{r[m_]:.2f}" for r in res["curve"]["neuron"].values()))
h20 = metrics(S["head20"], al)["pooled"]
res["first_layer_within_0.01"] = next((l for l in range(NL) if res["curve"]["head"][l]["pooled"] >= h20 - 0.01), None)
log(f"first layer whose heads are within 0.01 of head20 ({h20:.3f}): {res['first_layer_within_0.01']}")
json.dump(res, open(args.out, "w"), indent=1)
log("SOURCE_DONE")
