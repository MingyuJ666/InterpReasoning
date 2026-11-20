"""Do heads and neurons differ by error type? Uses held-out scores (unit_sweep.py .scores.npz) and error-type labels (label_err.py).
For each type T: AUROC of 'wrong with type T' against all correct solutions of the same dataset.
gap(T) = AUROC_head(T) - AUROC_neuron(T). Prediction of "heads = reasoning, neurons = knowledge": gap(reasoning) > gap(knowledge).
Usage: python errtype_eval.py <dataset> <scores.npz> <labels.jsonl> [raw.jsonl for MedXpertQA question_type]
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

name, Z = sys.argv[1], np.load(sys.argv[2])
lab = {int(json.loads(l)["id"]): json.loads(l)["type"] for l in open(sys.argv[3])}
ids, y = Z["ids"].astype(int), Z["y"].astype(int)
typ = np.array([lab.get(int(i), "none") if w else "right" for i, w in zip(ids, y)])
rng = np.random.default_rng(0)
B = rng.integers(0, len(y), (2000, len(y)))
print(f"== {name}: {len(y)} solutions; right {int((typ == 'right').sum())}, knowledge {int((typ == 'knowledge').sum())}, "
      f"reasoning {int((typ == 'reasoning').sum())}, other {int((typ == 'other').sum())}, unlabelled wrong {int((typ == 'none').sum())}")


def auc(s, t, idx=None):
    tt, ss = (typ, s) if idx is None else (typ[idx], s[idx])
    m = (tt == "right") | (tt == t)
    return roc_auc_score((tt[m] == t).astype(int), ss[m])


H = "head20"
print(f"   {'probe':12s} knowledge  reasoning")
for k in [H, "head5", "resid"] + [f for f in Z.files if f.startswith("neuron")]:
    print(f"   {k:12s} {auc(Z[k], 'knowledge'):.3f}      {auc(Z[k], 'reasoning'):.3f}")
for k in [f for f in Z.files if f.startswith("neuron")]:
    gk, gr = auc(Z[H], "knowledge") - auc(Z[k], "knowledge"), auc(Z[H], "reasoning") - auc(Z[k], "reasoning")
    bs = []
    for b in B:
        try:
            bs.append([auc(Z[H], "knowledge", b) - auc(Z[k], "knowledge", b), auc(Z[H], "reasoning", b) - auc(Z[k], "reasoning", b)])
        except ValueError:
            pass
    bs = np.array(bs)
    d = bs[:, 1] - bs[:, 0]
    print(f"   head20 - {k:11s} on knowledge {gk:+.3f} [{np.percentile(bs[:, 0], 2.5):+.3f},{np.percentile(bs[:, 0], 97.5):+.3f}]  "
          f"on reasoning {gr:+.3f} [{np.percentile(bs[:, 1], 2.5):+.3f},{np.percentile(bs[:, 1], 97.5):+.3f}]  "
          f"reasoning minus knowledge {gr - gk:+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]")
if len(sys.argv) > 4:  # MedXpertQA's own label of each question: Reasoning vs Understanding
    qt = {int(r["id"]): r.get("question_type") for r in map(json.loads, open(sys.argv[4]))}
    q = np.array([qt.get(int(i)) for i in ids])
    print("   by the dataset's own question type (AUROC wrong vs right inside each type):")
    for k in [H, "resid"] + [f for f in Z.files if f.startswith("neuron")]:
        print(f"   {k:12s} " + "  ".join(f"{t} {roc_auc_score(y[q == t], Z[k][q == t]):.3f} (n={int((q == t).sum())})" for t in ("Understanding", "Reasoning")))
    for k in ("neuron512", "neuron2560", "neuron5120"):
        d = []
        for b in B:
            v = [roc_auc_score(y[b][q[b] == t], Z[H][b][q[b] == t]) - roc_auc_score(y[b][q[b] == t], Z[k][b][q[b] == t]) for t in ("Understanding", "Reasoning")]
            d.append(v + [v[1] - v[0]])
        d = np.array(d)
        print(f"   head20 - {k}: Understanding {np.mean(d[:, 0]):+.3f} [{np.percentile(d[:, 0], 2.5):+.3f},{np.percentile(d[:, 0], 97.5):+.3f}]  "
              f"Reasoning {np.mean(d[:, 1]):+.3f} [{np.percentile(d[:, 1], 2.5):+.3f},{np.percentile(d[:, 1], 97.5):+.3f}]  "
              f"Reasoning minus Understanding {np.mean(d[:, 2]):+.3f} [{np.percentile(d[:, 2], 2.5):+.3f},{np.percentile(d[:, 2], 97.5):+.3f}]")
