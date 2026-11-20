"""Heads vs neurons by the benchmark's own question type. Inside each type: AUROC of 'this solution is wrong'.
gap(type) = AUROC_head20 - AUROC_neuronK. Prediction of "heads = reasoning, neurons = knowledge": gap is larger on the
reasoning type than on the knowledge type.
Usage: python qtype_eval.py <scores.npz> <raw.jsonl> <field> <knowledge value> <reasoning value>
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

Z = np.load(sys.argv[1])
field, KV, RV = sys.argv[3], sys.argv[4], sys.argv[5]
qt = {int(r["id"]): r.get(field) for r in map(json.loads, open(sys.argv[2]))}
ids, y = Z["ids"].astype(int), Z["y"].astype(int)
q = np.array([qt.get(int(i)) for i in ids])
B = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
H = "head20"
for t in (KV, RV):
    print(f"{t}: {int((q == t).sum())} solutions, {int(y[q == t].sum())} wrong ({y[q == t].mean():.1%})")
names = [H, "head5", "resid"] + [f for f in Z.files if f.startswith("neuron")]
print(f"   {'probe':12s} {KV:>12s} {RV:>12s}")
for k in names:
    print(f"   {k:12s} {roc_auc_score(y[q == KV], Z[k][q == KV]):12.3f} {roc_auc_score(y[q == RV], Z[k][q == RV]):12.3f}")


def a(k, t, b):
    m = q[b] == t
    return roc_auc_score(y[b][m], Z[k][b][m])


for k in [f for f in Z.files if f.startswith("neuron")]:
    d = []
    for b in B:
        try:
            v = [a(H, t, b) - a(k, t, b) for t in (KV, RV)]
            d.append(v + [v[1] - v[0]])
        except ValueError:
            pass
    d = np.array(d)
    full = [roc_auc_score(y[q == t], Z[H][q == t]) - roc_auc_score(y[q == t], Z[k][q == t]) for t in (KV, RV)]
    pc = lambda j: f"[{np.percentile(d[:, j], 2.5):+.3f},{np.percentile(d[:, j], 97.5):+.3f}]"  # noqa: E731
    print(f"   head20 - {k:11s} {KV} {full[0]:+.3f} {pc(0)}  {RV} {full[1]:+.3f} {pc(1)}  {RV} minus {KV} {full[1] - full[0]:+.3f} {pc(2)}")
