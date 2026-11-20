import json, sys, numpy as np
from sklearn.metrics import roc_auc_score
Z = np.load(sys.argv[1]); R = {int(r["id"]): r for r in map(json.loads, open(sys.argv[2]))}
ids, y = Z["ids"].astype(int), Z["y"].astype(int)
cat = np.array([R[int(i)]["category"] for i in ids]); ok = np.array([R[int(i)]["pred"] is not None for i in ids])
names = ["head1", "head5", "head20", "neuron20", "neuron128", "neuron512", "neuron2560", "neuron5120", "resid"]
print("answers that could not be parsed (counted wrong):", int((~ok).sum()), "-> excluded below")
print(f"{'subject':11s} n/wrong   " + " ".join(f"{k:>10s}" for k in names))
KN = ["history", "psychology", "biology", "law", "health", "philosophy"]; RS = ["math", "physics", "engineering"]
for c in KN + ["KNOWLEDGE"] + RS + ["REASONING"]:
    m = ok & (np.isin(cat, KN) if c == "KNOWLEDGE" else np.isin(cat, RS) if c == "REASONING" else cat == c)
    print(f"{c:11s} {int(m.sum()):4d}/{int(y[m].sum()):3d} " + " ".join(f"{roc_auc_score(y[m], Z[k][m]):10.3f}" for k in names))
B = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
G = {"K": np.isin(cat, KN) & ok, "R": np.isin(cat, RS) & ok}
for k in ["neuron20", "neuron128", "neuron512", "neuron2560", "neuron5120"]:
    d = []
    for b in B:
        v = [roc_auc_score(y[b][G[g][b]], Z["head20"][b][G[g][b]]) - roc_auc_score(y[b][G[g][b]], Z[k][b][G[g][b]]) for g in "KR"]
        d.append(v + [v[1] - v[0]])
    d = np.array(d); f = lambda j: f"{np.mean(d[:, j]):+.3f} [{np.percentile(d[:, j], 2.5):+.3f},{np.percentile(d[:, j], 97.5):+.3f}]"
    print(f"head20 - {k:11s} knowledge {f(0)}  reasoning {f(1)}  reasoning minus knowledge {f(2)}")
