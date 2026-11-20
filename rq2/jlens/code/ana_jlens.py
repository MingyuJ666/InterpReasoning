"""AUROC of the pre-registered J-lens scores. Usage: python ana_jlens.py <out_dir>/jlens_step.npz <tokenizer name>"""
import sys, numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer
f = np.load(sys.argv[1], allow_pickle=True); tok = AutoTokenizer.from_pretrained(sys.argv[2])
T, LSE, y = f["tok"], f["lse"], f["y"]                 # T [2, P, n, L, ntok], LSE [2, P, n, L]
nW, nR, nH = f["set_sizes"]; W, R, H = slice(0, nW), slice(nW, nW + nR), slice(nW + nR, nW + nR + nH)
labels = [f"{x:.1f}" for x in f["fracs"]] + ["answer"]; P, n, L = T.shape[1:4]
S = {"S1 wrong-right": logsumexp(T[..., W], -1) - logsumexp(T[..., R], -1),
     "S2 logP(wrong)": logsumexp(T[..., W], -1) - LSE, "S3 logP(hesitate)": logsumexp(T[..., H], -1) - LSE}
boot = np.random.default_rng(1).integers(0, n, (1000, n))
def ci(s):
    a = [roc_auc_score(y[b], s[b]) for b in boot]; return roc_auc_score(y, s), *np.percentile(a, [2.5, 97.5])
MID = L // 2
print(f"n={n}, {y.mean():.1%} wrong, layers={L}, mid layer={MID}\n")
for m, mode in enumerate(["Jacobian lens", "logit lens"]):
    print(f"== {mode}")
    for name, s in S.items():
        print(f"  {name}")
        for p in [0, 5, 9, 10]:
            auc = np.array([roc_auc_score(y, s[m, p, :, l]) for l in range(L)])
            mid = ci(s[m, p, :, MID]); best = auc.argmax()
            print(f"    {labels[p]:>6s}  L{MID} {mid[0]:.3f} [{mid[1]:.3f},{mid[2]:.3f}]   best L{best} {auc[best]:.3f}"
                  f"   final {auc[-1]:.3f}   per-layer: " + " ".join(f"{a:.2f}" for a in auc[::4]))
    # tiny LR on all pre-registered token logits (centred by lse), per layer, 5-fold
    print("  LR on token logits (5-fold CV), answer point: " + " ".join(
        f"L{l}:{roc_auc_score(y, cv(T[m, 10, :, l] - LSE[m, 10, :, l, None], y)):.2f}" for l in range(0, L, 4))
        if (cv := lambda X, y: np.concatenate([__import__('sklearn.linear_model', fromlist=['x']).LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced').fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)]) [np.argsort(np.concatenate([te for _, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)]))]) else "")
print("\n== what the Jacobian lens reads at the answer point, mid layer, first 6 wrong / 6 right problems")
for lab, sel in [("WRONG", np.where(y == 1)[0][:6]), ("RIGHT", np.where(y == 0)[0][:6])]:
    for i in sel:
        print(f"  {lab} {f['ids'][i]}: " + " | ".join(tok.decode([t]) for t in f["top_id"][0, 10, i, MID]))
