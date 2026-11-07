"""Which attention heads carry the "GPT will be wrong" signal? (ITI-style head probing, no intervention.) Prints only.

1. Prefill Llama on question + all GPT steps, answer included (same read position as train_probe.py)
   and grab every head's output at the last token (input of o_proj, split into 32 heads x 128 dims).
2. One probe per head on set A (5-fold CV) -> per-head AUROC.
3. Top-K heads concatenated, 5-fold CV on A; heads are picked inside each training fold, so no selection leakage.
4. Optional set B: pick the top-K heads on A, train on A, test on B.

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=1 python -m experiments.probe_heads out/omnimath_gpt-5.1_none                          # A only
  CUDA_VISIBLE_DEVICES=1 python -m experiments.probe_heads out/aime_gpt-5.1_none out/fresh_gpt-5.1_none  # A -> B
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import load_crv
from train_probe import clf, cv_scores

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
N_LAYERS, N_HEADS, HEAD_DIM = 32, 32, 128
K_HEADS = [5, 10, 20, 30, 50, 100]  # top-K sizes tried, both in A-CV and A -> B

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()

# o_proj's input at the last token = all heads' outputs of that layer, side by side
grab = {}
for i, layer in enumerate(model.model.layers):
    layer.self_attn.o_proj.register_forward_pre_hook(lambda m, args, i=i: grab.__setitem__(i, args[0][0, -1]))


@torch.no_grad()
def head_feats(d):
    """X: [problems, layers, heads, head_dim] at the trajectory's last token; y: 1 = GPT wrong."""
    wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(f"{d}/raw.jsonl"))}
    X, y = [], []
    for e in load_crv(d):
        if not e["step_expressions"]:
            continue
        text = e["step_expressions"][-1]["formatted_assistant_content_after"]
        model.model(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda())  # skip lm_head
        X.append(torch.stack([grab[i] for i in range(N_LAYERS)]).view(N_LAYERS, N_HEADS, HEAD_DIM).float().cpu())
        y.append(wrong[e["expression_id"]])
    return torch.stack(X).numpy(), np.array(y)


def rank_heads(X, y):
    """Heads ordered best-first: fit each head's probe on one half of (X, y), AUROC on the other half."""
    tr, te = next(StratifiedKFold(2, shuffle=True, random_state=0).split(X, y))
    auc = [roc_auc_score(y[te], clf().fit(X[tr, l, h], y[tr]).predict_proba(X[te, l, h])[:, 1])
           for l in range(N_LAYERS) for h in range(N_HEADS)]
    return np.argsort(auc)[::-1]


def cat(X, heads):
    """Concatenate the chosen heads (flat index l * N_HEADS + h) into one feature vector."""
    return X.reshape(len(X), -1, HEAD_DIM)[:, heads].reshape(len(X), -1)


Xa, ya = head_feats(sys.argv[1])
name_a = Path(sys.argv[1]).name
groups = np.arange(len(ya))  # one row per problem

# per-head AUROC, 5-fold CV on set A
auc_cv = np.array([[roc_auc_score(ya, cv_scores(Xa[:, l, h], ya, groups)) for h in range(N_HEADS)]
                   for l in range(N_LAYERS)])
print(f"\n{name_a}: n={len(ya)}, {ya.mean():.1%} wrong")
print("\nbest head per layer (CV AUROC):")
print("  ".join(f"L{l}:{auc_cv[l].max():.2f}" for l in range(N_LAYERS)))
order = np.argsort(-auc_cv, axis=None)
print("\ntop 20 heads by CV AUROC")
for idx in order[:20]:
    l, h = divmod(idx, N_HEADS)
    print(f"  L{l:2d} H{h:2d}   {auc_cv[l, h]:.3f}")

# top-K heads within set A: heads chosen inside each training fold only (no leakage); random K as control
rng = np.random.default_rng(0)
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xa[:, 0, 0], ya))
fold_order = [rank_heads(Xa[tr], ya[tr]) for tr, _ in folds]
print(f"\ntop-K heads, 5-fold CV on {name_a} (heads picked inside each training fold)")
for K in K_HEADS:
    def cv_auc(pick):
        s = np.zeros(len(ya))
        for (tr, te), o in zip(folds, fold_order):
            heads = pick(o)
            s[te] = clf().fit(cat(Xa[tr], heads), ya[tr]).predict_proba(cat(Xa[te], heads))[:, 1]
        return roc_auc_score(ya, s)
    rand = np.mean([cv_auc(lambda o: rng.choice(N_LAYERS * N_HEADS, K, replace=False)) for _ in range(5)])
    print(f"  K={K:3d}   top {cv_auc(lambda o: o[:K]):.3f}   random {rand:.3f}")

# optional set B: heads chosen and trained on A, tested on B
if len(sys.argv) > 2:
    Xb, yb = head_feats(sys.argv[2])
    name_b = Path(sys.argv[2]).name
    auc_b = np.array([[roc_auc_score(yb, clf().fit(Xa[:, l, h], ya).predict_proba(Xb[:, l, h])[:, 1])
                       for h in range(N_HEADS)] for l in range(N_LAYERS)])
    print(f"\n{name_b}: n={len(yb)}, {yb.mean():.1%} wrong")
    print(f"same heads matter on both sets? corr over 1024 heads = {np.corrcoef(auc_cv.ravel(), auc_b.ravel())[0, 1]:.3f}")
    print(f"\ntop-K heads, train {name_a} -> test {name_b}")
    for K in K_HEADS:
        def b_auc(heads):
            return roc_auc_score(yb, clf().fit(cat(Xa, heads), ya).predict_proba(cat(Xb, heads))[:, 1])
        rand = np.mean([b_auc(rng.choice(N_LAYERS * N_HEADS, K, replace=False)) for _ in range(5)])
        print(f"  K={K:3d}   top {b_auc(order[:K]):.3f}   random {rand:.3f}")
