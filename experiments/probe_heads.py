"""Which attention heads carry the "GPT will be wrong" signal? (ITI-style head probing, no intervention.) Prints only.

1. Prefill Llama on question + GPT steps up to the last step before the answer (same read position as train_probe.py)
   and grab every head's output at that last token (input of o_proj, split into 32 heads x 128 dims).
2. One probe per head on AIME (5-fold CV) -> per-head AUROC.
3. Pick the top-K heads on AIME, concatenate them, train on AIME, test on the fresh set (no selection leakage).

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=1 python -m experiments.probe_heads out/aime_gpt-5.1_none out/fresh_gpt-5.1_none
"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import answer_step, load_crv
from train_probe import clf, cv_scores

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
N_LAYERS, N_HEADS, HEAD_DIM = 32, 32, 128

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()

# o_proj's input at the last token = all heads' outputs of that layer, side by side
grab = {}
for i, layer in enumerate(model.model.layers):
    layer.self_attn.o_proj.register_forward_pre_hook(lambda m, args, i=i: grab.__setitem__(i, args[0][0, -1]))


@torch.no_grad()
def head_feats(d):
    """X: [problems, layers, heads, head_dim] at the pre-answer token; y: 1 = GPT wrong."""
    wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(f"{d}/raw.jsonl"))}
    X, y = [], []
    for e in load_crv(d):
        k = answer_step(e)
        if k == 0:  # answer stated in the first step: nothing to read before it (train_probe.py drops these too)
            continue
        text = e["step_expressions"][k - 1]["formatted_assistant_content_after"]
        model(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda())
        X.append(torch.stack([grab[i] for i in range(N_LAYERS)]).view(N_LAYERS, N_HEADS, HEAD_DIM).float().cpu())
        y.append(wrong[e["expression_id"]])
    return torch.stack(X).numpy(), np.array(y)


Xa, ya = head_feats(sys.argv[1])
Xf, yf = head_feats(sys.argv[2])
groups = np.arange(len(ya))  # one row per problem

# per-head AUROC: CV on AIME, and train-on-AIME -> test-on-fresh
auc_cv = np.zeros((N_LAYERS, N_HEADS))
auc_fresh = np.zeros((N_LAYERS, N_HEADS))
for l in range(N_LAYERS):
    for h in range(N_HEADS):
        auc_cv[l, h] = roc_auc_score(ya, cv_scores(Xa[:, l, h], ya, groups))
        auc_fresh[l, h] = roc_auc_score(yf, clf().fit(Xa[:, l, h], ya).predict_proba(Xf[:, l, h])[:, 1])

print(f"\nAIME n={len(ya)}, fresh n={len(yf)}")
print("\nbest head per layer (AIME CV AUROC):")
print("  ".join(f"L{l}:{auc_cv[l].max():.2f}" for l in range(N_LAYERS)))

order = np.argsort(-auc_cv, axis=None)
print("\ntop 20 heads by AIME CV AUROC   (AUROC on fresh when trained on AIME)")
for idx in order[:20]:
    l, h = divmod(idx, N_HEADS)
    print(f"  L{l:2d} H{h:2d}   AIME {auc_cv[l, h]:.3f}   fresh {auc_fresh[l, h]:.3f}")
print(f"\nsame heads matter on both sets? corr(AIME, fresh) over 1024 heads = "
      f"{np.corrcoef(auc_cv.ravel(), auc_fresh.ravel())[0, 1]:.3f}")

# top-K heads concatenated: selected on AIME only, trained on AIME, tested on fresh; random K as control
rng = np.random.default_rng(0)
flat_a, flat_f = Xa.reshape(len(ya), -1, HEAD_DIM), Xf.reshape(len(yf), -1, HEAD_DIM)
print("\ntop-K heads, train AIME -> test fresh   (reference: L16 residual probe 0.766, entropy 0.717)")
for K in [1, 5, 10, 20, 50, 100]:
    def fresh_auc(heads):
        model_k = clf().fit(flat_a[:, heads].reshape(len(ya), -1), ya)
        return roc_auc_score(yf, model_k.predict_proba(flat_f[:, heads].reshape(len(yf), -1))[:, 1])
    rand = np.mean([fresh_auc(rng.choice(N_LAYERS * N_HEADS, K, replace=False)) for _ in range(5)])
    print(f"  K={K:3d}   top {fresh_auc(order[:K]):.3f}   random {rand:.3f}")
