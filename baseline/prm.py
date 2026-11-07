"""Baseline: score GPT's steps with Qwen2.5-Math-PRM-7B (vLLM).
Writes <dir>/prm_scores.jsonl ({id, wrong, prm_min, prm_last}, scored trajectories only) so train_probe.py
can compare probe vs PRM on the same subset (--prm_subset).

Steps are the same "## Step N" split the probes use (load_crv), joined with the PRM's <extra_0> step tag.
Wrong-score per trajectory = 1 - P(step good), aggregated as min over steps (any bad step) and at the last step.
Prompts longer than the PRM's context are skipped (count printed).

Usage (from gpt51_crv/, env with vllm + scikit-learn):
  CUDA_VISIBLE_DEVICES=1 python -m baseline.prm out/aime_gpt-5.1_none out/fresh_gpt-5.1_none
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from vllm import LLM, PoolingParams

from extract.gen_traj import load_crv

MODEL = "Qwen/Qwen2.5-Math-PRM-7B"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

llm = LLM(MODEL, runner="pooling", gpu_memory_utilization=0.4, enforce_eager=True)
tok = llm.get_tokenizer()
max_len = llm.llm_engine.model_config.max_model_len

for d in sys.argv[1:]:
    wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(f"{d}/raw.jsonl"))}
    prompts, y, ids = [], [], []
    for e in load_crv(d):
        steps = [s["step_content"] for s in e["step_expressions"]]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": e["original_expression"]},
                {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"}]
        p = tok.apply_chat_template(msgs, tokenize=False)
        if steps and len(tok.encode(p)) <= max_len:
            prompts.append(p)
            y.append(wrong[e["expression_id"]])
            ids.append(e["expression_id"])
    y = np.array(y)
    outs = llm.encode(prompts, PoolingParams(use_activation=False), pooling_task="token_classify")
    logits = [np.asarray(o.outputs.data, dtype=np.float32).reshape(-1, 2) for o in outs]  # [steps, (bad, good)]
    bad = [1 / (1 + np.exp(l[:, 1] - l[:, 0])) for l in logits]  # softmax P(step bad)
    s_min, s_last = np.array([b.max() for b in bad]), np.array([b[-1] for b in bad])
    with open(f"{d}/prm_scores.jsonl", "w") as fo:
        for i, w, a, b in zip(ids, y, s_min, s_last):
            fo.write(json.dumps({"id": i, "wrong": bool(w), "prm_min": float(a), "prm_last": float(b)}) + "\n")
    print(f"{d}: scored {len(y)}/{len(wrong)} (rest over {max_len} tokens), wrong={y.mean():.1%} | "
          f"PRM AUROC min-step={roc_auc_score(y, s_min):.3f}, last-step={roc_auc_score(y, s_last):.3f}")
