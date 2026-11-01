"""Baseline: ask Llama-3.1-8B-Instruct (vLLM) whether GPT's full solution is correct. Prints only.

Score = P(No) / (P(Yes) + P(No)) on the first answer token (positive class = wrong, as in train_probe.py).

Usage (from gpt51_crv/, env with vllm + scikit-learn):
  CUDA_VISIBLE_DEVICES=1 python -m baseline.llama_judge out/aime_gpt-5.1_none out/fresh_gpt-5.1_none
"""
import json
import math
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from vllm import LLM, SamplingParams

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PROMPT = "Problem:\n{q}\n\nProposed solution:\n{r}\n\nIs the final answer of this solution correct? Answer Yes or No."

llm = LLM(MODEL, max_model_len=32768, gpu_memory_utilization=0.4)
tok = llm.get_tokenizer()
yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
params = SamplingParams(max_tokens=1, logprobs=20, temperature=0)

for d in sys.argv[1:]:
    recs = [json.loads(l) for l in open(f"{d}/raw.jsonl")]
    y = np.array([not r["correct"] for r in recs])
    msgs = [[{"role": "user", "content": PROMPT.format(q=r["question"], r=r["response"])}] for r in recs]
    s = []
    for o in llm.chat(msgs, params):
        lp = o.outputs[0].logprobs[0]
        p_yes, p_no = (math.exp(lp[t].logprob) if t in lp else 0.0 for t in (yes, no))
        s.append(p_no / (p_yes + p_no) if p_yes + p_no else 0.5)
    s = np.array(s)
    print(f"{d}: n={len(y)}, wrong={y.mean():.1%} | judge AUROC={roc_auc_score(y, s):.3f}, "
          f"acc(No if P>0.5)={((s > 0.5) == y).mean():.3f}, says No {(s > 0.5).mean():.1%}")
