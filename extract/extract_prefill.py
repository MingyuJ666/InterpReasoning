"""Prefill GPT trajectories into Llama-3.1-8B-Instruct and extract per-step gray-box features.

One forward pass per problem over the full trajectory (Llama chat template, same as CRV);
for every CoT step we take, at a subset of layers:
  hidden_last : residual stream at the step's last token
and Llama's own token statistics on the step text (black-box baselines):
  nll_mean, nll_max, ent_mean

Output: <out_dir>/prefill_feats.npz  (rows aligned with steps in load_crv(out_dir) order)

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/aime2025_gpt-5.1_none
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import load_crv


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--layers", default="0,4,8,12,16,20,24,28,32", help="hidden_states indices (0 = embeddings)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    data = load_crv(out_dir)
    layers = [int(x) for x in args.layers.split(",")]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    rows = {k: [] for k in ["hidden_last", "nll_mean", "nll_max", "ent_mean", "expr_id", "step_number", "rel_pos"]}
    for entry in data:
        steps = entry["step_expressions"]
        if not steps:
            continue
        text = steps[-1]["formatted_assistant_content_after"]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        offsets = enc["offset_mapping"][0]
        ends = offsets[:, 1]

        out = model(ids, output_hidden_states=True)
        hs = torch.stack([out.hidden_states[l][0] for l in layers], 1)  # [T, L, d]
        logp = torch.log_softmax(out.logits[0].float(), -1)             # [T, V]
        nll = torch.zeros(ids.shape[1], device="cuda")                  # nll[t] = -log p(token t | <t)
        nll[1:] = -logp[:-1].gather(-1, ids[0, 1:, None])[:, 0]
        ent = torch.zeros_like(nll)
        ent[1:] = -(logp[:-1].exp() * logp[:-1]).sum(-1)
        del out, logp

        for i, st in enumerate(steps):
            start_c = len(st["formatted_assistant_content_before"])
            end_c = len(st["formatted_assistant_content_after"])
            pos = torch.nonzero((ends > start_c) & (ends <= end_c))[:, 0]
            if len(pos) == 0:  # degenerate step; fall back to the token covering end_c
                pos = torch.nonzero(ends >= end_c)[:1, 0]
            pos = pos.cuda()
            rows["hidden_last"].append(hs[pos[-1]].float().cpu().numpy().astype(np.float16))
            rows["nll_mean"].append(nll[pos].mean().item())
            rows["nll_max"].append(nll[pos].max().item())
            rows["ent_mean"].append(ent[pos].mean().item())
            rows["expr_id"].append(entry["expression_id"])
            rows["step_number"].append(st["step_number"])
            rows["rel_pos"].append(i / max(len(steps) - 1, 1))
        print(f"expr {entry['expression_id']}: {ids.shape[1]} tokens, {len(steps)} steps", flush=True)
        del hs
        torch.cuda.empty_cache()

    np.savez(out_dir / "prefill_feats.npz", layers=np.array(layers),
             **{k: np.array(v) for k, v in rows.items()})
    print(f"saved {len(rows['expr_id'])} steps -> {out_dir / 'prefill_feats.npz'}")


if __name__ == "__main__":
    main()
