"""Cache every attention head's output at the trajectory's last token (same read position and hooks as
experiments/probe_heads.py), supporting both dense and hybrid Gated-DeltaNet readers.

Dense models (Llama-3.1-8B-Instruct, Qwen3-8B, Gemma-4-E4B): o_proj input of every layer -> X [problems, n_heads, head_dim].
Hybrid Qwen3.5-9B: full-attention layers only by default (8 layers x 16 heads x 256);
  pass --all_heads to also include Gated DeltaNet layers (out_proj input, 32 value heads x 128, zero-padded to 256),
  yielding 896 heads in layer order -> head_feats_all.npz.

Usage (from repository root):
  python -m experiments.extract_heads out/aime_gpt-5.1_none --model Qwen/Qwen3.5-9B --all_heads
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import load_crv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model", required=True)
    ap.add_argument("--all_heads", action="store_true", help="hybrid models: also cache Gated DeltaNet value heads")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    cfg = getattr(model.config, "text_config", model.config)
    base = model.model
    dec = base.layers if hasattr(base, "layers") else base.language_model.layers
    NH = cfg.num_attention_heads
    HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH

    grab, spec = {}, []
    for i, layer in enumerate(dec):
        if hasattr(layer, "self_attn"):
            proj, nh, hd = layer.self_attn.o_proj, NH, HD
        elif args.all_heads and hasattr(layer, "linear_attn"):
            nh = cfg.linear_num_value_heads
            proj, hd = layer.linear_attn.out_proj, cfg.linear_value_head_dim
        else:
            continue
        proj.register_forward_pre_hook(lambda m, a, i=i: grab.__setitem__(i, a[0][0, -1]))
        spec.append((i, nh, hd))
    D = max(hd for _, _, hd in spec)
    print(f"{args.model}: {len(spec)} hooked layers, {sum(nh for _, nh, _ in spec)} heads, head_dim {D}", flush=True)

    d = Path(args.out_dir)
    wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
    X, y, ids = [], [], []
    with torch.no_grad():
        for e in load_crv(d):
            if not e["step_expressions"]:
                continue
            text = e["step_expressions"][-1]["formatted_assistant_content_after"]
            base(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), use_cache=False)
            X.append(
                torch.cat([torch.nn.functional.pad(grab[i].view(nh, hd), (0, D - hd)) for i, nh, hd in spec])
                .half()
                .cpu()
            )
            y.append(wrong[e["expression_id"]])
            ids.append(e["expression_id"])
            grab.clear()
    name = "head_feats_all.npz" if args.all_heads else "head_feats.npz"
    np.savez(
        d / name,
        X=torch.stack(X).numpy(),
        y=np.array(y, int),
        ids=np.array(ids),
        head_layer=np.array(sum(([i] * nh for i, nh, _ in spec), [])),
    )
    print(f"saved {d / name}: {len(y)} problems, {np.mean(y):.1%} wrong", flush=True)


if __name__ == "__main__":
    main()
