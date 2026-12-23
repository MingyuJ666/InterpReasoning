"""MLP neuron activations at the trajectory's last token (same read position and input text as extract_heads.py).
A neuron = one unit of an MLP's hidden layer = one input coordinate of that layer's down_proj.
Also stores, from the same forward pass, the per-head o_proj inputs and the residual, so all probes see the same run.
Writes <out_dir>/neuron_feats.npz: N float16 [n, layers, neurons]; XH float16 [n, heads, head_dim]; XR float32 [n, len(LAYERS), d];
y (1 = wrong), ids, layers.
Usage (repo root): python -m experiments.neuron_probe.extract_neurons out/aime_gpt-5.1_none --model /path/to/Qwen3-8B
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import load_crv

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--model", required=True)
ap.add_argument("--layers", default="0,4,8,12,16,20,24,28,32,36")
args = ap.parse_args()
LAYERS = [int(x) for x in args.layers.split(",")]

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
base = model.model
dec = base.layers
NL, NH = len(dec), model.config.num_attention_heads
grab = {}


def out_hook(key):
    return lambda m, a, out: grab.__setitem__(key, (out[0] if isinstance(out, tuple) else out)[0, -1].float())


def in_hook(key):
    return lambda m, a: grab.__setitem__(key, a[0][0, -1].float())


base.get_input_embeddings().register_forward_hook(out_hook(("r", 0)))
for i, layer in enumerate(dec):
    layer.mlp.down_proj.register_forward_pre_hook(in_hook(("n", i)))
    layer.self_attn.o_proj.register_forward_pre_hook(in_hook(("h", i)))
    layer.register_forward_hook(out_hook(("r", i + 1)))

d = Path(args.out_dir)
wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
N, XR, XH, y, ids = [], [], [], [], []
with torch.no_grad():
    for e in load_crv(d):
        if not e["step_expressions"]:
            continue
        text = e["step_expressions"][-1]["formatted_assistant_content_after"]
        base(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), use_cache=False)
        n = torch.stack([grab[("n", i)] for i in range(NL)])
        if not ids:
            print(f"{NL} layers x {n.shape[1]} neurons, {NH} heads; largest |activation| {float(n.abs().max()):.1f}", flush=True)
        N.append(n.half().cpu())
        XR.append(torch.stack([grab[("r", L)] for L in LAYERS]).cpu())
        XH.append(torch.cat([grab[("h", i)].view(NH, -1) for i in range(NL)]).half().cpu())
        y.append(wrong[e["expression_id"]])
        ids.append(e["expression_id"])
        grab.clear()
np.savez(d / "neuron_feats.npz", N=torch.stack(N).numpy(), XR=torch.stack(XR).numpy(), XH=torch.stack(XH).numpy(),
         y=np.array(y, int), ids=np.array(ids), layers=np.array(LAYERS))
print(f"saved {d}/neuron_feats.npz: {len(y)} solutions, {np.mean(y):.1%} wrong", flush=True)
