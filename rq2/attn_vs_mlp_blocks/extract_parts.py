"""Split the residual stream at the trajectory's last token into what each block wrote there (same read position and
input text as extract_heads.py): per layer the attention block's output and the MLP block's output, plus the per-head
o_proj inputs and the residual itself, all from one forward pass.
  resid[L] = embedding + sum_{i<L} (attn_out[i] + mlp_out[i])      (checked on the first solution)
Writes <out_dir>/parts_feats.npz: A, M float16 [n, layers, d]; XR float32 [n, len(LAYERS), d]; XH float16 [n, heads, head_dim];
y (1 = wrong), ids, layers.
Usage (reader code dir): python -m extract_parts out/aime_gpt-5.1_none --model /path/to/Qwen3-8B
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


def hk(key):
    return lambda m, a, out: grab.__setitem__(key, (out[0] if isinstance(out, tuple) else out)[0, -1].float())


base.get_input_embeddings().register_forward_hook(hk(("r", 0)))
for i, layer in enumerate(dec):
    layer.self_attn.register_forward_hook(hk(("a", i)))
    layer.mlp.register_forward_hook(hk(("m", i)))
    layer.register_forward_hook(hk(("r", i + 1)))
    layer.self_attn.o_proj.register_forward_pre_hook(lambda m, a, i=i: grab.__setitem__(("h", i), a[0][0, -1].float()))

d = Path(args.out_dir)
wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
A, M, XR, XH, y, ids = [], [], [], [], [], []
with torch.no_grad():
    for e in load_crv(d):
        if not e["step_expressions"]:
            continue
        text = e["step_expressions"][-1]["formatted_assistant_content_after"]
        base(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), use_cache=False)
        a = torch.stack([grab[("a", i)] for i in range(NL)])
        m = torch.stack([grab[("m", i)] for i in range(NL)])
        if not ids:
            rec = grab[("r", 0)] + (a + m).cumsum(0)
            err = max(float((rec[L - 1] - grab[("r", L)]).norm() / grab[("r", L)].norm()) for L in LAYERS if L)
            print(f"{NL} layers, {NH} heads; residual rebuilt from the parts, largest relative error {err:.4f}", flush=True)
        A.append(a.half().cpu())
        M.append(m.half().cpu())
        XR.append(torch.stack([grab[("r", L)] for L in LAYERS]).cpu())
        XH.append(torch.cat([grab[("h", i)].view(NH, -1) for i in range(NL)]).half().cpu())
        y.append(wrong[e["expression_id"]])
        ids.append(e["expression_id"])
        grab.clear()
np.savez(d / "parts_feats.npz", A=torch.stack(A).numpy(), M=torch.stack(M).numpy(), XR=torch.stack(XR).numpy(),
         XH=torch.stack(XH).numpy(), y=np.array(y, int), ids=np.array(ids), layers=np.array(LAYERS))
print(f"saved {d}/parts_feats.npz: {len(y)} solutions, {np.mean(y):.1%} wrong", flush=True)
