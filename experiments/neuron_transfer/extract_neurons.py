"""Cache every MLP neuron (input of down_proj) at the trajectory's last token for AIME -> Omni-MATH transfer (Figure 4).

Supports both dense (Llama-3.1-8B-Instruct, Qwen3-8B) and hybrid Gated-DeltaNet (Qwen3.5-9B) architectures.
Writes <cache_dir>/<dataset>.npy (float16 [n, n_layers, intermediate_size], memmap) and <cache_dir>/<dataset>_meta.json.

Usage (from repository root):
  NV_REPO=. NV_MODEL=Qwen/Qwen3.5-9B python experiments/neuron_transfer/extract_neurons.py aime omnimath fresh
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(os.environ.get("NV_REPO", ".")).resolve()
CACHE = Path(os.environ.get("NV_CACHE", Path(__file__).resolve().parent / "cache"))
sys.path.insert(0, str(REPO))
from extract.gen_traj import load_crv  # noqa: E402

MODEL = os.environ["NV_MODEL"]


@torch.no_grad()
def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    base = model.model
    layers = base.layers if hasattr(base, "layers") else base.language_model.layers
    grab = {}
    for i, l in enumerate(layers):
        l.mlp.down_proj.register_forward_pre_hook(lambda m, x, i=i: grab.__setitem__(i, x[0][0, -1]))
    nl, nu = len(layers), getattr(model.config, "text_config", model.config).intermediate_size

    for ds in sys.argv[1:]:
        d = REPO / "out" / f"{ds}_gpt-5.1_none"
        meta_p = CACHE / f"{ds}_meta.json"
        if meta_p.exists():
            print(f"{ds}: cached, skip", flush=True)
            continue
        wrong = {r["id"]: int(not r["correct"]) for r in map(json.loads, open(d / "raw.jsonl"))}
        data = [e for e in load_crv(d) if e["step_expressions"]]
        X = open_memmap(CACHE / f"{ds}.npy", mode="w+", dtype=np.float16, shape=(len(data), nl, nu))
        ids, y = [], []
        for j, e in enumerate(data):
            text = e["step_expressions"][-1]["formatted_assistant_content_after"]
            x = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
            base(x, use_cache=False)
            X[j] = torch.stack([grab[i] for i in range(nl)]).float().clamp(-6e4, 6e4).cpu().half().numpy()
            ids.append(str(e["expression_id"]))
            y.append(wrong[e["expression_id"]])
            if (j + 1) % 100 == 0:
                print(f"{ds}: {j + 1}/{len(data)}", flush=True)
        X.flush()
        del X
        json.dump({"ids": ids, "y": y}, open(meta_p, "w"))
        print(f"{ds}: done n={len(y)}, {np.mean(y):.1%} wrong", flush=True)


if __name__ == "__main__":
    main()
