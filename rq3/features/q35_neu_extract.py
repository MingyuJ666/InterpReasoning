"""Qwen3.5-9B MLP neurons (input of every layer's mlp.down_proj) at the last token of question + full solution.
Same input text and read position as q35_full_judge.py (the run behind the RQ3 head-probe scores), same neuron hook as
research_notes/神经元可视化_Qwen/qwen35/extract_neurons.py (the run behind the RQ2 neuron results).

For each out dir writes <cache>/<name>.npy (float16 [n, layers, neurons], memmap) and <cache>/<name>_meta.json {ids, y}.
--check K also saves the head features of the first K solutions (<cache>/<name>_headchk.npz) to compare with the old head run.
--peak runs only the longest solution of the given dirs and prints token count and peak GPU memory.
Usage (cwd = code dir): python q35_neu_extract.py aime_dsv4s1_none ... --model <path> --cache /content/cache
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from numpy.lib.format import open_memmap
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from extract.gen_traj import load_crv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+"); ap.add_argument("--model", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--check", type=int, default=0); ap.add_argument("--n", type=int, default=None); ap.add_argument("--peak", action="store_true")
args = ap.parse_args()
CACHE = Path(args.cache); CACHE.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
cfg = getattr(model.config, "text_config", model.config)
base = model.model
dec = base.layers if hasattr(base, "layers") else base.language_model.layers
NL, NU = len(dec), cfg.intermediate_size
NH = cfg.num_attention_heads; HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH
gn, gh, spec = {}, {}, []
for i, layer in enumerate(dec):
    layer.mlp.down_proj.register_forward_pre_hook(lambda m, a, i=i: gn.__setitem__(i, a[0][0, -1]))
    if hasattr(layer, "self_attn"):
        proj, nh, hd = layer.self_attn.o_proj, NH, HD
    elif hasattr(layer, "linear_attn"):
        nh = cfg.linear_num_value_heads; proj, hd = layer.linear_attn.out_proj, cfg.linear_value_head_dim
    else:
        continue
    proj.register_forward_pre_hook(lambda m, a, i=i: gh.__setitem__(i, a[0][0, -1]))
    spec.append((i, nh, hd))
D = max(hd for _, _, hd in spec)
print(f"model loaded: {NL} layers x {NU} neurons = {NL * NU}; {sum(nh for _, nh, _ in spec)} heads; GPU mem after load {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)


def text_of(e):
    return e["step_expressions"][-1]["formatted_assistant_content_after"]


def run(text):
    x = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    base(x, use_cache=False)
    return x.shape[1]


with torch.no_grad():
    if args.peak:
        best = max(((len(text_of(e)), name, e) for name in args.dirs for e in load_crv(Path("out") / name) if e["step_expressions"]), key=lambda t: t[0])
        torch.cuda.reset_peak_memory_stats()
        nt = run(text_of(best[2]))
        print(f"PEAK longest solution: {best[1]} id {best[2]['expression_id']}, {best[0]} chars, {nt} tokens; peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        sys.exit(0)
    for name in args.dirs:
        d = Path("out") / name
        meta_p = CACHE / f"{name}_meta.json"
        if meta_p.exists():
            print(f"{name}: cached, skip", flush=True)
            continue
        wrong = {r["id"]: int(not r["correct"]) for r in map(json.loads, open(d / "raw.jsonl"))}
        data = [e for e in load_crv(d) if e["step_expressions"]]
        if args.n:
            data = data[:args.n]
        X = open_memmap(CACHE / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(data), NL, NU))
        ids, y, H, big, t0 = [], [], [], 0.0, time.time()
        for j, e in enumerate(data):
            run(text_of(e))
            v = torch.stack([gn[i] for i in range(NL)]).float()
            big = max(big, float(v.abs().max()))
            X[j] = v.clamp(-6e4, 6e4).cpu().half().numpy()
            if j < args.check:
                H.append(torch.cat([torch.nn.functional.pad(gh[i].view(nh, hd), (0, D - hd)) for i, nh, hd in spec]).half().cpu())
            gn.clear(); gh.clear()
            ids.append(e["expression_id"]); y.append(wrong[e["expression_id"]])
            if (j + 1) % 100 == 0:
                print(f"  {name}: {j + 1}/{len(data)} {time.time() - t0:.0f}s", flush=True)
        X.flush(); del X
        if H:
            np.savez(CACHE / f"{name}_headchk.npz", X=torch.stack(H).numpy(), ids=np.array(ids[:args.check]))
        json.dump({"ids": [int(i) if isinstance(i, (int, np.integer)) else i for i in ids], "y": y}, open(meta_p, "w"))
        print(f"NEU_DONE {name}: n={len(y)}, {np.mean(y):.1%} wrong, largest |activation| {big:.1f}, {time.time() - t0:.0f}s", flush=True)
