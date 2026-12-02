"""Qwen3.5-9B on one out_dir, one model load: (a) full-read head features for all 896 heads (same hooks and read position
as extract_heads.py --all_heads) and (b) the same model as a judge: P(No) / (P(Yes) + P(No)) at the first answer token,
prompt as in baseline/llama_judge.py. Sharded for several GPUs.
Usage (cwd = qwen35 code dir): CUDA_VISIBLE_DEVICES=3 python q35_full_judge.py out/aime_dsv4s1_none --model <path>
       --shard 0 --nshard 2 [--no_heads] [--n 8]   -> <out_dir>/q35fj_<shard>of<nshard>.npz
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, ".")
from extract.gen_traj import load_crv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_dir"); ap.add_argument("--model", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--no_heads", action="store_true"); ap.add_argument("--n", type=int, default=None)
ap.add_argument("--max_judge_tokens", type=int, default=30000)
args = ap.parse_args()
PROMPT = "Problem:\n{q}\n\nProposed solution:\n{r}\n\nIs the final answer of this solution correct? Answer Yes or No."
d = Path(args.out_dir)
raw = {r["id"]: r for r in map(json.loads, open(d / "raw.jsonl"))}
ents = [e for e in load_crv(d) if e["step_expressions"]][args.shard::args.nshard]
if args.n:
    ents = ents[:args.n]
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
cfg = getattr(model.config, "text_config", model.config)
base = model.model
dec = base.layers if hasattr(base, "layers") else base.language_model.layers
NH = cfg.num_attention_heads; HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH
grab, spec = {}, []
for i, layer in enumerate(dec):
    if hasattr(layer, "self_attn"):
        proj, nh, hd = layer.self_attn.o_proj, NH, HD
    elif hasattr(layer, "linear_attn"):
        nh = cfg.linear_num_value_heads; proj, hd = layer.linear_attn.out_proj, cfg.linear_value_head_dim
    else:
        continue
    proj.register_forward_pre_hook(lambda m, a, i=i: grab.__setitem__(i, a[0][0, -1]))
    spec.append((i, nh, hd))
D = max(hd for _, _, hd in spec)
yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")]
no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")]


def judge_prompt(r):
    msgs = [{"role": "user", "content": PROMPT.format(q=r["question"], r=r["response"])}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


print(f"{d.name} shard {args.shard}/{args.nshard}: {len(ents)} solutions, {sum(nh for _, nh, _ in spec)} heads; yes ids {yes} no ids {no}", flush=True)
print("judge prompt tail:", repr(judge_prompt(raw[ents[0]["expression_id"]])[-120:]), flush=True)
X, ids, y, pj, top1, skipped = [], [], [], [], [], 0
t0 = time.time()
with torch.no_grad():
    for k, e in enumerate(ents):
        r = raw[e["expression_id"]]
        if not args.no_heads:
            text = e["step_expressions"][-1]["formatted_assistant_content_after"]
            base(tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), use_cache=False)
            X.append(torch.cat([torch.nn.functional.pad(grab[i].view(nh, hd), (0, D - hd)) for i, nh, hd in spec]).half().cpu())
            grab.clear()
        jt = tok(judge_prompt(r), add_special_tokens=False, return_tensors="pt")["input_ids"]
        if jt.shape[1] > args.max_judge_tokens:
            pj.append(np.nan); top1.append(-1); skipped += 1
        else:
            lg = model(jt.cuda(), use_cache=False).logits[0, -1].float()
            p = torch.softmax(lg, -1); py, pn = p[yes].sum().item(), p[no].sum().item()
            pj.append(pn / (py + pn) if py + pn > 0 else 0.5); top1.append(int(lg.argmax()))
            grab.clear()
        ids.append(e["expression_id"]); y.append(int(not r["correct"]))
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(ents)} {time.time() - t0:.0f}s", flush=True)
out = d / f"q35fj_{args.shard}of{args.nshard}.npz"
np.savez(out, ids=np.array(ids), y=np.array(y), p_no=np.array(pj, np.float32), top1=np.array(top1),
         **({} if args.no_heads else {"X": torch.stack(X).numpy(), "head_layer": np.array(sum(([i] * nh for i, nh, _ in spec), []))}))
pj = np.array(pj); ok = ~np.isnan(pj); y = np.array(y)
from collections import Counter
print(f"Q35FJ_DONE {out}: n={len(ids)} judge skipped {skipped}; says No {np.mean(pj[ok] > 0.5):.2f}; wrong rate {y.mean():.2f}; "
      f"first-token top {[(tok.decode([t]), c) for t, c in Counter(top1).most_common(4)]}; {time.time() - t0:.0f}s", flush=True)
