"""Position-level attention knockout: does the reader's signal come from the question tokens or the solution tokens?

Same input text and read position as extract_neurons.py (system + question + solution, last token). In each condition some
attention edges (query position -> key position) get a score of -inf from a given layer on; everything else is untouched.
  clean         nothing cut
  noQ@L         every position after the question cannot attend to the question tokens, in layers >= L
  lastNoS@L     the last position cannot attend to earlier solution tokens, in layers >= L
  ctrl@0        a random span of the solution, as long as the question, is hidden from every later position, all layers
Writes <out_dir>/pk/<cond>.npy: per-head o_proj inputs at the last token, float16 [n, heads, head_dim];
<out_dir>/pk/meta.npz: XR float32 [n, conds, len(RL), d] (residual), y (1 = wrong), ids, T, nq, conds, rl, skipped.
Usage (reader code dir): python -m pos_knock out/aime_dsv4s1_none --model /path/to/Qwen3-8B [--selftest] [--n 20]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import CRV_SYSTEM, LLAMA_PREFIX, load_crv

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--budget", type=float, default=9e7)   # conditions per forward pass * tokens^2
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
RL = [12, 24, 32]                                       # residual after this many layers (hidden_states index)
CONDS = [("clean", None, 99)] + [("noQ", "q", L) for L in (0, 12, 18, 24)] + [("lastNoS", "s", L) for L in (12, 18, 24)] + [("ctrl", "c", 0)]
NAMES = [c[0] if c[1] is None else f"{c[0]}@{c[2]}" for c in CONDS]

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
base = model.model
dec = base.layers
NL, NH = len(dec), model.config.num_attention_heads
NEG = torch.finfo(torch.bfloat16).min
grab, MASK = {}, {"m": None}


def attn_pre(i):
    def hook(mod, a, kw):
        if MASK["m"] is not None:
            assert "attention_mask" in kw, "self_attn is not called with attention_mask as a keyword"
            kw["attention_mask"] = MASK["m"][i]
        return a, kw
    return hook


for i, layer in enumerate(dec):
    layer.self_attn.register_forward_pre_hook(attn_pre(i), with_kwargs=True)
    layer.self_attn.o_proj.register_forward_pre_hook(lambda m, a, i=i: grab.__setitem__(("h", i), a[0][:, -1].float()))
    layer.register_forward_hook(lambda m, a, out, i=i: grab.__setitem__(("r", i + 1), (out[0] if isinstance(out, tuple) else out)[:, -1].float()))


def spans(question, text):
    """Token ids, question token indices, solution token indices."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    off = e["offset_mapping"]
    pre = LLAMA_PREFIX.format(system=CRV_SYSTEM, question=question)
    assert text.startswith(pre)
    qs = pre.index(question, len("<|im_start|>system\n" + CRV_SYSTEM))
    q = [j for j, (u, v) in enumerate(off) if v > qs and u < qs + len(question)]
    s = [j for j, (u, v) in enumerate(off) if u >= len(pre)]
    return e["input_ids"], q, s


def cut(kind, T, q, s, rng):
    """Boolean [T, T] (query, key): True = edge removed."""
    m = torch.zeros(T, T, dtype=torch.bool, device="cuda")
    if kind == "q":
        m[q[-1] + 1:, q] = True
    elif kind == "s":
        m[T - 1, s[:-1]] = True
    elif kind == "c":
        n = min(len(q), max(len(s) - 2, 1))
        a = s[0] + int(rng.integers(0, max(len(s) - n, 1)))
        m[a + n:, a:a + n] = True
    return m


@torch.no_grad()
def run(ids, cuts):
    """cuts: list of (bool mask or None, first layer). Returns head inputs [b, NL*NH, hd] and residuals [b, len(RL), d]."""
    T = len(ids)
    x = torch.tensor([ids] * len(cuts), device="cuda")
    causal = torch.full((T, T), NEG, dtype=torch.bfloat16, device="cuda").triu(1)
    cache, per_layer = {}, []
    for l in range(NL):
        key = tuple(c is not None and l >= L for c, L in cuts)
        if key not in cache:
            cache[key] = torch.stack([causal.masked_fill(c, NEG) if on else causal for (c, _), on in zip(cuts, key)])[:, None]
        per_layer.append(cache[key])
    MASK["m"] = per_layer
    base(x, use_cache=False)
    MASK["m"] = None
    h = torch.stack([grab[("h", i)].view(len(cuts), NH, -1) for i in range(NL)], 1).flatten(1, 2)
    r = torch.stack([grab[("r", L)] for L in RL], 1)
    grab.clear()
    return h.half().cpu(), r.cpu()


@torch.no_grad()
def plain(ids):
    base(torch.tensor([ids], device="cuda"), use_cache=False)
    h = torch.cat([grab[("h", i)].view(NH, -1) for i in range(NL)])
    grab.clear()
    return h.half().cpu()


d = Path(args.out_dir)
wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
E = [e for e in load_crv(d) if e["step_expressions"]]
if args.n:
    E = E[:args.n]
t0 = time.time()

if args.selftest:
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))  # noqa: E731
    for e in E[:4]:
        ids, q, s = spans(e["original_expression"], e["step_expressions"][-1]["formatted_assistant_content_after"])
        T, p = len(ids), s[0] + len(s) // 2
        ref = plain(ids)
        blk = torch.zeros(T, T, dtype=torch.bool, device="cuda")
        blk[p:, :p] = True                               # the second half of the solution sees nothing before it
        h, _ = run(ids, [(None, 99), (blk, 0), (cut("q", T, q, s, None), 0), (cut("s", T, q, s, None), 18)])
        alone = plain(ids[p:])
        print(f"T {T} question {len(q)} solution {len(s)} | explicit causal mask vs default: cos {cos(h[0], ref):.5f} | "
              f"cut everything before p vs running tokens[p:] alone: cos {cos(h[1], alone):.5f} | "
              f"noQ@0 vs clean {cos(h[2], ref):.3f} | lastNoS@18 vs clean: layers <18 {cos(h[3][:18 * NH], ref[:18 * NH]):.5f}, "
              f"layers >=18 {cos(h[3][18 * NH:], ref[18 * NH:]):.3f}", flush=True)
        print("   question tokens:", repr(tok.decode([ids[j] for j in q])[:80]), "| first solution tokens:", repr(tok.decode([ids[j] for j in s[:8]])), flush=True)
    raise SystemExit

(d / "pk").mkdir(exist_ok=True)
H = [[] for _ in CONDS]
XR, y, ids_, TT, NQ, skipped = [], [], [], [], [], []
for n_, e in enumerate(E):
    ids, q, s = spans(e["original_expression"], e["step_expressions"][-1]["formatted_assistant_content_after"])
    T = len(ids)
    rng = np.random.default_rng(1000 + int(e["expression_id"]))
    try:
        cuts = [(None if k is None else cut(k, T, q, s, rng), L) for _, k, L in CONDS]
        b = max(1, min(len(cuts), int(args.budget / T ** 2)))
        hs, rs = zip(*[run(ids, cuts[a:a + b]) for a in range(0, len(cuts), b)])
        hs, rs = torch.cat(hs), torch.cat(rs)
    except torch.OutOfMemoryError:
        grab.clear()
        MASK["m"] = None
        del cuts
        torch.cuda.empty_cache()
        skipped.append(int(e["expression_id"]))
        print(f"skipped id {e['expression_id']} ({T} tokens): out of memory", flush=True)
        continue
    del cuts
    for c in range(len(CONDS)):
        H[c].append(hs[c])
    XR.append(rs)
    y.append(wrong[e["expression_id"]])
    ids_.append(e["expression_id"])
    TT.append(T)
    NQ.append(len(q))
    if n_ % 100 == 0:
        print(f"{n_}/{len(E)} {time.time() - t0:.0f}s  T {T}  batch {b}  gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GB", flush=True)
for c, name in enumerate(NAMES):
    np.save(d / "pk" / f"{name}.npy", torch.stack(H[c]).numpy())
np.savez(d / "pk" / "meta.npz", XR=torch.stack(XR).numpy(), y=np.array(y, int), ids=np.array(ids_), T=np.array(TT), nq=np.array(NQ),
         conds=np.array(NAMES), rl=np.array(RL), skipped=np.array(skipped, int))
print(f"saved {d}/pk: {len(y)} solutions, {np.mean(y):.1%} wrong, {len(skipped)} skipped, median tokens {int(np.median(TT))}, "
      f"median question tokens {int(np.median(NQ))}, {time.time() - t0:.0f}s", flush=True)
