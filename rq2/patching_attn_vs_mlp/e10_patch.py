"""Attention vs MLP, by intervention. Extends the 2026-10-31 position-swap experiment (verhide/e3.py): instead of
swapping the whole residual at some positions, swap only what the attention blocks wrote there, or only what the MLPs wrote.

  kerr / aerr : the same grading prompt on a three-line solution with one planted error: a wrong capital (knowledge)
         or a wrong sum (calculation). Same patching as err.
  err  : planted-error pairs (verhide/pairs.json). delta = logit(Incorrect) - logit(Correct) at the verdict position.
         denoise: clean run, component outputs taken from the planted run  -> how much of the delta change is recovered
         noise  : planted run, component outputs taken from the clean run  -> how much of the delta change is removed
  fact : "What is the capital of X?" pairs. delta = logit(capital of B) - logit(capital of A); denoise A <- B.
Positions: edit (tokens that differ), local (edit .. end of that step / of the question), mid (rest of the solution /
question), tail (everything after it). Layers: windows of 4, and all layers.
Usage: python e10_patch.py llama|qwen3 err|fact [n_pairs] [key]
"""
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, TASK = sys.argv[1], sys.argv[2]
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 120
KEY = sys.argv[4] if len(sys.argv) > 4 else "p1"
VH = os.environ.get("E10_DATA", os.path.expanduser("~/experiments/verhide/"))  # folder with pairs.json
PATH = os.environ["E10_" + MODEL.upper()]  # local model folder
SYS = "You are a strict math grader."
ASK = "\n\nIs the proposed solution entirely correct? Reply with exactly one word: Correct or Incorrect."
SEP = "\n\n"
tok = AutoTokenizer.from_pretrained(PATH)
m = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
layers = m.model.layers
NL, W = len(layers), 4
WIN = [(f"L{a}-{min(a + W, NL) - 1}", set(range(a, min(a + W, NL)))) for a in range(0, NL, W)] + [("all", set(range(NL)))]
t0 = time.time()


def chat(sys_, user):
    msgs = ([{"role": "system", "content": sys_}] if sys_ else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": False} if MODEL == "qwen3" else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def enc(text):
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return e["input_ids"], e["offset_mapping"]


ST = {"mode": None, "store": None, "donor": None, "comp": (), "lay": set(), "pos": None}


def mk(comp, l):
    def hook(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if ST["mode"] == "rec":
            ST["store"][(comp, l)] = t[0].detach().clone()
        elif ST["mode"] == "patch" and comp in ST["comp"] and l in ST["lay"]:
            t = t.clone()
            t[0, ST["pos"]] = ST["donor"][(comp, l)][ST["pos"]]
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
    return hook


for l_, layer in enumerate(layers):
    layer.self_attn.register_forward_hook(mk("attn", l_))
    layer.mlp.register_forward_hook(mk("mlp", l_))


@torch.inference_mode()
def logits(ids):
    o = m.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    return m.lm_head(o.last_hidden_state[:, -1:])[0, 0].float()


def rec(ids):
    ST.update(mode="rec", store={})
    lg = logits(ids)
    ST["mode"] = None
    return lg, ST["store"]


def patched(ids, donor, comp, lay, pos):
    ST.update(mode="patch", donor=donor, comp=comp, lay=lay, pos=pos)
    lg = logits(ids)
    ST["mode"] = None
    return lg


def sweep(ids_a, ids_b, regions, delta):
    """All patches for one pair. a = recipient of 'denoise' (clean), b = donor (planted / other subject)."""
    la, sa = rec(ids_a)
    lb, sb = rec(ids_b)
    r = {"base": delta(la), "don": delta(lb), "T": len(ids_a), "n": {k: len(v) for k, v in regions.items()}, "res": {}}
    for d, ids, donor in (("denoise", ids_a, sb), ("noise", ids_b, sa)):
        if d == "noise" and TASK == "fact":
            continue
        for rn, pos in regions.items():
            if not pos:
                continue
            pt = torch.tensor(pos, device="cuda")
            for comp in ("attn", "mlp"):
                for wn, lay in WIN:
                    r["res"][f"{d}|{rn}|{comp}|{wn}"] = delta(patched(ids, donor, (comp,), lay, pt))
            r["res"][f"{d}|{rn}|both|all"] = delta(patched(ids, donor, ("attn", "mlp"), WIN[-1][1], pt))
    return r


F = """France Paris;Japan Tokyo;Germany Berlin;Italy Rome;Spain Madrid;Russia Moscow;China Beijing;Egypt Cairo;Greece Athens;Turkey Ankara;
Poland Warsaw;Austria Vienna;Sweden Stockholm;Norway Oslo;Finland Helsinki;Denmark Copenhagen;Ireland Dublin;Portugal Lisbon;Hungary Budapest;
Thailand Bangkok;Vietnam Hanoi;Indonesia Jakarta;Iran Tehran;Iraq Baghdad;Peru Lima;Chile Santiago;Cuba Havana;Kenya Nairobi;Canada Ottawa;
Australia Canberra;Belgium Brussels;Netherlands Amsterdam;Switzerland Bern;Romania Bucharest;Bulgaria Sofia;Serbia Belgrade;Croatia Zagreb;
Syria Damascus;Lebanon Beirut;Jordan Amman;Pakistan Islamabad;Bangladesh Dhaka;Nepal Kathmandu;Afghanistan Kabul;Ghana Accra;Senegal Dakar;
Morocco Rabat;Tunisia Tunis;Algeria Algiers;Libya Tripoli;Sudan Khartoum;Uganda Kampala;Zimbabwe Harare;Venezuela Caracas;Ecuador Quito;
Uruguay Montevideo;Philippines Manila;Iceland Reykjavik;Latvia Riga;Lithuania Vilnius;Estonia Tallinn;Belarus Minsk;Georgia Tbilisi;
Armenia Yerevan;Azerbaijan Baku;Qatar Doha;Oman Muscat;Cambodia Phnom;Laos Vientiane;Colombia Bogota;Argentina Buenos;Malaysia Kuala"""
F = [x.split() for x in F.replace("\n", "").split(";")]

out, tag = [], f"e10_{MODEL}_{TASK}" + (f"_{KEY}" if TASK == "err" else "")
if TASK in ("err", "kerr", "aerr"):
    ci, ii = tok.encode("Correct", add_special_tokens=False)[0], tok.encode("Incorrect", add_special_tokens=False)[0]
    assert ci != ii
    delta = lambda lg: float(lg[ii] - lg[ci])  # noqa: E731
    if TASK == "err":
        P = json.load(open(VH + "pairs.json"))
    elif TASK == "kerr":  # knowledge error: a wrong capital stated inside a short solution
        rg, P = random.Random(7), []
        for c, cap in F:
            for c2, cap2 in rg.sample([x for x in F if x[0] != c], 4):
                st = lambda v: [f"We are asked for the capital of {c}.", f"The capital of {c} is {v}.", "So the question is answered."]  # noqa: E731
                P.append({"problem": f"What is the capital of {c}?", "clean": st(cap), "p1": st(cap2), "p2": st(cap2), "k": 1})
    else:                 # calculation error: a wrong sum stated inside the same short solution
        rg, P = random.Random(7), []
        for _ in range(300):
            x, y = rg.randint(12, 88), rg.randint(12, 88)
            w = x + y + rg.choice([1, -1, 2, -2, 10, -10])
            st = lambda v: [f"We are asked for the sum of {x} and {y}.", f"The sum of {x} and {y} is {v}.", "So the question is answered."]  # noqa: E731
            P.append({"problem": f"What is {x} + {y}?", "clean": st(x + y), "p1": st(w), "p2": st(w), "k": 1})

    def render(p, steps):
        sol = SEP.join(s.strip() for s in steps)
        return chat(SYS, f"Problem:\n{p['problem']}\n\nProposed solution:\n{sol}{ASK}"), sol

    mf = f"e10_marg_{MODEL}.json" if TASK == "err" else f"e10_marg_{MODEL}_{TASK}.json"
    if os.path.exists(mf):
        MG = json.load(open(mf))
    else:
        MG = []
        for n_, p in enumerate(P):
            row = []
            for k in ("clean", "p1", "p2"):
                ids = enc(render(p, p[k])[0])[0]
                row.append(delta(logits(ids)) if len(ids) <= 1400 else None)
            MG.append(row)
            if n_ % 300 == 0:
                print("margins", n_, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(MG, open(mf, "w"))
    kc = {"p1": 1, "p2": 2}[KEY]
    idx = [i for i, g in enumerate(MG) if None not in g and g[kc] - g[0] >= 1.5]
    print(f"{MODEL}: {len(idx)} of {len(P)} pairs with delta change >= 1.5 ({KEY}); "
          f"median delta clean {np.median([g[0] for g in MG if None not in g]):.2f}, planted {np.median([g[kc] for g in MG if None not in g]):.2f}", flush=True)
    random.Random(5).shuffle(idx)
    for i in idx:
        if len(out) >= NP:
            break
        p = P[i]
        (ta, sol_a), (tb, sol_b) = render(p, p["clean"]), render(p, p[KEY])
        (a, _), (b, ob) = enc(ta), enc(tb)
        df = [j for j, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(a) != len(b) or not df or len(a) > 1400:
            continue
        s0 = tb.index(sol_b)
        ends, pos = [], s0
        for s in p[KEY]:
            pos += len(s.strip())
            ends.append(pos)
            pos += len(SEP)
        tk = lambda ch: next(j for j, (u, v) in enumerate(ob) if v >= ch)  # noqa: E731
        e, se, so, T = df[0], tk(ends[p["k"]]), tk(ends[-1]), len(a)
        edit = [j for j in df if j <= se]
        reg = {"edit": edit, "local": list(range(e, se + 1)), "mid": list(range(se + 1, so + 1)), "tail": list(range(so + 1, T))}
        r = sweep(a, b, reg, delta)
        r.update(i=i, e=e, se=se, so=so, ndiff=len(df))
        out.append(r)
        if len(out) % 10 == 0:
            print(len(out), f"{time.time() - t0:.0f}s", flush=True)
            json.dump(out, open(tag + ".json", "w"))
else:
    Q = "What is the capital of {}? Answer with the city name only."
    items = []
    for c, cap in F:
        t = chat(None, Q.format(c))
        ids, off = enc(t)
        a0 = t.index(c + "?")
        subj = [j for j, (u, v) in enumerate(off) if v > a0 and u < a0 + len(c)]
        qend = max(j for j, (u, v) in enumerate(off) if u < t.index("only.") + 5)
        ct = tok.encode(cap, add_special_tokens=False)[0]
        ok = int(logits(ids).argmax()) == ct
        items.append(dict(c=c, cap=cap, ids=ids, subj=subj, qend=qend, ct=ct, ok=ok))
    good = [x for x in items if x["ok"]]
    print(f"{MODEL}: {len(good)} of {len(items)} capitals answered correctly", flush=True)
    rng = random.Random(5)
    pairs = [(x, y) for x in good for y in good if x is not y and len(x["ids"]) == len(y["ids"]) and x["subj"] == y["subj"] and x["ct"] != y["ct"]]
    rng.shuffle(pairs)
    for x, y in pairs[:NP]:
        s, T = x["subj"], len(x["ids"])
        reg = {"edit": s, "local": list(range(s[0], s[-1] + 1)), "mid": list(range(s[-1] + 1, x["qend"] + 1)), "tail": list(range(x["qend"] + 1, T))}
        delta = lambda lg, x=x, y=y: float(lg[y["ct"]] - lg[x["ct"]])  # noqa: E731
        r = sweep(x["ids"], y["ids"], reg, delta)
        r.update(a=x["c"], b=y["c"])
        out.append(r)
    print(len(out), "pairs", flush=True)
json.dump(out, open(tag + ".json", "w"))

# summary: recovery = share of the delta change moved (denoise) or removed (noise); median over pairs, bootstrap over pairs
rng = np.random.default_rng(0)


def med(v):
    v = np.array(v)
    b = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def val(r, k):
    g = r["don"] - r["base"]
    d = k.split("|")[0]
    return (r["res"][k] - r["base"]) / g if d == "denoise" else (r["don"] - r["res"][k]) / g


print(f"\n== {tag}: {len(out)} pairs, median base {np.median([r['base'] for r in out]):.2f}, donor {np.median([r['don'] for r in out]):.2f}")
for d in ("denoise", "noise"):
    for rn in ("edit", "local", "mid", "tail"):
        if not any(f"{d}|{rn}|attn|all" in r["res"] for r in out):
            continue
        rs = [r for r in out if f"{d}|{rn}|attn|all" in r["res"]]
        print(f"-- {d} {rn} ({len(rs)} pairs, median {int(np.median([r['n'][rn] for r in rs]))} tokens); both blocks, all layers: "
              f"{np.median([val(r, f'{d}|{rn}|both|all') for r in rs]):.2f}")
        for comp in ("attn", "mlp"):
            print(f"   {comp:4s} " + "  ".join(f"{wn} {np.median([val(r, f'{d}|{rn}|{comp}|{wn}') for r in rs]):+.2f}" for wn, _ in WIN))
        for wn in [w for w, _ in WIN]:
            dd = med([val(r, f"{d}|{rn}|attn|{wn}") - val(r, f"{d}|{rn}|mlp|{wn}") for r in rs])
            if wn == "all" or abs(dd[0]) >= 0.1:
                print(f"   attn - mlp {wn}: {dd[0]:+.2f} [{dd[1]:+.2f},{dd[2]:+.2f}]")
print("E10_DONE", f"{time.time() - t0:.0f}s")
