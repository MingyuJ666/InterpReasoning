"""J-lens readout at the probe_head_step read positions. One forward per problem per lens mode. Saves
<out_dir>/jlens_step.npz with, per (mode, point, problem, layer): logits of the pre-registered tokens, the full-vocab
logsumexp, and top-10 token ids/logits. mode 0 = Jacobian lens, 1 = logit lens; layer index n_layers-1 = model's own
final logits (identical in both modes).
Usage (from gpt51_crv/): python -m experiments.jlens_step out/fresh_gpt-5.1_none <lens.pt>"""
import json, sys
from pathlib import Path
import numpy as np, torch
import jlens
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract.gen_traj import load_crv
from experiments.probe_head_step import read_positions, FRACS

MODEL = "Qwen/Qwen3-8B"
WORDS = {"WRONG": "wrong incorrect error mistake false flawed invalid errors mistakes".split(),
         "RIGHT": "correct right true valid yes".split(),
         "HESITATE": "Wait But However Hmm Actually Alternatively".split()}

d, lens_path = Path(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained(MODEL)
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
model = jlens.from_hf(hf, tok)
lens = jlens.JacobianLens.load(lens_path)
print(lens, "layers", lens.source_layers[:3], "...", lens.source_layers[-3:], flush=True)

# token sets: single-token forms only (leading space; WRONG/RIGHT also capitalised)
sets, names = {}, {}
for k, ws in WORDS.items():
    cands = [" " + w for w in ws] + ([" " + w.capitalize() for w in ws] if k != "HESITATE" else [])
    ids = [(c, tok(c, add_special_tokens=False)["input_ids"]) for c in cands]
    sets[k] = [i[0] for c, i in ids if len(i) == 1]
    names[k] = [c for c, i in ids if len(i) == 1]
    print(k, names[k], flush=True)
TOK = sum(sets.values(), [])
assert len(TOK) == len(set(TOK))

wrong = {r["id"]: not r["correct"] for r in map(json.loads, open(d / "raw.jsonl"))}
n_layers = model.n_layers
P = len(FRACS) + 1
tokL, lse, top_id, top_lg, y, ids, npos = [], [], [], [], [], [], []
for e in load_crv(d):
    enc, pos, _ = read_positions(tok, e)
    if pos is None:
        continue
    text = e["step_expressions"][-1]["formatted_assistant_content_after"]
    assert model.encode(text, max_length=10 ** 6).shape[1] == enc["input_ids"].shape[1], "tokenisation mismatch"
    a_tok = np.zeros((2, P, n_layers, len(TOK)), np.float32); a_lse = np.zeros((2, P, n_layers), np.float32)
    a_id = np.zeros((2, P, n_layers, 10), np.int32); a_lg = np.zeros((2, P, n_layers, 10), np.float32)
    for m, use_j in enumerate([True, False]):
        with torch.no_grad():
            ll, ml, _ = lens.apply(model, text, positions=pos, max_seq_len=10 ** 6, use_jacobian=use_j)
        ll[n_layers - 1] = ml
        for l, lg in ll.items():
            lg = lg.float()
            a_tok[m, :, l] = lg[:, TOK].numpy(); a_lse[m, :, l] = torch.logsumexp(lg, -1).numpy()
            t = lg.topk(10, -1); a_id[m, :, l] = t.indices.numpy(); a_lg[m, :, l] = t.values.numpy()
    tokL.append(a_tok); lse.append(a_lse); top_id.append(a_id); top_lg.append(a_lg)
    y.append(wrong[e["expression_id"]]); ids.append(e["expression_id"]); npos.append(pos)
    print(f"expr {e['expression_id']}: {enc['input_ids'].shape[1]} tok", flush=True)
np.savez(d / "jlens_step.npz", tok=np.stack(tokL, 2), lse=np.stack(lse, 2), top_id=np.stack(top_id, 2),
         top_lg=np.stack(top_lg, 2), y=np.array(y, int), ids=np.array(ids), pos=np.array(npos),
         tok_ids=np.array(TOK), tok_names=np.array(sum(names.values(), [])),
         set_sizes=np.array([len(sets[k]) for k in WORDS]), fracs=np.array(FRACS))
print("saved", d / "jlens_step.npz", flush=True)
