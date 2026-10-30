"""Is the probe reading the reasoning, or just how hard the problem is? Prints only; saves nothing.

Trajectory-level outcome probes (same CV / classifier as train_probe.py), per layer:
  question only   : Llama prefills just the chat prompt with the question (no GPT reasoning);
                    hidden state at the prompt's last token, and mean over the question's tokens
  full            : hidden_last at the last step before the answer is written (as in train_probe.py)
  question + full : both concatenated (does the trajectory add anything beyond the question?)

Usage (from gpt51_crv/):
  CUDA_VISIBLE_DEVICES=2 python -m experiments.probe_question_vs_full out/aime_gpt-5.1_none
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extract.gen_traj import CRV_SYSTEM, LLAMA_PREFIX
from train_probe import cv_scores, load_steps, row, to_traj


@torch.no_grad()
def question_feats(d, ids, layers, model_name):
    """Per problem: hidden at the prompt's last token and mean over the question tokens, at `layers`."""
    raw = {r["id"]: r for r in map(json.loads, open(d / "raw.jsonl"))}
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    last, mean = [], []
    for e in ids:
        q = raw[e]["question"]
        text = LLAMA_PREFIX.format(system=CRV_SYSTEM, question=q)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        start_c = text.index(q)
        ends = enc["offset_mapping"][0][:, 1]
        qpos = torch.nonzero((ends > start_c) & (ends <= start_c + len(q)))[:, 0].cuda()
        hs = model(enc["input_ids"].cuda(), output_hidden_states=True).hidden_states
        h = torch.stack([hs[l][0] for l in layers], 1).float()  # [T, L, d]
        last.append(h[-1].cpu().numpy())
        mean.append(h[qpos].mean(0).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.stack(last), np.stack(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    args = ap.parse_args()
    d = Path(args.out_dir)

    S, layers = load_steps(d, "outcome")
    T = to_traj(S)
    ids = [int(g.split(":")[1]) for g in T["group"]]
    y, g = T["y"], T["group"]
    q_last, q_mean = question_feats(d, ids, list(layers), args.model)
    q_len = np.array([len(json.loads(l)["question"]) for l in open(d / "raw.jsonl")])
    q_len = dict(zip([json.loads(l)["id"] for l in open(d / "raw.jsonl")], q_len))

    print(f"\n== trajectory-level CV on {d.name}: {len(y)} rows, {y.sum()} wrong ({y.mean():.1%}) ==")
    print(f"{'features':32s} ACC    AUROC  AUPR   FPR@95")
    row("question length (raw score)", y, np.array([q_len[e] for e in ids], dtype=float), False)
    row("problem id / year (raw score)", y, np.array(ids, dtype=float), False)
    row("ent_mean@avg (raw score)", y, T["ent_mean@avg"], False)
    for li, l in enumerate(layers):
        if l == 0:
            continue
        full = T["hidden_last@final"][:, li]
        print(f"-- L{l}")
        row(f"question only (last tok) L{l}", y, cv_scores(q_last[:, li], y, g), True)
        row(f"question only (mean) L{l}", y, cv_scores(q_mean[:, li], y, g), True)
        row(f"full, pre-answer L{l}", y, cv_scores(full, y, g), True)
        row(f"question(mean) + full L{l}", y, cv_scores(np.concatenate([q_mean[:, li], full], 1), y, g), True)


if __name__ == "__main__":
    main()
