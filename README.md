# gpt51_crv

Can an open model's hidden states tell when a closed model's reasoning will end wrong?
GPT-5.1 writes step-by-step solutions; Llama-3.1-8B-Instruct prefills question + trajectory
(CRV's chat template); linear probes on Llama's residual stream predict whether GPT's final answer is wrong.

## Pipeline (run from this directory, conda env `crv`)

Layout expected by the code: a `.env` next to this repo with `OPENAI_API_KEYS` (comma-separated) /
`OPENAI_BASE_URL`, i.e. `parent/{.env, gpt51_crv}`. `out/` is not tracked. The two files we need from CRV
(`extract/process_cot_steps.py`, `extract/gsm8k_judge_prompt.py`) are copied in from facebookresearch/CRV.

`extract/` produces the files in `out/`; `train_probe.py` only reads them.

| step | script | writes |
|---|---|---|
| 1. generate trajectories (OpenAI API, key in `../.env`) | `python -m extract.gen_traj --dataset aime --n 933 --reasoning_effort none` | `out/<dataset>_<model>_<effort>/raw.jsonl` |
| 2. Llama prefill features | `CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none` | `prefill_feats.npz` |
| 3. probes (prints only) | `python train_probe.py out/aime_gpt-5.1_none [second_dir_for_transfer]` | — |
| optional: per-step judge labels | `python -m extract.judge_steps --out_dir ...` then `train_probe.py --label step` | `crv_steps.labeled.json` |

All probes read each trajectory at its last token, with the final answer included.

## Results so far (AIME 1983–2024, GPT-5.1 reasoning=none, 933 problems, acc 52.1%; trajectory-level AUROC, 5-fold CV grouped by problem)

| features | AUROC |
|---|---|
| answer-invalid rule (pred 0 / non-integer / >999) | 0.628 |
| question only, Llama hidden (best layer) | 0.684 |
| Llama entropy, mean over steps | 0.764 |
| **question + trajectory incl. answer, Llama hidden** | **0.861** |
| same, but cut before the answer step (old default, removed) | 0.819 |

Step-level (every step labeled with its trajectory's outcome): best 0.680 (L24) vs 0.603 entropy.

## experiments/ (side studies; run as `python -m experiments.<name>`)

- `probe_question_vs_full.py` — question-only vs question+trajectory control (table above).
