# gpt51_crv

Can an open model's hidden states tell when a closed model's reasoning will end wrong?
GPT-5.1 writes step-by-step solutions; Llama-3.1-8B-Instruct prefills question + trajectory
(CRV's chat template); linear probes on Llama's residual stream predict whether GPT's final answer is wrong.

## Pipeline (run from this directory, conda env `crv`)

Layout expected by the code: this repo sits next to a clone of CRV
(`git clone https://github.com/facebookresearch/CRV`) and a `.env` with `OPENAI_API_KEYS` (comma-separated) /
`OPENAI_BASE_URL`, i.e. `parent/{CRV, .env, gpt51_crv}`. `out/` is not tracked.

`extract/` produces the files in `out/`; `train_probe.py` only reads them.

| step | script | writes |
|---|---|---|
| 1. generate trajectories (OpenAI API, key in `../.env`) | `python -m extract.gen_traj --dataset aime --n 933 --reasoning_effort none` | `out/<dataset>_<model>_<effort>/raw.jsonl` |
| 2. Llama prefill features | `CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none` | `prefill_feats.npz` |
| 3. probes (prints only) | `python train_probe.py out/aime_gpt-5.1_none [second_dir_for_transfer]` | — |
| optional: CRV attribution graphs (needs circuit-tracer fork, see below) | `CUDA_VISIBLE_DEVICES=2 python -m extract.extract_graphs --out_dir out/aime_gpt-5.1_none --n 20` | `graph_feats.jsonl` |
| … then graph-feature probes (prints only) | `python train_probe_graph.py out/aime_gpt-5.1_none` | — |
| optional: per-step judge labels | `python -m extract.judge_steps --out_dir ...` then `train_probe.py --label step` | `crv_steps.labeled.json` |

`extract_graphs.py` attributes the same pre-answer position with `facebook/crv-8b-instruct-transcoders` and keeps
CRV's 55 graph features (graphs themselves are not saved). It resumes from `graph_feats.jsonl`, and skips prompts
over `--max_tokens` (default 2048: 610/933 AIME trajectories; median prompt is 1603 tokens). Needs one GPU with ~90GB free
(65GB transcoders + 15GB Llama weights alone). Install the TopK fork with
`pip install --no-deps git+https://github.com/zsquaredz/circuit-tracer` (the env's old editable install pointed at a deleted /tmp dir).

`train_probe.py` reads each trajectory at the last step *before* the final answer is written
(`--keep_answer` restores the answer step, for the ablation).

## Results so far (AIME 1983–2024, GPT-5.1 reasoning=none, 933 problems, acc 52.1%; trajectory-level AUROC, 5-fold CV grouped by problem)

| features | AUROC |
|---|---|
| answer-invalid rule (pred 0 / non-integer / >999) | 0.628 |
| question only, Llama hidden (best layer) | 0.684 |
| Llama entropy, mean over steps | 0.764 |
| **question + trajectory, Llama hidden L16** | **0.819** |
| same, but reading the answer step (`--keep_answer`) | 0.861 |

Step-level (every step labeled with its trajectory's outcome): best 0.680 (L24) vs 0.603 entropy.

## experiments/ (side studies; run as `python -m experiments.<name>`)

- `probe_question_vs_full.py` — question-only vs question+trajectory control (table above).
