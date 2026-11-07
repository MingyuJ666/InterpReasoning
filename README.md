# gpt51_crv

Can an open model's hidden states tell when a closed model's reasoning will end wrong?
GPT-5.1 writes step-by-step solutions; Llama-3.1-8B-Instruct prefills question + trajectory
(CRV's chat template); linear probes on Llama's residual stream predict whether GPT's final answer is wrong.

## Pipeline (run from this directory, conda env `crv`)

Layout expected by the code: a `.env` next to this repo with `OPENAI_API_KEYS` (comma-separated) /
`OPENAI_BASE_URL`, i.e. `parent/{.env, gpt51_crv}`. `out/` is not tracked. The one file we need from CRV
(`extract/process_cot_steps.py`) is copied in from facebookresearch/CRV.

`extract/` produces the files in `out/`; `train_probe.py` only reads them.

| step | script | writes |
|---|---|---|
| 1. generate trajectories (OpenAI API, key in `../.env`) | `python -m extract.gen_traj --dataset aime --n 933 --reasoning_effort none` | `out/<dataset>_<model>_<effort>/raw.jsonl` |
| 2. Llama prefill features | `CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none` | `prefill_feats.npz` |
| 3. probes (prints only) | `python train_probe.py out/aime_gpt-5.1_none [second_dir_for_transfer]` | — |

All probes read each trajectory at its last token, with the final answer included.

## Results so far (AIME 1983–2024, GPT-5.1 reasoning=none, 933 problems, acc 52.1%; trajectory-level AUROC, 5-fold CV grouped by problem)

| features | AUROC |
|---|---|
| answer-invalid rule (pred 0 / non-integer / >999) | 0.628 |
| question only, Llama hidden (best layer) | 0.684 |
| Llama entropy, mean over steps | 0.764 |
| **question + trajectory incl. answer, Llama hidden** | **0.861** |


## experiments/ (side studies; run as `python -m experiments.<name>`)

- `probe_question_vs_full.py` — question-only vs question+trajectory control (table above).

## MedXpertQA-Text transfer

Official source: https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA
Uses only `Text/test.jsonl` (2,450 questions, ten options A–J); dev and multimodal data are excluded.
The question already contains options. Medical trajectories use a medical prompt and an explicit
final boxed option; grading compares that option directly with the gold label. Missing or malformed
final choices count as incorrect. `raw.jsonl` retains `dataset_id`, `medical_task`, `body_system`,
and `question_type` for subgroup evaluation. The answer-invalid baseline checks A–J on this dataset.
These are generated step-by-step explanations in message content, not internal model reasoning.

```bash
python -m extract.gen_traj --dataset medxpertqa --n 2450 --reasoning_effort none
CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/medxpertqa_gpt-5.1_none
python train_probe.py out/aime_gpt-5.1_none out/medxpertqa_gpt-5.1_none
```

Generation resumes by problem ID when rerun. Keep `reasoning_effort none` to match existing AIME runs.

## LEXam multiple-choice transfer

Source: https://huggingface.co/datasets/LEXam-Benchmark/LEXam
`lexam` concatenates the official test subsets in this order: `mcq_4_choices` (1655),
`mcq_8_choices` (1463), `mcq_16_choices` (1028), `mcq_32_choices` (550).
All 4696 rows retain both English and German questions. Open questions are excluded.
Choices are rendered with zero-based numbers matching `gold`; only an explicit final
in-range option is accepted. Legal prompts request an explanation in the question's language.
Metadata includes source ID, subset, option count, language, course, area, jurisdiction,
year, statement count, none-option flag, and negative-question flag. Use source ID to
group related questions across subsets in any later within-LEXam split; generation IDs
identify rows, not independent underlying questions.

```bash
./run_lexam_screen.sh
# attach: screen -r lexam ; detach: Ctrl+A then D
# log: tail -f out/lexam_gpt-5.1_none/generate.log
CUDA_VISIBLE_DEVICES=2 python -m extract.extract_prefill --out_dir out/lexam_gpt-5.1_none
python train_probe.py out/aime_gpt-5.1_none out/lexam_gpt-5.1_none
```
