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

## Five samples per problem from other generators (for test-time scaling)

Three other models solved our problems five times each, independently, with the same system prompts as the
GPT-5.1 runs. Each sample is one directory with a `raw.jsonl` in the same format as `out/<dataset>_gpt-5.1_none/raw.jsonl`;
sample `k` of a set is the directory with `s<k>` in its name, and ids are the same in all five samples.

| generator | dataset | problems | directories | accuracy of samples 1–5 (%) | at least one of 5 right (%) | problems with both right and wrong samples |
|---|---|---|---|---|---|---|
| DeepSeek | AIME | 933 | `out/aime_dsv4s{1..5}_none` | 63.7 / 65.4 / 64.0 / 63.8 / 66.0 | 85.2 | 408 |
| DeepSeek | Fresh | 271 | `out/fresh_dsv4s{1..5}_none` | 39.1 / 34.3 / 35.8 / 39.9 / 36.9 | 57.6 | 111 |
| DeepSeek | LEXam | 500 | `out/lexam500_dsv4s{1..5}_none` | 51.6 / 51.0 / 52.0 / 50.4 / 52.6 | 74.4 | 222 |
| DeepSeek | MedXpertQA | 500 | `out/medxpertqa500_dsv4s{1..5}_none` | 37.8 / 36.8 / 36.4 / 37.6 / 37.8 | 55.8 | 179 |
| GLM | Fresh | 271 | `out/fresh_glmfp4s{1..5}_low` | 65.7 / 69.0 / 63.1 / 69.4 / 63.5 | 93.4 | 180 |
| Claude Sonnet 5.5 | Fresh | 271 | `out/fresh_sonnet55s{1..5}_high` | 82.3 / 83.4 / 82.7 / 83.4 / 84.5 | 91.5 | 55 |

- **Settings.** DeepSeek: `deepseek-v4-pro`, thinking disabled, so the reasoning is in `response`. Claude Sonnet 5.5:
  thinking off, effort high, reasoning in `response`. GLM: always thinks (`reasoning_effort=low`); its thinking text
  is in the separate field `reasoning` and is not part of the solution a reader sees.
- **Ids.** AIME and Fresh use the same problems and ids as `out/<dataset>_gpt-5.1_none`. The LEXam and MedXpertQA
  sets are 500-problem subsets of the GPT-5.1 sets with the same ids. On LEXam several rows can share one exam
  question (`dataset_id`), so split folds by `dataset_id`.
- **Fields.** `id`, `question`, `gold`, `response`, `pred` (parsed answer), `correct`, `finish_reason`, `usage`
  (prompt / completion tokens), plus the dataset's own metadata. LEXam and MedXpertQA are graded with the current
  parsers in `extract/gen_traj.py`; the math sets with math-verify, as for GPT-5.1.
- **Known gaps.** GLM has 20 empty responses over the five Fresh samples (the model spent its token limit on
  thinking); they have `pred` null and `correct` false. DeepSeek and Sonnet have none. Everything is a single run
  at the provider's default temperature.
- No GPT-5.1 multi-sample data: these three models were used because we had access to them.

### First wrong step of every wrong solution (labelled by Claude Opus 5.5)

Each sample directory above also has a `first_error.jsonl`, one line per wrong, non-empty solution (5,950 in all):
`id`, `first_error_part`, `n_parts`, `error_type`, `reason`.

- **Parts.** The solution is split with `parse_cot_steps` in `extract/process_cot_steps.py` (the same split as the
  reader's step features). `first_error_part` is the 1-based number of the first part that holds the mistake behind
  the wrong final answer; 0 means the labeller could not tell (48 solutions).
- **Labeller.** Claude Opus 5.5, given the problem, the reference answer and the numbered parts, with the
  instructions in `out/first_error_labelling_instructions.md`. It saw no other labels. Because it sees the reference
  answer, this is a label made in hindsight, not something a verifier could compute.
- **How far to trust `first_error_part`.** On the math sets, a blind check of 20 solutions where Opus and an
  older DeepSeek labelling disagreed sided with Opus in 19 and with DeepSeek in none; Opus agrees with itself on 87%
  of 31 solutions labelled twice. On LEXam and MedXpertQA, a blind check of 30 solutions (15 each) matched Opus on
  the exact part in 26 and found no clear Opus error in the other 4. Both checks were done by another Claude model,
  not by a human, and are small.
- **`error_type`** (`knowledge` / `reasoning` / `other`) is a rough label. It separates the subjects (LEXam 94%
  knowledge, MedXpertQA 80%, math sets 82–84% reasoning for DeepSeek), but on math two labellers agreed little beyond
  chance (kappa 0.13 on 60 AIME solutions), so do not use it to compare single solutions.
- **Flawed questions.** A few questions are themselves defective (missing context, or two options that mean the
  same thing); for those the label has no real meaning. They are usually marked `other`.
