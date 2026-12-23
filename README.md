# Glassbox

Code and data for *Glassbox: Probing Smaller LLMs' Internal Signals for Better Verification and Reasoning*.

Can a smaller open-weight model tell when a black-box model's written solution ends in a wrong answer? **Glassbox** feeds the question and the **generator**'s written solution into a frozen open-weight **reader**. A linear logistic probe reads selected attention-head outputs or MLP neuron activations at the final input token and estimates the probability that the final answer is wrong. At inference time, it requires only the text and a single forward pass of the frozen reader.

## Results

### RQ1 · Can the reader detect an incorrect final answer?

GPT-5.1 wrote one solution per example with reasoning effort set to `none`. The table shows AUROC for detecting wrong final answers when Qwen3.5-9B reads the complete solution, including the answer. Probes use nested five-fold cross-validation within each dataset, grouping all variants of a source question in the same fold. The prompted judge uses the same reader without dataset-specific fitting.

| Benchmark | GPT-5.1 examples | Head probe | Neuron probe | Prompted judge |
| --- | ---: | ---: | ---: | ---: |
| AIME (1983–2024) | 933 | 0.908 | 0.910 | 0.897 |
| Fresh-2025 | 271 | 0.817 | 0.818 | 0.881 |
| Omni-MATH | 1,000 | 0.899 | 0.901 | 0.886 |
| LEXam | 4,696 | 0.793 | 0.770 | 0.702 |
| MedXpertQA-Text | 2,450 | 0.703 | 0.680 | 0.578 |
| **Mean across benchmarks** | | **0.824** | **0.816** | **0.789** |

Each dataset AUROC pools held-out predictions from all five outer folds, and the mean weights each benchmark equally (Tables 1–2). Figure 2 reports a separate early-warning experiment that scores partial solutions before the designated final-answer step.

### RQ2 · Does a single neuron's signal transfer?

Select a Qwen3.5-9B MLP neuron on AIME, fix which direction of its activation indicates an error, and score Omni-MATH with that same rule. This single neuron reaches **0.829 AUROC**. With Llama-3.1-8B-Instruct, a probe fitted on the five strongest AIME neurons reaches **0.765 AUROC** on Omni-MATH without retraining (Figure 4). Transfer beyond mathematics is weaker: among the AIME-trained head and residual probes in Table 3, the highest cross-domain AUROCs are **0.686** on LEXam (Qwen3.5-9B head probe) and **0.568** on MedXpertQA (Qwen3-8B head probe).

### RQ3 · Can probe scores help choose among sampled answers?

For each candidate answer, sum the predicted probabilities of correctness, `1 − p(wrong)`, over solutions that give that answer. The adaptive version stops when the leading answer's weight margin over the runner-up reaches a threshold, or after five solutions. Probes are fitted on DeepSeek training folds, keeping all five solutions to a problem in the same fold.

| Voting experiment on AIME | Result with the Qwen3.5-9B head probe |
| --- | --- |
| Fixed budget, same three DeepSeek-V4-Pro solutions | Accuracy rises from **69.5%** with majority voting to **73.7%** with weighted voting. |
| Adaptive budget, offline replay of five available solutions | Matches the five-solution majority vote's **73.8%** accuracy using **2.0 solutions per problem** on average (60% fewer samples). |

The adaptive result measures generator samples; each scored solution also takes one reader forward pass (Section 5.3, Table 5, and Figure 8).

## Quickstart

Run all commands from the repository root (`python -m pip install -r requirements.txt`).

### 1. Replay Table 5 voting and adaptive stopping on CPU

The repository includes the parsed answers, correctness labels, and out-of-fold probe scores. Replay runs on CPU using only NumPy and SciPy:

```bash
python -m pip install numpy scipy
python rq3/replay.py nsel
python rq3/table.py nsel
```

`rq3/replay.py` writes `rq3/results/replay_nsel.json` (with 2,000-resample paired bootstrap intervals), and `rq3/table.py` prints the Table 5 columns. The tracked score files reproduce all primary rows (One solution, Majority vote of five, Fixed-k Majority vote, Head-probe vote, Neuron-probe vote, Agreement-only stopping, Qwen3.5-9B Reader as judge, Head probe, and Neuron probe). Regenerating the optional DeepSeek stated-confidence or Qwen3-8B prompted-judge baselines uses `rq3/baselines/self_conf.py` and `baseline/llama_judge.py` (see [rq3/README.md](rq3/README.md)).

### 2. Verify and plot Figure 4 neuron transfer on CPU

Precomputed per-neuron AIME and Omni-MATH summary files for all three gated-MLP readers are in `experiments/neuron_transfer/data/`:

```bash
python experiments/neuron_transfer/plot_neuron_map.py
```

This prints all Figure 4 markers (including Qwen3.5-9B top-1 neuron `0.829` and Llama-3.1-8B top-5 probe `0.765` on Omni-MATH) and outputs `experiments/neuron_transfer/out/rq2_neuron_map.pdf`.

### 3. Extract reader activations and run Table 2 / Table 3 / Table 4 probes (GPU + CPU)

Feature extraction requires a CUDA GPU and access to the open-weight reader checkpoints on Hugging Face:

```bash
# Residual-stream prefill features + head outputs (pass --all_heads for hybrid Qwen3.5-9B's 896 heads)
python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none
python -m experiments.extract_heads out/aime_gpt-5.1_none --model Qwen/Qwen3.5-9B --all_heads

# Table 2 nested 5-fold CV (pass --group_key dataset_id on LEXam)
python -m experiments.table2_nested_cv out/aime_gpt-5.1_none --head_file head_feats_all.npz

# Table 3 cross-dataset transfer from AIME
python -m experiments.ood_eval --src out/aime_gpt-5.1_none \
    --tgt out/fresh_gpt-5.1_none out/omnimath_gpt-5.1_none out/lexam_gpt-5.1_none out/medxpertqa_gpt-5.1_none \
    --head_file head_feats_all.npz --seeds 0

# Table 4 AIME stratification by contest year and problem number
python -m experiments.probe_by_year out/aime_gpt-5.1_none
```

For MLP neuron extraction and Figure 4 re-computation from raw activations, see [experiments/neuron_transfer/README.md](experiments/neuron_transfer/README.md) and [experiments/neuron_probe/README.md](experiments/neuron_probe/README.md).

<details>
<summary>Generate GPT-5.1 solutions or hydrate MedXpertQA prompts</summary>

To comply with MedXpertQA's redistribution policy, tracked `out/medxpertqa*/raw.jsonl` files store problem IDs (`dataset_id`), metadata, parsed choice letters (`pred`), and correctness labels (`correct`), with raw exam question and solution prose omitted. All saved-score evaluations (`rq3/replay.py`, `rq2/` score analyses) run directly without raw text. Before running fresh generation or reader extraction on MedXpertQA, populate the official prompts from Hugging Face:

```bash
python -m extract.hydrate_medxpertqa
```

Trajectory generation reads `OPENAI_API_KEYS` or `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) from the environment or `.env`:

```bash
python -m extract.gen_traj --dataset aime --n 933 --reasoning_effort none
python -m extract.gen_traj --dataset lexam --n 4696 --reasoning_effort none
python -m extract.gen_traj --dataset medxpertqa --n 2450 --reasoning_effort none
```

</details>

## Repository guide

| Path | Contents |
| --- | --- |
| [extract/](extract/) | Trajectory generation, answer parsing, CRV step splitting, MedXpertQA prompt hydration, and residual prefill extraction. |
| [train_probe.py](train_probe.py) | Residual-probe training, cross-validation, PRM-subset evaluation (`--prm_subset`), and dataset transfer. |
| [baseline/](baseline/) | Prompted-judge (`llama_judge.py`) and process reward model (`prm.py`) baselines. |
| [experiments/](experiments/) | `extract_heads.py`, `table2_nested_cv.py` (Table 2), `ood_eval.py` (Table 3), `probe_by_year.py` (Table 4), `probe_head_step.py` (Figure 2), [neuron_transfer/](experiments/neuron_transfer/) (Figure 4), and [neuron_probe/](experiments/neuron_probe/). |
| [rq2/](rq2/README.md) | Supporting representation comparisons, unit sweeps (`unified_rerun/`), regularization checks, and controls. |
| [rq3/](rq3/README.md) | Saved out-of-fold probe scores, voting and adaptive-stopping replay (`replay.py`), and Table 5 formatter (`table.py`). |
| [out/](out/) | Tracked generator outputs, parsed answers, correctness labels, and PRM/error annotations. |

## Data and annotations

**GPT-5.1 solutions.** Each `out/<dataset>_gpt-5.1_none/raw.jsonl` record stores `id`, `gold`, `pred`, `correct`, and (for non-restricted benchmarks) `question` and `response`. For LEXam, the 4,696 multiple-choice rows come from 1,847 source questions (`dataset_id`) with 4, 8, 16, or 32 options; all within-LEXam evaluations group folds by `dataset_id`. MedXpertQA uses the 2,450-item Text test split with ten options A–J (`TsinghuaC3I/MedXpertQA`), with raw item prose redacted in Git and restorable via `python -m extract.hydrate_medxpertqa`.

**Five-solution sets.** The voting experiments evaluate 11,020 DeepSeek-V4-Pro solutions across 2,204 problems (`out/<ds>_dsv4s{1..5}_none/raw.jsonl` for AIME 933, Fresh-2025 271, LEXam 500, and MedXpertQA 500), plus five-sample Fresh-2025 sets from GLM and Claude Sonnet 5.5.

**First-error annotations.** Beside the five-sample runs, `first_error.jsonl` records retrospective step-level localization labels (`id`, `first_error_part`, `n_parts`, `error_type`) across 5,950 incorrect non-empty solutions; see [out/first_error_labelling_instructions.md](out/first_error_labelling_instructions.md).
