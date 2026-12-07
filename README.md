# Glassbox

Code and data for *Can a Single Neuron Tell When an LLM Goes Wrong*.

Can a smaller model tell when another model's written solution ends in a wrong answer? Glassbox gives a frozen open-weight **reader** the question and the **generator**'s written solution. A logistic regression probe reads selected attention-head outputs or MLP neuron activations at the final input token and estimates the probability that the answer is wrong. At inference time, it needs only the text and the reader's activations.

## Results

### RQ1 · Can the reader detect an incorrect final answer?

GPT-5.1 wrote one solution per example with reasoning effort set to `none`. The table shows AUROC for detecting wrong final answers when Qwen3.5-9B reads the complete solution, including the answer. Probes use five-fold cross-validation within each dataset, with all versions of a source question in the same fold. The prompted judge uses the same reader without dataset-specific fitting.

| Benchmark | GPT-5.1 examples | Head probe | Neuron probe | Prompted judge |
| --- | ---: | ---: | ---: | ---: |
| AIME (1983–2024) | 933 | 0.908 | 0.910 | 0.897 |
| Fresh-2025 | 271 | 0.817 | 0.818 | 0.881 |
| Omni-MATH | 1,000 | 0.899 | 0.901 | 0.886 |
| LEXam | 4,696 | 0.793 | 0.770 | 0.702 |
| MedXpertQA-Text | 2,450 | 0.703 | 0.680 | 0.578 |
| **Mean across benchmarks** | | **0.824** | **0.816** | **0.789** |

Each dataset AUROC pools held-out predictions from all five folds. The mean gives each benchmark equal weight. See Tables 1–2. Figure 3 reports a separate experiment that scores partial solutions before the designated final-answer step.

### RQ2 · Does a single neuron's signal transfer?

Select a Qwen3.5-9B MLP neuron on AIME, fix which direction of its activation indicates an error, and score Omni-MATH with that same rule. This single neuron reaches **0.829 AUROC**. With Llama-3.1-8B-Instruct, a probe fitted on the five strongest AIME neurons reaches **0.765 AUROC** on Omni-MATH without retraining (Figure 2). Transfer beyond mathematics is weaker. Among the AIME-trained head and residual probes in Table 3, the best AUROCs are 0.659 on LEXam and 0.568 on MedXpertQA.

### RQ3 · Can probe scores help choose among sampled answers?

For each candidate answer, sum the predicted probabilities of correctness, `1 − p(wrong)`, over solutions that give that answer. The adaptive version stops when the lead over the runner-up reaches a preset margin, or after five solutions. The probes are fitted on DeepSeek training folds, with all solutions to each problem kept together.

| Voting experiment on AIME | Result with the Qwen3.5-9B head probe |
| --- | --- |
| Fixed budget, same three DeepSeek-V4-Pro solutions | Accuracy rises from **69.5%** with majority voting to **73.7%** with weighted voting. |
| Adaptive budget, offline replay of five available solutions | Matches the five-solution majority vote's **73.8%** accuracy using **2.0 solutions per problem** on average. |

The adaptive result measures generator samples. Each scored solution also takes one reader forward pass. See Section 5.3 and Figure 8.

## Quickstart

Run these commands from the repository root.

### Replay the voting results from saved scores

The repository includes the sampled solutions and out-of-fold scores. This is the shortest route from a fresh clone to a paper result. The replay runs on CPU and requires NumPy and SciPy.

```bash
python -m pip install numpy scipy
python rq3/replay.py nsel
python rq3/table.py nsel
```

The first script writes `rq3/results/replay_nsel.json`. The second prints the Table 5 rows. The saved scores cover majority voting, probe-weighted voting, agreement-only stopping, adaptive probe voting, and the Qwen3.5-9B judge. Reproducing the stated-confidence and Qwen3-8B judge cells requires additional scores. See the [RQ3 reproduction notes](rq3/README.md).

### Run the Llama residual probe on AIME

Start with the tracked [AIME solutions](out/aime_gpt-5.1_none/raw.jsonl). Feature extraction requires a CUDA GPU and access to the Llama-3.1-8B-Instruct weights. The extraction and training scripts use PyTorch, Transformers, Accelerate, NumPy, scikit-learn, OpenAI's Python package, and math-verify.

```bash
python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none
python train_probe.py out/aime_gpt-5.1_none
```

The first command writes `prefill_feats.npz` beside `raw.jsonl`. The second prints the probe metrics. This example uses Llama's residual stream. For experiments on attention heads and MLP neurons, see the [reader comparisons](rq2/README.md) and [neuron extraction code](experiments/neuron_probe/).

<details>
<summary>Generate GPT-5.1 solutions or evaluate transfer to law and medicine</summary>

Generation reads `OPENAI_API_KEYS` (comma-separated) or `OPENAI_API_KEY` from the environment or a `.env` file one directory above the repository. Set `OPENAI_BASE_URL` if your endpoint requires it. The dataset loaders use Hugging Face Datasets. The generator resumes by problem ID in an existing output directory.

```bash
python -m extract.gen_traj --dataset aime --n 933 --reasoning_effort none
python -m extract.gen_traj --dataset lexam --n 4696 --reasoning_effort none
python -m extract.gen_traj --dataset medxpertqa --n 2450 --reasoning_effort none
```

With AIME features already extracted, run the same reader on each target dataset. Pass AIME first to train on AIME and evaluate on the second directory.

```bash
python -m extract.extract_prefill --out_dir out/lexam_gpt-5.1_none
python train_probe.py out/aime_gpt-5.1_none out/lexam_gpt-5.1_none

python -m extract.extract_prefill --out_dir out/medxpertqa_gpt-5.1_none
python train_probe.py out/aime_gpt-5.1_none out/medxpertqa_gpt-5.1_none
```

</details>

## Repository guide

| Path | What to find there |
| --- | --- |
| [extract/](extract/) | GPT-5.1 generation, answer parsing, CRV step splitting, and Llama prefill feature extraction. The step splitter comes from [facebookresearch/CRV](https://github.com/facebookresearch/CRV). |
| [train_probe.py](train_probe.py) | Residual-probe training, cross-validation, and transfer to a second dataset. |
| [baseline/](baseline/) | Prompted-judge and process reward model scoring scripts. |
| [experiments/](experiments/) | Head, residual, and neuron probe experiments, including [MLP neuron extraction](experiments/neuron_probe/). |
| [rq2/](rq2/README.md) | Reader comparisons, unit sweeps, and controls. The notes identify older runs with row-level LEXam splits or superseded labels and point to corrected analyses. |
| [rq3/](rq3/README.md) | Saved probe scores, voting replay, results, and Table 5 reproduction instructions. |
| [out/](out/) | Tracked generator responses, parsed answers, and selected scores and annotations. Large activation arrays such as `prefill_feats.npz` are generated locally. |

## Data and annotations

**GPT-5.1 solutions.** Each `out/<dataset>_gpt-5.1_none/raw.jsonl` record contains a question, reference answer (`gold`), written solution (`response`), parsed answer (`pred`), and correctness label (`correct`). For LEXam, the 4,696 multiple-choice rows represent 1,847 source questions with 4, 8, 16, or 32 options. Group by `dataset_id` for within-LEXam evaluation. The parser expects a zero-based option number. MedXpertQA uses the text test split with ten options A–J and counts missing or malformed final choices as incorrect. See the official dataset pages for [LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam) and [MedXpertQA](https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA).

**Five-solution sets.** The main voting experiment uses 11,020 DeepSeek-V4-Pro solutions for 2,204 problems. Five directories per benchmark share the same problem IDs. Replace `<k>` below with a sample index from 1 to 5. Additional GLM and Claude samples cover Fresh-2025.

<details>
<summary>Sample directories and accuracy by generator</summary>

| Generator | Benchmark | Problems | Directory under out/ | Accuracy of samples 1–5 (%) | At least one correct (%) | Problems with mixed outcomes |
| --- | --- | ---: | --- | --- | ---: | ---: |
| DeepSeek-V4-Pro | AIME | 933 | `aime_dsv4s<k>_none` | 63.7 / 65.4 / 64.0 / 63.8 / 66.0 | 85.2 | 408 |
| DeepSeek-V4-Pro | Fresh-2025 | 271 | `fresh_dsv4s<k>_none` | 39.1 / 34.3 / 35.8 / 39.9 / 36.9 | 57.6 | 111 |
| DeepSeek-V4-Pro | LEXam | 500 | `lexam500_dsv4s<k>_none` | 51.6 / 51.0 / 52.0 / 50.4 / 52.6 | 74.4 | 222 |
| DeepSeek-V4-Pro | MedXpertQA | 500 | `medxpertqa500_dsv4s<k>_none` | 37.8 / 36.8 / 36.4 / 37.6 / 37.8 | 55.8 | 179 |
| GLM | Fresh-2025 | 271 | `fresh_glmfp4s<k>_low` | 65.7 / 69.0 / 63.1 / 69.4 / 63.5 | 93.4 | 180 |
| Claude Sonnet 5.5 | Fresh-2025 | 271 | `fresh_sonnet55s<k>_high` | 82.3 / 83.4 / 82.7 / 83.4 / 84.5 | 91.5 | 55 |

DeepSeek runs used thinking disabled. Claude used thinking off and high effort. GLM used low reasoning effort and wrote thinking text to a separate field. Across its five samples, GLM returned 20 empty responses, recorded as `pred = null` and `correct = false`.

</details>

**First-error annotations.** Beside the five-sample runs, `first_error.jsonl` records Claude Opus 5.5's retrospective label for each of 5,950 incorrect, non-empty solutions. The labeller saw the reference answer and numbered solution parts. `first_error_part` is one-based, with 0 for the 48 cases it could not localize. The file also includes `id`, `n_parts`, `error_type`, and `reason`.

A second Claude model favored the Opus label on 19 of 20 disputed math solutions and agreed on the exact step for 26 of 30 law and medicine solutions. These were small model-only checks. Ambiguous or defective questions can make the first-error label unreliable. Treat `error_type` as a coarse annotation. Two labellers had low agreement on error type for 60 AIME solutions (κ = 0.13). See the [labelling instructions](out/first_error_labelling_instructions.md).

<details>
<summary>Earlier AIME control with Llama-3.1-8B-Instruct</summary>

The original 933-problem GPT-5.1 run had 52.1% answer accuracy. In the repository's question-only versus full-solution control, predicting a wrong answer from the question alone gave 0.684 AUROC. Reading the complete solution, including the final answer, gave 0.861. The answer-format rule scored 0.628 and mean reader entropy over steps scored 0.764. These figures describe the earlier AIME control. The cross-benchmark results above use the evaluations reported in Table 2.

</details>
