# RQ2: Comparing Reader Representations and Controls

Analysis runs comparing ways of reading a frozen open-weight reader model. Each subfolder holds the scripts, logs, and JSON result files of one comparison. For the main paper's nested cross-validation protocol (Table 2) and AIME-to-Omni-MATH neuron transfer map (Figure 4), use `experiments/table2_nested_cv.py` and `experiments/neuron_transfer/`, respectively. The subfolders below preserve supporting ablation studies and historical diagnostic reruns.

## Common setting

- A frozen reader processes question + solution; activations are read at the final input token (answer included).
- Probe: `train_probe.clf` (`StandardScaler` + logistic regression, `C = 0.01`, `class_weight="balanced"`), 5 folds of problems, seed 0, single run. Heads or neurons are ranked on the training rows of each fold only.
- Solutions: GPT-5.1 (one per problem) unless a file name ends in `dsv4` / `5` (five DeepSeek solutions per problem, used for within-problem AUROC).
- Numbers are pooled out-of-fold AUROC unless stated. Compare methods within one reader.

## Folders

| folder | comparison | readers | main result |
|---|---|---|---|
| `new_readers_head_vs_residual/` | selected 20 heads vs residual vs random 20 heads vs judge vs mean entropy; step curves (read at 10–90% of the solution) | Llama-3.1-8B, Qwen3-8B/14B/32B, Qwen3.5-9B | probes > entropy > judge; heads vs residual mostly within 0.02; selected vs random heads: +0.01–0.04 on Qwen3/3.5 |
| `neuron_probe/` | heads vs MLP neurons; sweep over the number of units; split by error type; ChemBench, LegalBench, MMLU-Pro | Qwen3-8B | 20 neurons are 0.02–0.07 below 20 heads; equal from about 512 neurons; no knowledge/reasoning split |
| `attn_vs_mlp_blocks/` | sum of attention-block outputs vs sum of MLP-block outputs | Qwen3-8B | about equal (AIME 0.877 vs 0.878) |
| `head_neuron_relation/` | do heads and neurons read the same signal (concatenation, score correlation, regressing one out of the other) | Qwen3-8B | same signal; concatenation adds nothing; correlation 0.82–0.91 |
| `residual_cleanup/` | PCA / ICA / layer concatenation on the residual | Qwen3-8B | none beats the raw residual |
| `jlens/` | untrained Jacobian-lens readout | Qwen3-8B, Fresh | 0.531, below mean entropy 0.736 and the probe 0.778 |
| `signal_source/` | text (TF-IDF) vs layer-0 heads vs selected heads; question text alone | Qwen3-8B | text < layer 0 < head20 on math; on LEXam text 0.829 > heads 0.772 |
| `patching_attn_vs_mlp/` | activation patching of attention blocks vs MLP blocks on fact recall and planted errors | Llama-3.1-8B, Qwen3-8B | MLP share ≈ 1.0 for both knowledge and calculation errors; no split |
| `unified_rerun/` | head / neuron / residual sweep rerun with current labels and LEXam grouped by question | Qwen3-8B | see below; supersedes `neuron_probe/` and `head_neuron_relation/` on LEXam and MedXpertQA |
| `position_knockout/` | hiding question tokens or solution tokens from the read | Qwen3-8B | question tokens are not needed; the 20 heads read solution positions, and reselected heads from layers < 12 recover most of the signal |

## Historical notes on superseded ablation scripts

`unified_rerun/` and `rerun_tuned_c_fixed_labels/` supersede the earlier `neuron_probe/` and `head_neuron_relation/` scripts on LEXam and MedXpertQA:

1. **Grouping LEXam folds by source question.** LEXam has 4,696 rows across 1,847 distinct `dataset_id` values (multiple option-count variants per question). Older ablation scripts split folds by row ID; `unified_rerun/unit_sweep2.py`, `signal_source/source_probe.py --group_key dataset_id`, and `experiments/table2_nested_cv.py --group_key dataset_id` group folds strictly by `dataset_id`.
2. **Held-out single-neuron diagnostic in `neuron_probe.py`.** In the exploratory `np_*.json` logs, `single_neuron.max` recorded the highest test-fold single-neuron score across all neurons (optimistic bias noted in Paper Limitations). All multi-unit probe rows (`neuron<K>`) and the AIME-selected transfer evaluation in `experiments/neuron_transfer/` rank neurons strictly on AIME / training folds without target-set selection.
3. **Head vs. neuron ranking rule.** Heads are ranked by a per-head linear probe on an inner 2-way split of the training fold; scalar neurons are ranked by univariate AUROC on the training fold.
4. **Regularization tuning (`rerun_tuned_c_fixed_labels/c_tune.py`).** Tuning `C` inside each training fold over `1e-5 ... 1` shifts AUROC by at most `0.017` equally for heads and residual, leaving all head-vs-residual comparisons unchanged.
5. **Updated LEXam / MedXpertQA answer parser.** `unified_rerun/` and `rerun_tuned_c_fixed_labels/` use the final `out/<dataset>_gpt-5.1_none/raw.jsonl` labels via `--raw`.

## `unified_rerun/`: matched-dimension Qwen3-8B sweep (`unit_sweep2.py`)

```bash
python rq2/unified_rerun/unit_sweep2.py --code . --dirs out/lexam_gpt-5.1_none --layer 36 --out u_lexam.json \
    --raw out/lexam_gpt-5.1_none/raw.jsonl --group_key dataset_id
```

| readout | AIME | Fresh | Omni | LEXam | Med |
|---|---|---|---|---|---|
| residual, fixed layer | 0.881 | 0.772 | 0.882 | 0.749 | 0.658 |
| 20 heads (2,560 dims) | 0.886 | 0.813 | 0.881 | 0.772 | 0.654 |
| 20 neurons | 0.877 | 0.779 | 0.853 | 0.718 | 0.611 |
| 512 neurons | 0.894 | 0.797 | 0.885 | 0.743 | 0.635 |
| 2,560 neurons | 0.889 | 0.801 | 0.880 | 0.747 | 0.637 |

## Notes

- `new_readers_head_vs_residual/qwen3.5-9b_step_wsl/probe_head_step_all896.py` includes the Gated DeltaNet value heads of Qwen3.5-9B (896 heads in total), matching `experiments/extract_heads.py --all_heads`.
- The dense-model neuron extraction and sweep scripts are in `experiments/neuron_probe/`; cross-dataset single-neuron transfer scripts and summaries are in `experiments/neuron_transfer/`.
- Large raw activation arrays (`*.npz`, `*.npy`) are generated locally rather than tracked in Git; out-of-fold score arrays and JSON summaries are included.
