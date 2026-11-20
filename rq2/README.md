# RQ2: how do interpretability methods differ?

Analysis runs that compare ways of reading the reader model, collected in one place. Each subfolder holds the scripts,
logs and result files of one comparison. Notes inside the subfolders (`results.md`, `criteria.md`) are in Chinese;
`criteria.md` was written before the run.

## Common setting

- A frozen reader reads question + solution; the read is the last token, answer included.
- Probe: `train_probe.clf` (StandardScaler + logistic regression, C = 0.01, balanced), 5 folds of problems, seed 0,
  single run. Heads or neurons are ranked on the training rows of each fold only.
- Solutions: GPT-5.1 (one per problem) unless a file name ends in `dsv4` / `5` (five DeepSeek solutions per problem,
  used for within-problem AUROC).
- Numbers are pooled AUROC unless stated. Compare methods inside one reader only.

## Folders

| folder | comparison | readers | main result |
|---|---|---|---|
| `new_readers_head_vs_residual/` | selected 20 heads vs residual vs random 20 heads vs judge vs mean entropy; step curves (read at 10–90% of the solution) | Llama-3.1-8B, Qwen2.5-7B, Qwen3-8B/14B/32B, Qwen3.5-9B | probes ≫ entropy ≫ judge; heads vs residual mostly within 0.02; selected vs random heads: no gap on Llama/Qwen2.5, +0.01–0.04 on Qwen3/3.5 |
| `neuron_probe/` | heads vs MLP neurons; sweep over the number of units; split by error type; ChemBench, LegalBench, MMLU-Pro | Qwen3-8B | 20 neurons are 0.02–0.07 below 20 heads; equal from about 512 neurons; no knowledge/reasoning split |
| `attn_vs_mlp_blocks/` | sum of attention-block outputs vs sum of MLP-block outputs | Qwen3-8B | about equal (AIME 0.877 vs 0.878) |
| `head_neuron_relation/` | do heads and neurons read the same signal (concatenation, score correlation, regressing one out of the other) | Qwen3-8B | same signal; concatenation adds nothing; correlation 0.82–0.91 |
| `residual_cleanup/` | PCA / ICA / layer concatenation on the residual | Qwen3-8B | none beats the raw residual |
| `jlens/` | untrained Jacobian-lens readout | Qwen3-8B, Fresh | 0.531, below mean entropy 0.736 and the probe 0.778 |
| `signal_source/` | text (TF-IDF) vs layer-0 heads vs selected heads; question text alone | Qwen3-8B | text < layer 0 < head20 on math; on LEXam text 0.826 > heads 0.806 |
| `patching_attn_vs_mlp/` | activation patching of attention blocks vs MLP blocks on fact recall and planted errors | Llama-3.1-8B, Qwen3-8B | MLP share ≈ 1.0 for both knowledge and calculation errors; no split |
| `position_knockout/` | hiding question tokens or solution tokens from the read | Qwen3-8B | question tokens are not needed; the 20 heads read solution positions, but reselected heads from layers < 12 recover most of it |

## Notes

- `new_readers_head_vs_residual/` was run with this repo's code at commits `4c95d3c` and `f06c565`, with model-path and
  memory changes only; those code copies are not repeated here. `probe_head_step_all896.py` adds the DeltaNet value heads
  of Qwen3.5-9B (896 heads in total).
- The neuron scripts are in the top-level `neuron_probe/`.
- `neuron_probe/error_types/labels/` are knowledge/reasoning labels from deepseek-v4-pro, not checked by a human.
- Feature files (`*.npz` of activations) are not in the repo; only scores and result JSONs are.
- Neurons, block outputs, the lens, the source ladder and the knockout were run on Qwen3-8B only (patching also on
  Llama), not on every reader.
