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
| `unified_rerun/` | head / neuron / residual sweep rerun with current labels and LEXam grouped by question | Qwen3-8B | see below; use these numbers instead of `neuron_probe/` and `head_neuron_relation/` for LEXam and MedXpertQA |
| `position_knockout/` | hiding question tokens or solution tokens from the read | Qwen3-8B | question tokens are not needed; the 20 heads read solution positions, but reselected heads from layers < 12 recover most of it |

## Known issues in the older runs (added 2026-11-20)

Read this before reusing the scripts or the numbers above. `unified_rerun/` fixes items 1 and 6 for the head / neuron /
residual comparison on Qwen3-8B; `rerun_tuned_c_fixed_labels/` covers item 4 and the other LEXam / MedXpertQA analyses.

1. **LEXam folds leak questions.** LEXam has 4,696 rows but 1,847 distinct `dataset_id`; rows of one `dataset_id` are the
   same question with a different number of options. `neuron_probe.py`, `unit_sweep.py`, `head_neuron.py`,
   `parts_probe.py` and `resid_parts.py` split folds by row id, so one question can sit in training and test.
   `signal_source/source_probe.py` (with `--group_key dataset_id`) and `unified_rerun/unit_sweep2.py` do not have this
   problem. The other datasets have one row per problem and are not affected.
2. **"Best single neuron (held-out)" is selected on test data.** `neuron_probe.py` computes every neuron's
   |AUROC − 0.5| on each test fold, averages over folds and takes the maximum over 442,368 neurons, so both the neuron
   and its sign are chosen on the test rows. `single_neuron.max` in the `np_*.json` files is biased upward (on Fresh it
   is above the 2,560-neuron probe). The probe rows (`neuron<K>`) are not affected: they rank on training rows.
3. **Heads and neurons are ranked differently.** Heads: a probe per head trained on half of the training rows and scored
   on the other half. Neurons: single-neuron AUROC on all training rows. Keep this in mind when comparing the gain from
   selection (selected vs random) between heads and neurons.
4. **The residual probe is not tuned.** C is fixed at 0.01 for every probe; in the step-curve check of
   `new_readers_head_vs_residual/results.md` the best C for the residual was the smallest grid value (0.001) at every point. Gaps of 0.01–0.02 between heads and the residual may not survive
   tuning.
5. **One seed.** Intervals come from resampling test problems only. On Fresh, three seeds of the head probe gave a
   standard deviation of about 0.02 (0.016 for Qwen3.5-9B, see `new_readers_head_vs_residual/results.md`), larger than
   most differences reported here. Treat differences below about 0.03 as
   not established.
6. **LEXam and MedXpertQA labels.** The Qwen3-8B feature files behind every folder above store the labels from before
   the parser fix (commit `6b99539`): 205 LEXam and 19 MedXpertQA labels differ from the current
   `out/<dataset>_gpt-5.1_none/raw.jsonl`. All LEXam / MedXpertQA numbers outside `unified_rerun/` use the old labels.
   If you extract features for another reader, take the labels from the current `raw.jsonl`.

## `rerun_tuned_c_fixed_labels/`: follow-up to items 1, 4 and 6 (2026-11-20)

Qwen3-8B, current labels, LEXam folds grouped by `dataset_id`, seed 0, single run, CPU. `criteria.md` was written before
the run; `results.md` has the full tables (both in Chinese).

- **Item 4, tuning C** (`c_tune.py`, C picked inside each training fold from 1e-5 … 1): the picked C is 0.001 or 0.003
  almost everywhere, the gain is at most 0.017, and it is the same for heads and the residual. Head − residual after
  tuning: AIME +0.007, Fresh +0.033, Omni +0.004, MedXpertQA +0.005 (all intervals include 0), LEXam +0.023
  [+0.014, +0.032]. The comparison does not change.
- **Items 1 and 6, LEXam / MedXpertQA rerun** of `head_neuron.py`, `source_probe.py`, `resid_parts.py` (copies with
  `--raw` / `--group_key`) and `errtype_eval.py`: every earlier conclusion holds. On LEXam the text baseline is now
  further ahead of the heads (0.829 vs 0.772).
- **Not rerun:** `attn_vs_mlp_blocks/` on LEXam / MedXpertQA; its feature files (`parts_feats.npz`) no longer exist and
  need a GPU extraction. Items 2, 3 and 5 are unchanged. Only Qwen3-8B was tuned, not the other readers.

## `unified_rerun/`: head / neuron / residual on Qwen3-8B, fixed

`unit_sweep2.py` is `unit_sweep.py` plus `--raw` (take labels from a given `raw.jsonl`) and `--group_key` (fold groups).
Run with the current labels, LEXam grouped by `dataset_id`; one script, one set of folds, seed 0, single run.

```bash
python unit_sweep2.py --code . --dirs out/lexam_gpt-5.1_none --layer <L> --out u_lexam.json \
    --raw out/lexam_gpt-5.1_none/raw.jsonl --group_key dataset_id
```

| readout | AIME | Fresh | Omni | LEXam | Med |
|---|---|---|---|---|---|
| residual, one layer | 0.881 | 0.772 | 0.882 | 0.749 | 0.658 |
| 20 heads | 0.886 | 0.813 | 0.881 | 0.772 | 0.654 |
| 20 neurons | 0.877 | 0.779 | 0.853 | 0.718 | 0.611 |
| 512 neurons | 0.894 | 0.797 | 0.885 | 0.743 | 0.635 |
| 2,560 neurons | 0.889 | 0.801 | 0.880 | 0.747 | 0.637 |

Other head / neuron counts, random controls, paired differences and score correlations are in `u_<dataset>.json`;
held-out scores are in `u_<dataset>.scores.npz`. Items 3, 4 and 5 above still apply to this run. With the old labels and
row folds the LEXam values were 0.03–0.07 higher (for example 20 heads 0.826, residual 0.821).

## Notes

- `new_readers_head_vs_residual/` was run with this repo's code at commits `4c95d3c` and `f06c565`, with model-path and
  memory changes only; those code copies are not repeated here. `probe_head_step_all896.py` adds the DeltaNet value heads
  of Qwen3.5-9B (896 heads in total).
- The neuron scripts are in the top-level `neuron_probe/`.
- `neuron_probe/error_types/labels/` are knowledge/reasoning labels from deepseek-v4-pro, not checked by a human.
- Feature files (`*.npz` of activations) are not in the repo; only scores and result JSONs are.
- Neurons, block outputs, the lens, the source ladder and the knockout were run on Qwen3-8B only (patching also on
  Llama), not on every reader.
