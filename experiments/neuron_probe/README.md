# MLP Neuron Extraction and Probing

Feature extraction and cross-validated probing for MLP neuron activations (`down_proj` inputs at the final input token), alongside attention-head and residual-stream readouts from the same forward pass.

## Files

- `extract_neurons.py` — runs one forward pass per solution on dense decoder models (`Llama-3.1-8B-Instruct`, `Qwen3-8B`) and writes `<out_dir>/neuron_feats.npz` containing MLP neuron activations, `o_proj` head inputs, and layer residuals.
- `neuron_probe.py` — evaluates 5-fold problem-grouped probes on top-`N` neurons (ranked on training folds by univariate AUROC), top-20 heads, random-unit controls, and a fixed-layer residual probe. For full head/neuron sweeps with `--raw` label override and `--group_key dataset_id` grouping on LEXam, use `rq2/unit_sweep.py`.

## Usage

Run from the repository root:

```bash
python -m experiments.neuron_probe.extract_neurons out/aime_gpt-5.1_none --model Qwen/Qwen3-8B
python experiments/neuron_probe/neuron_probe.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out neu_aime.json
```
