# Neuron probe

Probe on MLP neurons, built the same way as the head probe, so the two can be compared.

A neuron is one hidden unit of an MLP block (one input coordinate of `down_proj`). It is read at the last token of the
trajectory, the same position the head probe and the residual probe use.

**Known issues (2026-11-20):** this script splits LEXam folds by row, its "best single neuron (held-out)" value is
selected on test rows, and it uses the labels stored in the feature file. See "Known issues" in `rq2/README.md`;
`rq2/unified_rerun/unit_sweep2.py` has `--raw` and `--group_key` for the first and last point.

## Files

- `extract_neurons.py`: one forward pass per solution. Saves the neuron activations of every layer, plus the per-head
  `o_proj` inputs and the residual from the same pass, to `<out_dir>/neuron_feats.npz`.
- `neuron_probe.py`: trains and compares the probes. Every score is for a held-out problem (5 folds of problems, seed 0).
  Neurons are ranked by single-neuron AUROC on the training rows only, then the best K go into one `train_probe.clf`.

## Run (from the repo root)

```bash
python -m experiments.neuron_probe.extract_neurons out/aime_gpt-5.1_none --model /path/to/Qwen3-8B
python experiments/neuron_probe/neuron_probe.py --code . --dirs out/aime_gpt-5.1_none --layer 32 --out neu_aime.json
```

`--layer` is the residual layer used for the reference residual probe. Passing several `--dirs` that hold different
solutions of the same problems also reports the within-problem AUROC and the problem-level AUROC.

Storage: Qwen3-8B has 36 x 12,288 = 442,368 neurons, about 0.9 MB per solution in float16 (AIME, 933 solutions: 1.25 GB).
The extraction is written for dense decoder layers with `self_attn.o_proj` and `mlp.down_proj` (Llama, Qwen2.5, Qwen3).

## What is compared

| name | inputs |
|---|---|
| `resid` | residual at `--layer` |
| `head20` / `headrand20` | top-20 heads ranked on training rows / 20 random heads (20 x 128 = 2560 inputs) |
| `neuron20` ... `neuron2560` | the K best neurons, K = 20, 128, 512, 2560 |
| `neuronrand2560` | 2560 random neurons |
| `neuronlayer_best` | all neurons of one layer, the layer picked on training rows |

## Results (Qwen3-8B reader, AUROC, seed 0, single run)

| data | head20 | neuron20 | neuron128 | neuron512 | neuron2560 | random 2560 |
|---|---|---|---|---|---|---|
| GPT-5.1, AIME | 0.893 | 0.877 | 0.893 | 0.894 | 0.889 | 0.874 |
| GPT-5.1, Fresh | 0.806 | 0.779 | 0.794 | 0.797 | 0.801 | 0.799 |
| GPT-5.1, OmniMath | 0.881 | 0.853 | 0.875 | 0.885 | 0.880 | 0.874 |
| GPT-5.1, MedXpertQA | 0.679 | 0.613 | 0.627 | 0.638 | 0.656 | 0.649 |
| GPT-5.1, LEXam | 0.823 | 0.749 | 0.779 | 0.802 | 0.817 | 0.808 |

Twenty neurons are below twenty heads on every dataset (by 0.016 to 0.074; the interval includes 0 only on Fresh). With
the same number of inputs (2560 neurons vs 20 heads x 128) the two are within 0.006 on the math sets and LEXam; on
MedXpertQA heads stay 0.023 higher. Randomly chosen neurons are within about 0.01 of the selected ones.

LEXam and MedXpertQA numbers here use the labels in the raw files the features were extracted from, which predate the
parser fix in commit 6b99539, so they can differ slightly from the main tables.
