# Single-Neuron and Few-Neuron Transfer (Figure 4)

Code and precomputed neuron-level summary statistics for Figure 4 (`AIME -> Omni-MATH` MLP neuron transfer across `Llama-3.1-8B-Instruct`, `Qwen3-8B`, and `Qwen3.5-9B`).

## Quick verification on CPU (from saved summaries)

```bash
python experiments/neuron_transfer/plot_neuron_map.py
```

This prints all Figure 4 values (including `Qwen3.5-9B` top-1 neuron `0.829` on Omni-MATH and `Llama-3.1-8B` top-5 probe `0.765` on Omni-MATH) and renders `experiments/neuron_transfer/out/rq2_neuron_map.pdf`.

## Full GPU re-extraction and scoring

```bash
NV_REPO=. NV_MODEL=Qwen/Qwen3.5-9B python experiments/neuron_transfer/extract_neurons.py aime omnimath fresh
NV_REPO=. NV_MODEL=Qwen/Qwen3.5-9B NV_RESID_LAYER=20 NEURON_DS=aime,omnimath,fresh NEURON_OUT=data_math.json \
    python experiments/neuron_transfer/analyze_neurons.py
```
