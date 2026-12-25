# RQ2: Representation Comparisons and Controls

Scripts for comparing attention-head, MLP-neuron, and residual-stream readouts (Section 4, Figure 3, and Appendix E.2).
For single-neuron and few-neuron transfer from AIME to Omni-MATH (Figure 4), see `experiments/neuron_transfer/`.

## Scripts

- `unit_sweep.py` — 5-fold CV AUROC across head counts (`K`) and neuron counts (`N`) against a fixed-layer residual baseline, using `neuron_feats.npz` from `experiments/neuron_probe/extract_neurons.py`. Saved Qwen3-8B summaries are in `results/u_<dataset>.json`.
- `source_probe.py` — compares reader probes against question/solution TF-IDF and length controls.
- `c_tune.py` — checks probe sensitivity when logistic-regression regularization `C` is tuned inside each training fold.
- `patch_attn_mlp.py` — activation patching of attention vs. MLP outputs on edited solutions and fact-recall pairs.

## Usage

Run from the repository root:

```bash
# Extract dense-reader neuron, head, and residual features
python -m experiments.neuron_probe.extract_neurons out/aime_gpt-5.1_none --model Qwen/Qwen3-8B

# Unit-count sweep (pass --group_key dataset_id on LEXam)
python rq2/unit_sweep.py --code . --dirs out/aime_gpt-5.1_none --layer 32 \
    --raw out/aime_gpt-5.1_none/raw.jsonl --out rq2/results/u_aime.json

python rq2/unit_sweep.py --code . --dirs out/lexam_gpt-5.1_none --layer 36 \
    --raw out/lexam_gpt-5.1_none/raw.jsonl --group_key dataset_id --out rq2/results/u_lexam.json

# TF-IDF lexical control and inner-fold C tuning
python rq2/source_probe.py --code . --dirs out/aime_gpt-5.1_none \
    --text out/aime_gpt-5.1_none/raw.jsonl --layer 32 --out src_aime.json

python rq2/c_tune.py --dirs out/lexam_gpt-5.1_none --layer 36 \
    --raw out/lexam_gpt-5.1_none/raw.jsonl --group_key dataset_id --out ct_lexam.json
```
