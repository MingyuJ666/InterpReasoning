# RQ3: Probe-Weighted Voting and On-Demand Sampling

Offline replay and probe-scoring scripts for repeated sampling with five DeepSeek-V4-Pro solutions per problem (Section 5, Table 5, and Figures 6–9).

## Reproduce Table 5

Run from the repository root (CPU only, requires `numpy` and `scipy`):

```bash
python rq3/replay.py nsel
python rq3/table.py nsel
```

`replay.py` loads the parsed answers from `out/<dataset>_dsv4s{1..5}_none/raw.jsonl` and the out-of-fold probe scores from `rq3/scores/`, evaluates fixed-budget and on-demand stopping across cyclic sample orders with 2,000 paired bootstrap resamples, and writes `rq3/results/replay_nsel.json`. `table.py` formats the Table 5 columns.

## Directory Layout

- `replay.py`, `table.py` — voting replay, matched-budget interpolation, bootstrap intervals, and Table 5 formatter.
- `scores/head/` — out-of-fold 20-head probe scores (`S_head20`) for Qwen3.5-9B and Qwen3-8B, plus Qwen3.5-9B prompted-judge scores (`judge`).
- `scores/neuron/` — out-of-fold MLP neuron-probe scores (`S_nsel` selected by inner 5-fold CV over `N in {20, 128, 512, 2560, 5120}`, plus fixed `S_n<N>`).
- `features/q35_full_judge.py`, `features/q35_neu_extract.py` — GPU extraction of final-token head features, prompted-judge log-probabilities, and MLP neuron activations on the five-solution sets.
- `probe_scores/q35_ds_probe.py`, `probe_scores/nprobe.py` — problem-grouped 5-fold cross-validation scripts that produce the `.scores.npz` files in `scores/`.
- `baselines/self_conf.py` — queries verbalized confidence (`--mode verbal`) or `P(True)` (`--mode ptrue`) for the generator self-confidence baseline; when saved under `rq3/scores/selfconf/` (or Qwen3-8B judge scores under `rq3/scores/judge_qwen3/`), `replay.py` includes those rows automatically.
