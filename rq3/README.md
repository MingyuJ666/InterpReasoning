# rq3/ — probe-weighted voting and on-demand sampling (paper Section "RQ3", Table 5)

DeepSeek-V4-Pro writes five independent solutions per problem (`out/<ds>_dsv4s{1..5}_none/raw.jsonl`: AIME 933,
Fresh-2025 271, LEXam 500, MedXpertQA 500). A frozen reader (Qwen3-8B or Qwen3.5-9B) scores every solution with a probe;
`1 - p(wrong)` is the vote weight, and sampling stops once the leading answer's weight is far enough ahead.

## Reproduce Table 5

```bash
python rq3/replay.py nsel      # numpy + scipy only, about 10 minutes; writes rq3/results/replay_nsel.json
python rq3/table.py nsel       # prints the table rows
```

Checked on 2026-12-01 from a fresh clone: every cell of the following rows equals the paper's Table 5 to the printed
digit, in all six reader–dataset columns: One solution, Majority vote of five, Majority vote, Head-probe vote,
Neuron-probe vote, Agreement only, Head probe (ours), Neuron probe (ours), and Reader as judge for Qwen3.5-9B.
The same run gives the numbers quoted in the text (AIME, Qwen3.5-9B, three solutions: 69.5 → 73.7 head / 73.3 neuron;
solutions needed to match a five-solution vote: 1.98 head, 2.13 neuron).

**Not reproducible from this folder (inputs were lost with a local working directory):**

- `Stated confidence` (AIME and Fresh-2025, four cells): needs DeepSeek's verbalized confidence for each solution.
  Regenerate with `baselines/self_conf.py --mode verbal`, put the result in `scores/selfconf/<ds>_verbal.jsonl`.
- `Reader as judge` for Qwen3-8B (two cells): needs the prompted Qwen3-8B judge scores as
  `scores/judge_qwen3/<ds>_s<k>.npz` (key `p_no_m`).

`replay.py` picks both up automatically when the files exist.

## Files

| file | what it is | status |
|---|---|---|
| `replay.py` | voting and stopping replay, bootstrap intervals | rerun here, matches the paper |
| `table.py` | prints the Table 5 rows from the replay output | rerun here |
| `scores/head/q35ds_<ds>.scores.npz` | Qwen3.5-9B: out-of-fold 20-head probe scores (`S_head20`) and judge scores (`judge`) | original files |
| `scores/head/redo_qwen3_<ds>.scores.npz` | Qwen3-8B: 20-head probe scores, last row of `S_head20` = full read | original files |
| `scores/neuron/<reader>_<ds>.scores.npz` | neuron-probe scores; `S_nsel` = N chosen by an inner five-fold search among 20/128/512/2560/5120, `S_n<N>` = fixed N | original files |
| `probe_scores/q35_ds_probe.py` | fits the 20-head probe (Qwen3.5-9B) | recovered copy, not rerun |
| `probe_scores/redo_replay.py` | fits the 20-head probe (Qwen3-8B); also holds an older early-stopping replay | recovered copy, not rerun |
| `probe_scores/nprobe.py` | fits the neuron probes | recovered copy, not rerun |
| `features/q35_full_judge.py` | Qwen3.5-9B head features and judge scores for the five-solution data | recovered copy, not rerun |
| `features/q35_neu_extract.py` | Qwen3.5-9B neuron features | recovered copy, not rerun |
| `baselines/self_conf.py` | asks DeepSeek for a stated confidence (key read from a local `.env`, never stored) | recovered copy, not rerun |

All scores are out-of-fold: five folds of problems (`StratifiedKFold`, seed 0), probe = `StandardScaler` +
`LogisticRegression(C=0.01, class_weight="balanced")`; heads and neurons are ranked on the training folds only.
"Recovered copy" means the script was restored from session logs after the local folder was lost; the score files it
produced are the originals, but the script itself has not been run again and may differ from the last edited version.
The reader features are too large for the repo.
