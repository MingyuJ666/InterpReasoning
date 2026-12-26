# RQ1: Error Detection and Generalization

Scripts for detecting incorrect final answers in closed-model solutions using a frozen open-weight reader (Section 3, Tables 1, 3, and 4, and Figure 2).

## Scripts

- `extract_heads.py` — extracts final-token attention-head (and Gated DeltaNet value-head) features for dense or hybrid readers.
- `table2_nested_cv.py` — nested 5-fold CV for residual, head, and neuron probes (main detection table).
- `probe_heads.py`, `probe_resid.py` — standalone within-dataset and source-to-target head/residual probes.
- `ood_eval.py` — cross-dataset transfer from AIME to Fresh-2025, Omni-MATH, LEXam, and MedXpertQA (Table 3).
- `probe_by_year.py` — AIME stratification by contest year and problem number using the fixed midpoint layer-16 Llama residual probe (Table 4).
- `probe_head_step.py`, `probe_head_step_qwen35.py` — pre-answer prefix probing across solution steps on dense readers and Qwen3.5-9B (Figure 2).

## Usage

Run from the repository root:

```bash
# Residual-stream and head feature extraction
python -m extract.extract_prefill --out_dir out/aime_gpt-5.1_none
python -m rq1.extract_heads out/aime_gpt-5.1_none --model Qwen/Qwen3.5-9B --all_heads

# Nested 5-fold CV (pass --group_key dataset_id on LEXam)
python -m rq1.table2_nested_cv out/aime_gpt-5.1_none --head_file head_feats_all.npz

# Cross-dataset transfer from AIME (Table 3)
python -m rq1.ood_eval --src out/aime_gpt-5.1_none \
    --tgt out/fresh_gpt-5.1_none out/omnimath_gpt-5.1_none out/lexam_gpt-5.1_none out/medxpertqa_gpt-5.1_none \
    --head_file head_feats_all.npz --seeds 0

# AIME stratification (Table 4) and pre-answer prefix probing (Figure 2)
python -m rq1.probe_by_year out/aime_gpt-5.1_none
python -m rq1.probe_head_step out/fresh_gpt-5.1_none --K 20
```
