V=/root/q35/bin/python; export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 TOKENIZERS_PARALLELISM=false OPENAI_API_KEY=unused PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/root/models/Qwen3.5-9B; mkdir -p /root/work/res
$V /root/work/eqcheck.py $M 0,4,16,32 2>&1 | grep -E "^T |Error|Traceback"; echo EQ_DONE
cd /root/work/orig_q35
for d in aime fresh omnimath; do $V -u -m extract.extract_prefill --out_dir out/${d}_gpt-5.1_none --model $M --layers 0,4,8,12,16,20,24,28,32 2>&1 | grep -E "^saved|Error|Traceback"; echo "Q35PREFILLED $d"; done
$V -u train_probe.py out/aime_gpt-5.1_none out/fresh_gpt-5.1_none > r_tp_aime_fresh.txt 2>&1
$V -u train_probe.py out/aime_gpt-5.1_none out/omnimath_gpt-5.1_none > r_tp_aime_omni.txt 2>&1
$V -u train_probe.py out/fresh_gpt-5.1_none > r_tp_fresh.txt 2>&1
$V -u train_probe.py out/omnimath_gpt-5.1_none > r_tp_omni.txt 2>&1
cp r_*.txt /root/work/res/; echo Q35PROBEDONE
$V -u -m experiments.probe_heads out/aime_gpt-5.1_none out/fresh_gpt-5.1_none > r_h_aime_fresh.txt 2>&1; cp r_h_*.txt /root/work/res/; echo Q35HEAD1
$V -u -m experiments.probe_heads out/aime_gpt-5.1_none out/omnimath_gpt-5.1_none > r_h_aime_omni.txt 2>&1; cp r_h_*.txt /root/work/res/; echo Q35HEAD2
$V -u -m experiments.probe_heads out/fresh_gpt-5.1_none > r_h_fresh.txt 2>&1; cp r_h_*.txt /root/work/res/; echo Q35HEAD3
$V -u -m experiments.probe_heads out/omnimath_gpt-5.1_none > r_h_omni.txt 2>&1; cp r_h_*.txt /root/work/res/; echo Q35HEAD4
echo Q35ALLDONE
