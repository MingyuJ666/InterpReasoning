source /venv/main/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false OPENAI_API_KEY=unused PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
W=/workspace/a100; mkdir -p $W/res
python -c "from huggingface_hub import snapshot_download as s; print('DL14', s('Qwen/Qwen3-14B', allow_patterns=['*.safetensors','*.json','*.txt']))"
( python -c "from huggingface_hub import snapshot_download as s; print('DL32', s('Qwen/Qwen3-32B', allow_patterns=['*.safetensors','*.json','*.txt']))" > $W/dl32.log 2>&1 ) &
python $W/eqcheck.py Qwen/Qwen3-14B 0,4,20,40 2>&1 | grep -E "^T |Error|Traceback"; echo EQ_DONE
run_extract(){ t=$1; M=$2; L=$3; cd $W/orig_$t
  for d in aime fresh omnimath; do python -u -m extract.extract_prefill --out_dir out/${d}_gpt-5.1_none --model $M --layers $L 2>&1 | grep -E "^saved|Error|Traceback"; echo "PREFILLED $t $d $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; done; }
run_probe(){ t=$1; cd $W/orig_$t
  python -u train_probe.py out/aime_gpt-5.1_none out/fresh_gpt-5.1_none > r_tp_aime_fresh.txt 2>&1
  python -u train_probe.py out/aime_gpt-5.1_none out/omnimath_gpt-5.1_none > r_tp_aime_omni.txt 2>&1
  python -u train_probe.py out/fresh_gpt-5.1_none > r_tp_fresh.txt 2>&1
  python -u train_probe.py out/omnimath_gpt-5.1_none > r_tp_omni.txt 2>&1
  cp r_tp_*.txt $W/res/ 2>/dev/null; mkdir -p $W/res/$t; cp r_*.txt $W/res/$t/; echo "PROBEDONE $t"; }
run_heads(){ t=$1; shift; cd $W/orig_$t
  for spec in "$@"; do a=${spec%%:*}; b=${spec#*:}; name=r_h_${a}${b:+_$b}.txt
    python -u -m experiments.probe_heads out/${a}_gpt-5.1_none ${b:+out/${b}_gpt-5.1_none} > $name 2>&1; mkdir -p $W/res/$t; cp $name $W/res/$t/; echo "HEAD $t $spec"; done; }
run_extract q14 Qwen/Qwen3-14B 0,4,8,12,16,20,24,28,32,36,40
run_probe q14
until grep -qE "^DL32|Error" $W/dl32.log; do sleep 15; done; echo DL32_OK
run_extract q32 Qwen/Qwen3-32B 0,8,16,24,32,40,48,56,64
run_probe q32
run_heads q14 aime:fresh aime:omnimath fresh: omnimath:
run_heads q32 aime:fresh aime:omnimath fresh: omnimath:
echo ALLDONE
