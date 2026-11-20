source ~/venvs/tts/bin/activate
cd ~/experiments/rq2fix
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
U=~/experiments/unit_sweep
st() { echo "$1 exit=$2" >> status.txt; }
for spec in fresh:12 aime:32 omnimath:24 medxpertqa:24 lexam:36; do
  IFS=: read nm l <<< "$spec"
  extra=""; [ "$nm" = lexam ] && extra="--group_key dataset_id"
  ( python code/c_tune.py --dirs $U/out/${nm}_gpt-5.1_none --layer $l --raw $U/lab/raw/$nm.jsonl $extra --jobs 3 --out ct_$nm.json > ct_$nm.log 2>&1; st ct_$nm $? ) &
done
for spec in medxpertqa:24 lexam:36; do
  IFS=: read nm l <<< "$spec"
  extra=""; [ "$nm" = lexam ] && extra="--group_key dataset_id"
  ( python code/head_neuron2.py --code $U/code --dirs $U/out/${nm}_gpt-5.1_none --layer $l --raw $U/lab/raw/$nm.jsonl $extra --jobs 2 --out hn_$nm.json > hn_$nm.log 2>&1; st hn_$nm $? ) &
  ( python code/source_probe2.py --code $U/code --dirs $U/out/${nm}_gpt-5.1_none --text $U/txt/$nm.jsonl --layer $l --raw $U/lab/raw/$nm.jsonl $extra --jobs 2 --out src_$nm.json > src_$nm.log 2>&1; st src_$nm $? ) &
  ( python code/resid_parts2.py --code $U/code --feat ~/experiments/tts_data/gpt/${nm}_gpt-5.1_none.npz --layer $l --raw $U/lab/raw/$nm.jsonl $extra --jobs 2 --out rp_$nm.json > rp_$nm.log 2>&1; st rp_$nm $? ) &
done
wait
echo ALL_DONE >> status.txt
