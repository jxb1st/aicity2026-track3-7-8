#!/bin/bash
#SBATCH --job-name=tar_eval_ckpts
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1500G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue
#
# Evaluate every TAR LoRA checkpoint on the held-out val set with the OFFICIAL TAR scorer (override
# MANIFEST/GT to score a stratified subset instead). 8-GPU sharded pt inference; winner runs on test.
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/cluster_env.sh"
mkdir -p slurm_logs
source ~/.bashrc 2>/dev/null || true
module load gcc/11.5.0; module load cuda/12.4.0
SFT=${SWIFT_ENV}/bin
VLM=${SCORE_ENV}/bin
cd ${PROJECT_ROOT}
export HF_HOME=${HF_CACHE} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"   # decord for infer
export FORCE_QWENVL_VIDEO_READER=decord
export FPS=${FPS:-2} VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN=8192

BASE=${BASE:-${MODEL_ROOT}/Cosmos-Reason1-7B}
MODEL_TYPE=${MODEL_TYPE:-qwen2_5_vl}
TEMPLATE=${TEMPLATE:-qwen2_5_vl}
EXP=${EXP:-tar_cosmos_lora_r16}
MANIFEST=${MANIFEST:-data/tar/val_infer.jsonl}
GT=${GT:-data/tar/val_gt.json}
SUMM=outputs/$EXP/val_ckpt_scores.tsv
echo -e "checkpoint\tmean\tdetail" > "$SUMM"

for CKPT in $(ls -d outputs/$EXP/checkpoint-* | sort -t- -k2 -n); do
  TAG="val_$(basename $CKPT)"; SH=outputs/$EXP/eval/$TAG; mkdir -p "$SH"
  echo "=== eval $CKPT ($(date)) ==="
  $SFT/python src/split_jsonl.py --inp "$MANIFEST" --out_prefix "$SH/sh" --n 8
  pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $SFT/swift infer \
      --model "$BASE" --model_type "$MODEL_TYPE" --template "$TEMPLATE" \
      --adapters "$CKPT" --val_dataset "$SH/sh.$i.jsonl" \
      --infer_backend pt --max_new_tokens 2048 --temperature 0 \
      --result_path "$SH/res.$i.jsonl" > "$SH/infer.$i.log" 2>&1 &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" = 1 ] && { echo "INFER FAIL $TAG"; continue; }
  cat "$SH/res."*.jsonl > "$SH/result.jsonl"
  $SFT/python src/build_submission.py --infer_result "$SH/result.jsonl" --manifest "$MANIFEST" --out_csv "$SH/submission.csv"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $VLM/python src/score_tar.py --gt "$GT" \
      --submission "$SH/submission.csv" --out "$SH/score.json" > "$SH/score.txt" 2>&1 || true
  $SFT/python - "$CKPT" "$SH/score.json" "$SUMM" <<'PY'
import json,sys
ckpt,sj,summ=sys.argv[1:4]
try: r=json.load(open(sj)); m=r.get("metrics",r)
except Exception: m={}
mean=m.get("mean","")
open(summ,"a").write(f"{ckpt}\t{mean}\t{json.dumps(m)}\n")
print("scored",ckpt,"mean",mean)
PY
done
echo "=== TAR val-subset scores per checkpoint ==="; cat "$SUMM"
echo "=== BEST ==="; tail -n +2 "$SUMM" | sort -t$'\t' -k2 -gr | head -1
