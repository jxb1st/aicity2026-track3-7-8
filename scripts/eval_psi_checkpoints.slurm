#!/bin/bash
#SBATCH --job-name=psi_eval_ckpts
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1500G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue
#
# Evaluate EVERY saved PSI LoRA checkpoint on the held-out val set, score with the PSI scorer,
# and report the best. Then (separately) run the winner on test. 8-GPU sharded pt inference.
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/cluster_env.sh"
mkdir -p slurm_logs
source ~/.bashrc 2>/dev/null || true
module load gcc/11.5.0; module load cuda/12.4.0
SFT=${SWIFT_ENV}/bin
VLM=${SCORE_ENV}/bin
cd ${PROJECT_ROOT}
export HF_HOME=${HF_CACHE} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"
export FORCE_QWENVL_VIDEO_READER=decord
export FPS=${FPS:-2} VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN=8192

BASE=${BASE:-${MODEL_ROOT}/Cosmos-Reason1-7B}
MODEL_TYPE=${MODEL_TYPE:-qwen2_5_vl}
TEMPLATE=${TEMPLATE:-qwen2_5_vl}
EXP=${EXP:-psi_cosmos_lora_r16}
MANIFEST=data/psi/val_infer.jsonl
GT=data/psi/val_gt.json
SUMM=outputs/$EXP/val_ckpt_scores.tsv
echo -e "checkpoint\tfinal_x100\tbcq_macro_f1\tmcq_acc\topenqa_cue_f1\ttemporal_miou" > "$SUMM"

run_infer () {  # $1=adapter dir  $2=tag  $3=manifest
  local ADAPTER=$1 TAG=$2 MAN=$3
  local SH=outputs/$EXP/eval/$TAG; mkdir -p "$SH"
  $SFT/python src/split_jsonl.py --inp "$MAN" --out_prefix "$SH/sh" --n 8
  local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $SFT/swift infer \
      --model "$BASE" --model_type "$MODEL_TYPE" --template "$TEMPLATE" \
      --adapters "$ADAPTER" --val_dataset "$SH/sh.$i.jsonl" \
      --infer_backend pt --max_new_tokens 1024 --temperature 0 \
      --result_path "$SH/res.$i.jsonl" > "$SH/infer.$i.log" 2>&1 &
    pids+=($!)
  done
  local fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" = 1 ] && { echo "INFER FAIL $TAG"; return 1; }
  cat "$SH/res."*.jsonl > "$SH/result.jsonl"
  $SFT/python src/build_submission.py --infer_result "$SH/result.jsonl" --manifest "$MAN" --out_csv "$SH/submission.csv"
}

for CKPT in $(ls -d outputs/$EXP/checkpoint-* | sort -t- -k2 -n); do
  TAG="val_$(basename $CKPT)"
  echo "=== eval $CKPT ($(date)) ==="
  run_infer "$CKPT" "$TAG" "$MANIFEST" || continue
  PYTHONPATH=${SCORE_PYLIBS} $VLM/python src/score_psi.py \
      --gt "$GT" --submission outputs/$EXP/eval/$TAG/submission.csv \
      --out outputs/$EXP/eval/$TAG/score.json > outputs/$EXP/eval/$TAG/score.txt 2>&1 || true
  $SFT/python - "$CKPT" outputs/$EXP/eval/$TAG/score.json "$SUMM" <<'PY'
import json, sys
ckpt, sj, summ = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    m = json.load(open(sj))
except Exception as e:
    m = {}
row = [ckpt, m.get('final_score_x100',''), m.get('bcq_macro_f1',''), m.get('mcq_accuracy',''),
       m.get('openqa_cue_f1',''), m.get('temporal_localization_miou','')]
open(summ,'a').write("\t".join(str(x) for x in row)+"\n")
print("scored", ckpt, m.get('final_score_x100'))
PY
done

echo "=== PSI val scores per checkpoint ==="; cat "$SUMM"
echo "=== BEST ==="; tail -n +2 "$SUMM" | sort -t$'\t' -k2 -gr | head -1
