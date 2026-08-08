#!/bin/bash
#SBATCH --job-name=aicity_infer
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
# 8-GPU data-parallel inference with ms-swift (pt backend) for a trained LoRA adapter.
# Required env:
#   BASE     base model dir (Cosmos-Reason1-7B)
#   ADAPTER  LoRA checkpoint dir (outputs/<exp>/checkpoint-XXX)
#   MANIFEST infer jsonl (data/<track>/{val_infer,test_infer}.jsonl)
#   OUT      output dir (predictions land here)
#   TAG      label for files (e.g. tar_test)
# Optional: MAX_NEW_TOKENS (default 2048), TEMP (default 0)
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/cluster_env.sh"
mkdir -p slurm_logs
: "${BASE:?}"; : "${ADAPTER:?}"; : "${MANIFEST:?}"; : "${OUT:?}"; : "${TAG:?}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"; TEMP="${TEMP:-0}"

source ~/.bashrc 2>/dev/null || true
module load gcc/11.5.0; module load cuda/12.4.0
ENV=${SWIFT_ENV}
cd ${PROJECT_ROOT}
export HF_HOME=${HF_CACHE} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"
export FORCE_QWENVL_VIDEO_READER=decord
export FPS=${FPS:-2} VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN=8192

mkdir -p "$OUT/shards"
$ENV/bin/python src/split_jsonl.py --inp "$MANIFEST" --out_prefix "$OUT/shards/$TAG" --n 8

pids=()
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i $ENV/bin/swift infer \
    --model "$BASE" --model_type qwen2_5_vl --template qwen2_5_vl \
    --adapters "$ADAPTER" \
    --val_dataset "$OUT/shards/$TAG.$i.jsonl" \
    --infer_backend pt \
    --max_new_tokens "$MAX_NEW_TOKENS" --temperature "$TEMP" \
    --result_path "$OUT/shards/${TAG}_result.$i.jsonl" \
    > "$OUT/shards/${TAG}_infer.$i.log" 2>&1 &
  pids+=($!)
done
echo "launched 8 infer shards: ${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ "$fail" = 1 ] && { echo "ERROR: an infer shard failed; see $OUT/shards/*.log"; exit 1; }

cat "$OUT/shards/${TAG}_result."*.jsonl > "$OUT/${TAG}_result.jsonl"
$ENV/bin/python src/build_submission.py \
  --infer_result "$OUT/${TAG}_result.jsonl" --manifest "$MANIFEST" \
  --out_csv "$OUT/${TAG}_submission.csv"
echo "DONE -> $OUT/${TAG}_submission.csv"
