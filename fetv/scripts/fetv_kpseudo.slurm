#!/bin/bash
#SBATCH --job-name=fetv_kpseudo
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/../../scripts/cluster_env.sh"
source ~/.bashrc 2>/dev/null||true; module load gcc/11.5.0; module load cuda/12.4.0
cd ${PROJECT_ROOT}
SFT=${SWIFT_ENV}/bin
export HF_HOME=${HF_CACHE} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"
export FORCE_QWENVL_VIDEO_READER=decord FPS=2 VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN=8192
Q=${MODEL_ROOT}/Qwen3-VL-32B-Instruct
ADPT=$(ls -d outputs/fetv_pseudo_qwen3vl32/checkpoint-* | sort -t- -k2 -n | tail -1)
O=outputs/fetv_kpseudo; SRC=outputs/fetv_ksample/shards; mkdir -p $O
i=$SLURM_ARRAY_TASK_ID
K=6
for k in $(seq 1 $K); do
  OUT=$O/res.$i.k$k.jsonl
  if [ -f "$OUT" ] && [ "$(wc -l <$OUT 2>/dev/null)" = "$(wc -l <$SRC/sh.$i.jsonl)" ]; then continue; fi
  $SFT/swift infer --model $Q --model_type qwen3_vl --template qwen3_vl \
    --adapters "$ADPT" \
    --val_dataset $SRC/sh.$i.jsonl --infer_backend pt --max_new_tokens 640 \
    --temperature 0.7 --top_p 0.9 --seed $k \
    --result_path $OUT > $O/infer.$i.k$k.log 2>&1
  echo "shard $i k$k done: $(wc -l <$OUT)"
done
echo "shard $i ALL K done (adapter=$ADPT)"
