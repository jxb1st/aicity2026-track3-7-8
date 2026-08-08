#!/bin/bash
#SBATCH --job-name=aicity_train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1500G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue
#
# (resumability via per-epoch checkpoints + --resume_from_checkpoint on requeue; no SIGUSR1 trap)
# Per-track Cosmos-Reason1-7B LoRA SFT (ms-swift). Resumable. 8xH200.
# Required env (set via --export or `sbatch --export=ALL,EXP=...`):
#   EXP        experiment name (== job-name, dir under outputs/)
#   TRAIN      path to train.jsonl
#   EPOCHS, LORA_RANK, LORA_ALPHA, LR, PER_DEV_BS, GRAD_ACCUM
# Optional: VAL (ignored for loss; we score externally), MAX_LEN
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/cluster_env.sh"
mkdir -p slurm_logs

: "${EXP:?set EXP}"; : "${TRAIN:?set TRAIN}"
: "${EPOCHS:?}"; : "${LORA_RANK:?}"; : "${LORA_ALPHA:?}"; : "${LR:?}"
: "${PER_DEV_BS:?}"; : "${GRAD_ACCUM:?}"
MAX_LEN="${MAX_LEN:-12288}"
# model is parameterizable (default Cosmos-7B); set for Qwen3-VL etc.
MODEL="${MODEL:-${MODEL_ROOT}/Cosmos-Reason1-7B}"
MODEL_TYPE="${MODEL_TYPE:-qwen2_5_vl}"
TEMPLATE="${TEMPLATE:-qwen2_5_vl}"
DEEPSPEED="${DEEPSPEED:-zero2}"

source ~/.bashrc 2>/dev/null || true
module load gcc/11.5.0
module load cuda/12.4.0
ENV=${SWIFT_ENV}
cd ${PROJECT_ROOT}

export HF_HOME=${HF_CACHE}
export HF_DATASETS_CACHE=${HF_CACHE}/datasets   # keep arrow map-cache off quota'd FS
export TMPDIR=${TMPDIR}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"
export FORCE_QWENVL_VIDEO_READER=decord
# MODEL_SEQ_LEN bounds TOTAL video tokens (8192->~7.4k, 16384->~14k); default 128000 -> all dropped.
MODEL_SEQ_LEN="${MODEL_SEQ_LEN:-8192}"
export FPS=2 VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=aicity_track3
# offline: compute nodes may lack internet (would hang an online run); sync from login node later
# via `wandb sync $WANDB_DIR/wandb/offline-*`. wandb dir on scratch (project FS is full).
export WANDB_MODE=offline
export WANDB_DIR=${WANDB_DIR}
mkdir -p "$WANDB_DIR"

OUT=outputs/$EXP
mkdir -p "$OUT"
STATUS="$OUT/status_${SLURM_JOB_ID}.txt"
echo "[$(date -Is)] starting $EXP train=$TRAIN epochs=$EPOCHS lora=$LORA_RANK/$LORA_ALPHA lr=$LR bs=$PER_DEV_BS x$GRAD_ACCUM x8" > "$STATUS"

# Resume: ms-swift writes checkpoint-* under $OUT (add_version false keeps a stable dir).
RESUME=""
LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [ -n "$LAST" ]; then
  RESUME="--resume_from_checkpoint $LAST"
  echo "[$(date -Is)] resuming from $LAST" >> "$STATUS"
fi

# single-node 8-GPU: ms-swift spawns 8 torchrun procs via NPROC_PER_NODE (no srun wrapper)
echo "[$(date -Is)] model=$MODEL type=$MODEL_TYPE ds=$DEEPSPEED" >> "$STATUS"
$ENV/bin/swift sft \
  --model "$MODEL" \
  --model_type "$MODEL_TYPE" --template "$TEMPLATE" \
  --dataset "$TRAIN" \
  --tuner_type lora \
  --lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --torch_dtype bfloat16 --attn_impl flash_attn \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size "$PER_DEV_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate "$LR" --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --max_length "$MAX_LEN" --truncation_strategy delete \
  --gradient_checkpointing true \
  --save_strategy epoch --save_total_limit 12 \
  --logging_steps 10 --dataloader_num_workers 8 \
  --add_version false \
  --deepspeed "$DEEPSPEED" \
  --report_to wandb --run_name "$EXP" \
  --output_dir "$OUT" $RESUME \
  2>&1 | tee -a "$OUT/train_${SLURM_JOB_ID}.log"

echo "[$(date -Is)] DONE rc=${PIPESTATUS[0]}" >> "$STATUS"
