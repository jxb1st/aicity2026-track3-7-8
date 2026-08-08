#!/bin/bash
#SBATCH --job-name=psi_unified_ct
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
set -eo pipefail
source "$(dirname "$(readlink -f "$0")")/cluster_env.sh"
mkdir -p slurm_logs
source ~/.bashrc 2>/dev/null || true; module load gcc/11.5.0; module load cuda/12.4.0
ENV=${SWIFT_ENV}
cd ${PROJECT_ROOT}
export HF_HOME=${HF_CACHE} HF_DATASETS_CACHE=${HF_CACHE}/datasets
export TMPDIR=${TMPDIR} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${EXTRA_PYLIBS:+$EXTRA_PYLIBS:}$PYTHONPATH"
export FORCE_QWENVL_VIDEO_READER=decord
export FPS=2 VIDEO_MAX_PIXELS=802816 MAX_PIXELS=802816 MODEL_SEQ_LEN=8192
export NPROC_PER_NODE=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DIR=${WANDB_DIR} WANDB_PROJECT=aicity_track3
export MASTER_PORT=$((29100+RANDOM%800))
mkdir -p "$WANDB_DIR"

EXP="${EXP:-psi_unified_ct}"
OUT=outputs/$EXP; mkdir -p "$OUT"

# TRAIN: the "psi_heavy" mix = PSI train (data/psi/train.jsonl) upsampled ~4x, concatenated with a
# ~1/4-size random replay slice of the TAR train set (data/tar/train.jsonl) so the unified model
# keeps TAR ability. Build it yourself, e.g.:
#   for i in 1 2 3 4; do cat data/psi/train.jsonl; done  > mix.jsonl
#   shuf -n "$(( $(wc -l < data/psi/train.jsonl) ))" data/tar/train.jsonl >> mix.jsonl
#   shuf mix.jsonl > "$DATA_ROOT/psi_heavy/train.jsonl"
TRAIN="${TRAIN:-${DATA_ROOT}/psi_heavy/train.jsonl}"

# TAR_CKPT: the TAR LoRA adapter to continue-finetune from. Copy your best TAR checkpoint's adapter
# (adapter_model.safetensors + adapter_config.json) into this dir and, in its trainer_state.json,
# reset "global_step": 0 and "epoch": 0.0 — otherwise ms-swift's --resume_only_model reads the old
# global_step (> max_steps) and the run exits immediately having trained nothing.
TAR_CKPT="${TAR_CKPT:-outputs/tar_init_for_psi}"

# Resumability: if OUT already has checkpoints (requeue), full-resume from latest;
# else first run -> load TAR adapter weights only (resume_only_model) and train on new data.
LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [ -n "$LAST" ]; then
  RESUME="--resume_from_checkpoint $LAST"
else
  RESUME="--resume_from_checkpoint $TAR_CKPT --resume_only_model true"
fi
echo "[$(date -Is)] EXP=$EXP resume=($RESUME) train=$TRAIN" > "$OUT/status_${SLURM_JOB_ID}.txt"

$ENV/bin/swift sft \
  --model ${MODEL_ROOT}/Qwen3-VL-32B-Instruct \
  --model_type qwen3_vl --template qwen3_vl \
  --dataset "$TRAIN" \
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 \
  --target_modules all-linear --freeze_vit true \
  --torch_dtype bfloat16 --attn_impl flash_attn \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
  --learning_rate 5e-5 --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --max_length 12288 --truncation_strategy delete \
  --gradient_checkpointing true \
  --save_strategy epoch --save_total_limit 5 \
  --logging_steps 5 --dataloader_num_workers 8 \
  --add_version false --deepspeed zero3 \
  --report_to wandb --run_name "$EXP" \
  --output_dir "$OUT" $RESUME \
  2>&1 | tee -a "$OUT/train_${SLURM_JOB_ID}.log"
echo "[$(date -Is)] DONE rc=${PIPESTATUS[0]}" >> "$OUT/status_${SLURM_JOB_ID}.txt"
