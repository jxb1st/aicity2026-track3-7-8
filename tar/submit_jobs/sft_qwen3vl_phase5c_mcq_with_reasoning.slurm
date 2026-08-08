#!/bin/bash
#SBATCH --job-name=sft_qwen3vl_phase5c_mcq_reasoning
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
#SBATCH --signal=B:USR1@120

# Phase 5c: MCQ SPECIALIST with REASONING in training targets.
#
# Hypothesis: Phase 5a MCQ (no_reasoning) was scored 0.7750 same as SOTA —
# net zero despite 21 different predictions = letter-only memorization
# overfit. Adding reasoning to training targets forces the model to
# "think before commit", which should help 4-way option discrimination
# on OOD test set.
#
# Data: 3615 train MCQ items with original (human-written) reasoning.
#       Target: <reasoning>R</reasoning>\n<answer>X</answer>
#       Median target length: 771 chars (~150-200 tokens).
#
# Recipe deltas vs Phase 5a MCQ (which overfit):
#   - Targets:  <answer>X</answer> -> <reasoning>R</reasoning>\n<answer>X</answer>
#   - System:   NO_REASONING -> standard SYSTEM_PROMPT (with reasoning instr)
#   - LoRA rank: 64 -> 32  (lower capacity, avoid letter-memorize)
#   - LR: 1e-4 -> 5e-5  (slow learning, prevent rapid overfit)
#   - Epochs: kept at 3 (longer targets need full training)

set -eo pipefail
mkdir -p slurm_logs outputs/sft_qwen3vl_phase5c_mcq_with_reasoning

source ~/.bashrc
module load gcc/11.5.0
module load cuda/12.4.0
conda activate /path/to/conda/envs/sft_swift
cd .

export HF_HOME=./.cache/huggingface
export TRANSFORMERS_CACHE=./.cache/huggingface
export USE_HF=1
# Scaled visual budget — matches inference
export VIDEO_MAX_PIXELS=90000
export FPS_MAX_FRAMES=32

export WANDB_PROJECT="aicity_track3_sft"
export WANDB_NAME="phase5c_mcq_reasoning_r32_lr5e5_ep3_scaled"
export WANDB_TAGS="phase5c,mcq,reasoning,specialist,scaled"

DATA_JSONL="${DATA_JSONL:-tmp/sft_phase5c_mcq_with_reasoning.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/sft_qwen3vl_phase5c_mcq_with_reasoning}"
BASE_MODEL="${BASE_MODEL:-./outputs/sft_qwen3vl_phase3_noreason_merged}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
NPROC_PER_NODE=8

echo "[sft/p5c-mcq] base:    ${BASE_MODEL}"
echo "[sft/p5c-mcq] data:    ${DATA_JSONL}"
echo "[sft/p5c-mcq] out:     ${OUT_DIR}"
echo "[sft/p5c-mcq] epochs:  ${NUM_EPOCHS}"
echo "[sft/p5c-mcq] VIDEO_MAX_PIXELS=${VIDEO_MAX_PIXELS}  FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"
echo "[sft/p5c-mcq] $(date)"

LATEST_CKPT=""
if compgen -G "${OUT_DIR}/v*/checkpoint-*" > /dev/null 2>&1; then
    LATEST_CKPT=$(ls -td ${OUT_DIR}/v*/checkpoint-* | head -1)
fi
RESUME_ARG=""
if [ -n "$LATEST_CKPT" ]; then
    echo "[sft/p5c-mcq] resuming from: $LATEST_CKPT"
    RESUME_ARG="--resume_from_checkpoint $LATEST_CKPT"
fi

NPROC_PER_NODE=${NPROC_PER_NODE} \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
srun swift sft \
    --model "${BASE_MODEL}" \
    --dataset "${DATA_JSONL}" \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs "${NUM_EPOCHS}" \
    --per_device_train_batch_size 3 \
    --gradient_accumulation_steps 4 \
    --learning_rate 5e-5 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing true \
    --attn_impl flash_attn \
    --max_length 12288 \
    --warmup_ratio 0.03 \
    --logging_steps 5 \
    --save_steps 100 \
    --save_total_limit 5 \
    --output_dir "${OUT_DIR}" \
    --report_to wandb \
    --dataloader_num_workers 2 \
    --dataset_num_proc 8 \
    --deepspeed zero2 \
    $RESUME_ARG

echo "[sft/p5c-mcq] DONE at $(date)"
echo "OK at $(date)" > outputs/sft_qwen3vl_phase5c_mcq_with_reasoning_status.txt
