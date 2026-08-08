#!/bin/bash
#SBATCH --job-name=sft_qwen3vl_phase5_temporal_specialist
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

# Phase 5: temporal-localization SPECIALIST (agentic pipeline component).
#
# Goal: a model used ONLY for the 80 test temporal_localization items, while
# the other 9 tasks come from the SOTA 0.5473 model. Since this LoRA is
# never used on other tasks, we can train aggressively on temporal data
# without anti-forgetting concerns.
#
# Recipe deltas vs Phase 4 (gentle anti-forgetting patch):
#   - Base:   Phase 3 merged  -> Tier 0 merged (current SOTA base)
#   - Data:   6342 (84% temporal + 16% other) -> 3615 (100% temporal_loc)
#   - Data src: Gemini relabel -> original AICity train annotations
#   - LoRA rank:  16   -> 64    (specialist, large capacity)
#   - LoRA alpha: 32   -> 128   (scale with rank)
#   - LR:        3e-5  -> 1e-4  (Tier 0 standard)
#   - Epochs:     2    -> 3
#   - Visual:    16f/65k px -> 32f/90k px (matches scaled inference)
#   - Targets:   with <reasoning> -> <answer>{...}</answer> only (Tier 0 style)
#   - Bs/grad_accum: 2/2 -> 3/4 (effective 96, gradient_checkpointing on)

set -eo pipefail
mkdir -p slurm_logs outputs/sft_qwen3vl_phase5_temporal_specialist

source ~/.bashrc
module load gcc/11.5.0
module load cuda/12.4.0

conda activate /path/to/conda/envs/sft_swift
cd .

export HF_HOME=./.cache/huggingface
export TRANSFORMERS_CACHE=./.cache/huggingface
export USE_HF=1
# Scaled visual budget — matches inference (scaled vLLM 32f + 90k px)
export VIDEO_MAX_PIXELS=90000
export FPS_MAX_FRAMES=32

export WANDB_PROJECT="aicity_track3_sft"
export WANDB_NAME="phase5_temporal_specialist_r64_lr1e4_ep3_scaled"
export WANDB_TAGS="phase5,temporal,specialist,scaled"

DATA_JSONL="${DATA_JSONL:-tmp/sft_phase5_temporal_only.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/sft_qwen3vl_phase5_temporal_specialist}"
BASE_MODEL="${BASE_MODEL:-./outputs/sft_qwen3vl_phase3_noreason_merged}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
NPROC_PER_NODE=8

echo "[sft/p5] base:    ${BASE_MODEL}"
echo "[sft/p5] data:    ${DATA_JSONL}"
echo "[sft/p5] out:     ${OUT_DIR}"
echo "[sft/p5] epochs:  ${NUM_EPOCHS}"
echo "[sft/p5] VIDEO_MAX_PIXELS=${VIDEO_MAX_PIXELS}  FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"
echo "[sft/p5] $(date)"

# Resume detection
LATEST_CKPT=""
if compgen -G "${OUT_DIR}/v*/checkpoint-*" > /dev/null 2>&1; then
    LATEST_CKPT=$(ls -td ${OUT_DIR}/v*/checkpoint-* | head -1)
fi
RESUME_ARG=""
if [ -n "$LATEST_CKPT" ]; then
    echo "[sft/p5] resuming from: $LATEST_CKPT"
    RESUME_ARG="--resume_from_checkpoint $LATEST_CKPT"
fi

# Memory at scale: ~8000 visual tokens per item. bs=3 + grad_checkpointing
# verified to fit ~80-100 GB / 141 (per Phase 5/scaled earlier).
# Effective batch = 8 GPU × 3 × 4 grad_acc = 96 (matches scaled SFT recipe)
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
    --learning_rate 1e-4 \
    --lora_rank 64 \
    --lora_alpha 128 \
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

echo "[sft/p5] DONE at $(date)"
echo "OK at $(date)" > outputs/sft_qwen3vl_phase5_temporal_status.txt
