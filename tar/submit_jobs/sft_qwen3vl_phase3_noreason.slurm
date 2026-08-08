#!/bin/bash
#SBATCH --job-name=sft_qwen3vl_p3_noreason
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1500G
#SBATCH --time=18:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# Tier 0 ablation: same as Phase 3, but trained without the noisy
# auto-pseudo-labeled <reasoning>...</reasoning> block. Target is just
# <answer>...</answer>. Tests whether the noisy reasoning is net-positive
# (model gets to "think" and improves) or net-negative (hallucinations
# leak into output).
#
# Hyperparameters IDENTICAL to Phase 3 (sft_qwen3vl_phase3.slurm) so the
# delta is purely attributable to the reasoning-drop. Do not change any
# of these without also re-running Phase 3 baseline for fair comparison.

set -eo pipefail
mkdir -p slurm_logs outputs/sft_qwen3vl_phase3_noreason

source ~/.bashrc
module load gcc/11.5.0
module load cuda/12.4.0

conda activate /path/to/conda/envs/sft_swift
cd .

export HF_HOME=./.cache/huggingface
export TRANSFORMERS_CACHE=./.cache/huggingface
export USE_HF=1
# Match Phase 3 visual budget exactly
export VIDEO_MAX_PIXELS=65536
export FPS_MAX_FRAMES=16

DATA_JSONL="${DATA_JSONL:-tmp/sft_phase3_noreason.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/sft_qwen3vl_phase3_noreason}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
NPROC_PER_NODE=8

echo "[sft/p3-noreason] data:    ${DATA_JSONL}"
echo "[sft/p3-noreason] out:     ${OUT_DIR}"
echo "[sft/p3-noreason] epochs:  ${NUM_EPOCHS}"
echo "[sft/p3-noreason] VIDEO_MAX_PIXELS=${VIDEO_MAX_PIXELS}  FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"
echo "[sft/p3-noreason] $(date)"

# Resume detection: if a checkpoint exists, swift will auto-resume from
# OUT_DIR/v*/checkpoint-* on requeue (--requeue + --signal above).
if compgen -G "${OUT_DIR}/v*/checkpoint-*" > /dev/null; then
    LATEST_CKPT=$(ls -td ${OUT_DIR}/v*/checkpoint-* | head -1)
    RESUME_FLAG="--resume_from_checkpoint ${LATEST_CKPT}"
    echo "[sft/p3-noreason] resuming from ${LATEST_CKPT}"
else
    RESUME_FLAG=""
fi

# GPU-saturation bump (user-requested): Tier 0 has answer-only targets
# (~30-50% shorter assistant tokens than Phase 3), so we have headroom to
# push per-device batch up. Effective batch goes 32 -> 64 to keep training
# stable per CLAUDE.md ("make batch size as large as possible as long as
# it can fit a H200 GPU; helpful for training stability").
#
#   per_device_train_batch_size: 2 -> 4   (verified: 88 GiB / 141 — fine)
#   gradient_accumulation_steps: 2 -> 2   (kept; eff batch 8*4*2 = 64)
#   dataloader_num_workers:      4 -> 4   (RESTORED — bumping to 8 caused
#                                          host-RAM OOM in 8 GPUs × 8 workers
#                                          = 64 concurrent video decoders)
#
# Job 138209 (bs=4, workers=8) crashed at step ~20 with:
#   "Unable to allocate 36.1 MiB for an array (2, 4728832) float32"
# i.e. system RAM exhausted by 64 dataloader workers. GPU side was only
# 88 GiB / 141 — plenty of headroom on GPU.
NPROC_PER_NODE=${NPROC_PER_NODE} \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
srun swift sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset "${DATA_JSONL}" \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs "${NUM_EPOCHS}" \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing false \
    --attn_impl flash_attn \
    --max_length 4096 \
    --warmup_ratio 0.03 \
    --logging_steps 10 \
    --save_steps 200 \
    --save_total_limit 5 \
    --output_dir "${OUT_DIR}" \
    --report_to none \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --deepspeed zero2 \
    ${RESUME_FLAG}

echo "[sft/p3-noreason] DONE at $(date)"
echo "OK at $(date)" > outputs/sft_phase3_noreason_status.txt
