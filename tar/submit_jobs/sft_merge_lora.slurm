#!/bin/bash
#SBATCH --job-name=sft_merge_lora
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Merge a SFT LoRA adapter into the base Qwen3-VL-8B and save the full merged
# model to disk. vLLM can then serve the merged model with no adapter-loading
# overhead. Quick — ~3-5 min on H200.
#
# Inputs:
#   ADAPTER_DIR (env): path to the SFT checkpoint dir holding the LoRA adapter
#       (e.g. outputs/sft_qwen3vl_phase1/checkpoint-156)
#   OUT_DIR (env): where to write the merged model
#       (e.g. outputs/sft_qwen3vl_phase1_merged)
#
# Usage:
#   sbatch --export=ALL,ADAPTER_DIR=outputs/sft_qwen3vl_phase1/checkpoint-156,\
#OUT_DIR=outputs/sft_qwen3vl_phase1_merged \
#          submit_jobs/sft_merge_lora.slurm

set -eo pipefail
mkdir -p slurm_logs outputs

source ~/.bashrc
module load gcc/11.5.0
module load cuda/12.4.0

conda activate /path/to/conda/envs/sft_swift
cd .

export HF_HOME=./.cache/huggingface
export TRANSFORMERS_CACHE=./.cache/huggingface
# ms-swift defaults to ModelScope; force HuggingFace (already cached locally)
export USE_HF=1

if [ -z "${ADAPTER_DIR}" ]; then
    echo "[merge] ADAPTER_DIR env var required (e.g. outputs/sft_qwen3vl_phase1/checkpoint-N)"
    exit 1
fi
OUT_DIR="${OUT_DIR:-${ADAPTER_DIR}_merged}"

echo "[merge] adapter: ${ADAPTER_DIR}"
echo "[merge] output:  ${OUT_DIR}"
echo "[merge] $(date)"

srun swift export \
    --adapters "${ADAPTER_DIR}" \
    --merge_lora true \
    --output_dir "${OUT_DIR}"

echo "[merge] DONE at $(date)"
ls -lh "${OUT_DIR}" | head -20
echo "OK at $(date) ; merged=${OUT_DIR}" > outputs/sft_merge_status.txt
