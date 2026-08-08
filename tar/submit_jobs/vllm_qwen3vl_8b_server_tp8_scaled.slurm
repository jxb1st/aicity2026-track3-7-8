#!/bin/bash
#SBATCH --job-name=vllm_qwen3vl_8b_tp8_scaled
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1500G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# Scaled-inference variant of vllm_qwen3vl_8b_server_tp8.slurm.
#
# Forces Qwen3-VL video preprocessing to:
#   - up to 32 frames per video (vs the vLLM default ~16)
#   - up to 90000 pixels per frame (vs the training default 65536)
# via --mm-processor-kwargs. This lets us A/B inference-time scaling
# without re-training. Model is OOD vs SFT (16 frames @ 65k px) but
# IN-distribution vs Qwen3-VL-8B-Instruct pretrain (variable frame budget).

set -eo pipefail

mkdir -p slurm_logs outputs/agentic_v1

source ~/.bashrc
conda activate /path/to/conda/envs/aura
cd .

export HF_HOME=./.cache/huggingface
export VLLM_LOGGING_LEVEL=INFO
export VLLM_CACHE_ROOT=./.cache/vllm_cache
export TORCHINDUCTOR_CACHE_DIR=./.cache/torch_compile_cache
export TRITON_CACHE_DIR=./.cache/triton_cache
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
PORT=8000
HOSTNAME_REAL=$(hostname -s)
URL="http://${HOSTNAME_REAL}:${PORT}/v1"
STATUS_FILE="${STATUS_FILE:-outputs/agentic_v1/vllm_scaled.txt}"
PID_FILE="${PID_FILE:-outputs/agentic_v1/vllm_scaled.pid}"

echo "$URL" > "${STATUS_FILE}.tmp"
mv "${STATUS_FILE}.tmp" "$STATUS_FILE"

echo "[server] hostname=${HOSTNAME_REAL} port=${PORT} url=${URL}"
echo "[server] model=${MODEL}"
echo "[server] tensor-parallel-size=8"
echo "[server] mm-processor-kwargs: video_max_pixels=90000 fps_max_frames=32"
echo "[server] status file: ${STATUS_FILE}"
echo "$$" > "$PID_FILE"

cleanup() {
    echo "[server] received signal, clearing status file"
    : > "$STATUS_FILE"
    exit 0
}
trap cleanup SIGTERM SIGINT USR1

# Same as base TP=8 server, BUT --mm-processor-kwargs forces Qwen3-VL's
# video preprocessor to:
#   - sample up to 32 frames (FPS-driven, capped at 32)
#   - allow up to 90000 pixels per frame (~300x300 effective)
# Per-frame visual-token count grows ~1.4x, total visual tokens ~2.8x vs
# the SFT defaults. Should still fit max-model-len=32768.
srun vllm serve "${MODEL}" \
    --served-model-name "Qwen/Qwen3-VL-8B-Instruct" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --tensor-parallel-size 8 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"video": 1, "image": 4}' \
    --allowed-local-media-path / \
    --dtype bfloat16 \
    --enforce-eager \
    --mm-processor-kwargs '{"video_max_pixels": 90000, "fps_max_frames": 32}'

: > "$STATUS_FILE"
