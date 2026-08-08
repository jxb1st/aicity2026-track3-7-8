#!/bin/bash
#SBATCH --job-name=vllm_cosmos3_super
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=750G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --requeue

# Serve nvidia/Cosmos3-Super with vLLM 0.21 in Reasoner mode.
# Caller passes STATUS_FILE + PID_FILE; this script writes the URL once vLLM is up.

set -eo pipefail
mkdir -p slurm_logs

source ~/.bashrc
module load gcc/11.5.0
module load cuda/12.4.0
conda activate /path/to/conda/envs/cosmos_vllm
cd .

export HF_HOME=./.cache/huggingface
export TRANSFORMERS_CACHE=./.cache/huggingface
# Redirect compile caches to a scratch filesystem (home has 10GB quota; torch inductor
# fills it up fast on 65B model compile)
export TORCHINDUCTOR_CACHE_DIR=./.cache/cache/torchinductor
export TRITON_CACHE_DIR=./.cache/cache/triton
export VLLM_CACHE_ROOT=./.cache/cache/vllm
export XDG_CACHE_HOME=./.cache/cache/xdg
mkdir -p $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR $VLLM_CACHE_ROOT $XDG_CACHE_HOME
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_DEEP_GEMM=0
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_USE_DEEP_GEMM_E8M0=0
export VLLM_MOE_USE_DEEP_GEMM=0

# Use locally downloaded snapshot — avoids any HF lookup
MODEL_DIR=nvidia/Cosmos3-Super

NODE=$(hostname -s)
PORT=8000
URL="http://${NODE}:${PORT}/v1"

# Background: serve
echo "[vllm/cosmos3] starting on ${NODE}:${PORT} at $(date)"
echo "[vllm/cosmos3] model: ${MODEL_DIR}"

vllm serve "${MODEL_DIR}" \
    --hf-overrides '{"architectures": ["Cosmos3ReasonerForConditionalGeneration"]}' \
    --tensor-parallel-size 4 \
    --mm-encoder-tp-mode data \
    --async-scheduling \
    --allowed-local-media-path / \
    --media-io-kwargs '{"video": {"num_frames": -1}}' \
    --host 0.0.0.0 \
    --port ${PORT} \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --served-model-name cosmos3-super-reasoner \
    > slurm_logs/vllm_cosmos3_${SLURM_JOB_ID}.serve.log 2>&1 &

SERVE_PID=$!
echo $SERVE_PID > "${PID_FILE}"
echo "[vllm/cosmos3] serve pid: ${SERVE_PID}"

# Wait for /models to respond, then write URL
for i in $(seq 1 360); do
    code=$(curl -s -o /dev/null -w "%{http_code}" "${URL}/models" 2>/dev/null || echo 000)
    if [ "$code" = "200" ]; then
        echo "${URL}" > "${STATUS_FILE}"
        echo "[vllm/cosmos3] UP at $(date), URL=${URL}"
        break
    fi
    sleep 10
done

# Stay alive while serve runs, exit cleanly on signal
wait $SERVE_PID
