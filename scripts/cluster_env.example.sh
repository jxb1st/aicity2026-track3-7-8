#!/bin/bash
# ---------------------------------------------------------------------------
# Cluster configuration for the SLURM scripts in this repo.
#
# Every *.slurm here sources this file. Edit the values below for your cluster,
# then submit with `sbatch scripts/<job>.slurm`. The SBATCH --account / --partition
# directives are read by SLURM *before* this file is sourced, so set those two
# inline in each .slurm (search for YOUR_ACCOUNT) or pass them on the sbatch CLI:
#     sbatch --account=my_acct --partition=my_part scripts/train.slurm
#
# The scripts were developed on 8xH200 nodes with ms-swift 4.2.3, PyTorch (cu124)
# and flash-attn 2.7.4.post1. `module load ...` lines are cluster-specific — adjust.
# ---------------------------------------------------------------------------

# Repo root (this file lives in <root>/scripts/).
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Conda envs (absolute paths to the env dirs, NOT the bin/).
#   SWIFT_ENV : has ms-swift, torch(cu124), flash-attn, decord, transformers
#   SCORE_ENV : has pandas/numpy/bert_score/sentence-transformers for the scorers
export SWIFT_ENV="${SWIFT_ENV:-/path/to/conda/envs/sft_swift}"
export SCORE_ENV="${SCORE_ENV:-/path/to/conda/envs/scoring}"

# Data / models / caches.
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"        # holds *_infer.jsonl, val_gt.json, psi_heavy/, ...
export MODEL_ROOT="${MODEL_ROOT:-$PROJECT_ROOT/models}"    # local HF model dirs (Cosmos-Reason1-7B, Qwen3-VL-32B-Instruct, ...)
export HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_ROOT/wandb}"
export TMPDIR="${TMPDIR:-/tmp}"

# Optional extra PYTHONPATH entries (leave empty if not needed on your cluster):
#   EXTRA_PYLIBS  : e.g. a prebuilt decord for `swift infer`
#   SCORE_PYLIBS  : e.g. sentence-transformers for the PSI scorer
export EXTRA_PYLIBS="${EXTRA_PYLIBS:-}"
export SCORE_PYLIBS="${SCORE_PYLIBS:-}"
