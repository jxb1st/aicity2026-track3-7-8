#!/bin/bash
# Data / model locations read by the Python in src/ (and fetv/).
# Copy to configs/env.sh, edit, then `source configs/env.sh` before running.

# Root that holds the two tao-vl-reason dataset trees.
export AICITY_DATA_ROOT="${AICITY_DATA_ROOT:-./data}"

# TAR (track 3) tree: expects annotations/train/*.json, annotations_test/test/{test.json,evaluate.py}, videos/...
export AICITY_TRACK3_DIR="${AICITY_TRACK3_DIR:-$AICITY_DATA_ROOT/aicity_track3}"

# PSI (track 8) tree: expects train/*.json, train/videos/..., test_public/*_questions.json
export AICITY_PSI_DIR="${AICITY_PSI_DIR:-$AICITY_DATA_ROOT/psi_vqa}"

# Official TAR scorer (ships inside the TAR test split). score_tar.py imports it.
export AICITY_TAR_EVALUATOR="${AICITY_TAR_EVALUATOR:-$AICITY_TRACK3_DIR/annotations_test/test/evaluate.py}"

# vLLM allowed local media root (must be an ancestor of every video path fed to infer_vllm.py).
export ALLOWED_MEDIA_ROOT="${ALLOWED_MEDIA_ROOT:-$AICITY_DATA_ROOT}"

# Local model dirs. Used only to compose the BASE=... path shown in the README quickstart; the
# SLURM scripts read MODEL_ROOT from scripts/cluster_env.sh instead (not this variable).
export AICITY_MODEL_ROOT="${AICITY_MODEL_ROOT:-./models}"

# Inference video budget (match training). infer_vllm.py reads these.
export FPS="${FPS:-2}"
export VIDEO_MAX_PIXELS_INFER="${VIDEO_MAX_PIXELS_INFER:-282240}"

# --- FETV (Track 7) pipeline (see fetv/README.md) ---
# AICITY_FETV_EVAL_SUBSET is the violation_type class-count file (eval_subset_50.json); not shipped.
export AICITY_FETV_CLIPS="${AICITY_FETV_CLIPS:-$AICITY_DATA_ROOT/fetv/FETV_public_clips}"
export AICITY_FETV_EVAL_SUBSET="${AICITY_FETV_EVAL_SUBSET:-$AICITY_DATA_ROOT/fetv/eval_subset_50.json}"
