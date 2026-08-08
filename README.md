# AI City Challenge 2026 — Track 3 Video-VLM System (TAR / FETV / PSI)

Video question-answering for AI City Challenge 2026 **Track 3 — Anomalous Events in
Transportation**. Track 3 has three leaderboards:

| Board | Domain | Split |
|---|---|---|
| **TAR** | in-domain CCTV traffic anomalies | in-domain |
| **PSI-VQA** | dashcam pedestrian *situated intent* | out-of-domain |
| **FETV** | fisheye traffic-*violation* understanding | out-of-domain |

The approach is uniform: LoRA-finetune a video VLM (Cosmos-Reason1-7B / Qwen3-VL) on the
official `tao-vl-reason` annotations with [ms-swift](https://github.com/modelscope/ms-swift),
then run sharded inference and per-task answer fusion. The one contribution we consider
genuinely transferable is **dense-frame inference for PSI** (raising *inference* frame rate
lifts perception-question accuracy with the same weights) — written up in a separate workshop
paper.

## Results (public leaderboards, 50% test subset)

| Board | Metric | Baseline | Ours | Note |
|---|---|---|---|---|
| **PSI-VQA** | Final ×100 | 59.68 | **66.78** | Rank 1. Clean; public train data only. |
| **TAR** | 9-task mean | — | **~0.6144** | In-domain; agentic per-task pipeline (see [`tar/`](tar/)). |
| **FETV** | Final | 0.4175 | **0.4908** | Rank 1 |

All from public training data + test-time techniques. The strong **TAR** system is the agentic
per-task pipeline in [`tar/`](tar/); PSI uses [`src/`](src/) + [`scripts/`](scripts/); the FETV
pipeline is under [`fetv/`](fetv/).

## Pretrained checkpoints

LoRA adapters are on the Hugging Face Hub:
**[`jxb1st/aicity2026-track3-7-8`](https://huggingface.co/jxb1st/aicity2026-track3-7-8)**

| Subfolder | Base model | Track | Val |
|---|---|---|---|
| `psi_cosmos7b` | `nvidia/Cosmos-Reason1-7B` | PSI (Track 8) | ~74 |
| `psi_qwen3vl32` | `Qwen/Qwen3-VL-32B-Instruct` | PSI (Track 8) | 70.5 |
| `psi_cosmos3nano` | `Cosmos3-Nano-VLM` | PSI (Track 8) | 72.45 |
| `psi_unified_qwen3vl32` | `Qwen/Qwen3-VL-32B-Instruct` | Unified TAR+PSI | 66.23 |
| `tar_qwen3vl8b_generalist` | `Qwen/Qwen3-VL-8B-Instruct` | TAR (Track 3) | pipeline ~0.6144 |
| `tar_qwen3vl8b_temporal` | `Qwen/Qwen3-VL-8B-Instruct` | TAR (Track 3) | temporal specialist |
| `tar_qwen3vl8b_mcq` | `Qwen/Qwen3-VL-8B-Instruct` | TAR (Track 3) | MCQ specialist |
| `fetv_qwen3vl32_pseudo` | `Qwen/Qwen3-VL-32B-Instruct` | FETV (Track 7) | — |

The `tar_qwen3vl8b_*` specialists stack on the merged generalist — see [`tar/README.md`](tar/README.md).

Each is a PEFT LoRA adapter; load it on top of its base model and point `ADAPTER=` in the
inference scripts at the downloaded adapter directory.

## Repository layout

```
aicity2026/
├── src/                     # shared core: PSI pipeline + baseline TAR (strong TAR is in tar/)
│   ├── convert_taovl.py         tao-vl-reason JSON -> ms-swift SFT jsonl + val/test manifests
│   ├── split_jsonl.py           round-robin shard util for data-parallel inference
│   ├── infer_vllm.py            vLLM n-sampling inference (self-consistency / best-of-N)
│   ├── pool_swift_results.py    join `swift infer` outputs back to item_index; pool = ensemble
│   ├── sc_aggregate.py          per-task self-consistency / ensemble fusion -> submission CSV
│   ├── build_submission.py      single-run `swift infer` output -> submission CSV
│   ├── filter_manifest.py       split a manifest by task_type (per-task frame-rate decoding)
│   ├── score_psi.py             local PSI val scorer (reconstruction of the server metric)
│   └── score_tar.py             local TAR val scorer (wraps the official evaluate.py)
├── scripts/                 # example SLURM jobs (8xH200); copy cluster_env.example.sh first
│   ├── cluster_env.example.sh   <-- copy to cluster_env.sh, then EDIT (paths / conda envs / account)
│   ├── train.slurm              per-track LoRA SFT
│   ├── train_psi_unified.slurm  unified TAR->PSI continue-finetune (single-system remediation)
│   ├── eval_psi_checkpoints.slurm / eval_tar_checkpoints.slurm
│   └── infer.slurm              generic 8-GPU sharded inference
├── configs/env.example.sh   # data/model env vars the Python reads
├── docs/                    # methods.md, results.md
├── tar/                     # TAR (Track 3) agentic per-task pipeline (~0.6144) + its README
└── fetv/                    # FETV (Track 7) pipeline (see its README)
```

## Setup

**Environment** (developed on 8×H200, CUDA 12.4). Two conda envs are convenient — one for
training/inference (`ms-swift`), one for scoring (`bert_score`, `sentence-transformers`):

```bash
# training / inference env
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
python -m pip install ms-swift==4.2.3 deepspeed transformers decord vllm wandb
# scoring env
python -m pip install pandas numpy scipy scikit-learn sentence-transformers bert-score
```

See `requirements.txt` for the full list.

**Data & models.** The Python reads data/model locations from environment variables — copy and
edit the example, then `source` it:

```bash
cp configs/env.example.sh configs/env.sh
$EDITOR configs/env.sh      # point at your tao-vl-reason trees + local HF model dirs
source configs/env.sh
```

For the SLURM scripts, also copy the cluster template and edit it (account, partition, conda envs,
model/data roots). `scripts/cluster_env.sh` is git-ignored so your edited copy never gets committed:

```bash
cp scripts/cluster_env.example.sh scripts/cluster_env.sh
$EDITOR scripts/cluster_env.sh
```

Obtain the official `tao-vl-reason` annotations + videos from the
[AI City Challenge](https://www.aicitychallenge.org/) and download base checkpoints
(`Cosmos-Reason1-7B`, `Qwen3-VL-32B-Instruct`) into `$AICITY_MODEL_ROOT`.

## Quickstart

```bash
# 1. Build ms-swift SFT data + held-out val/test manifests (video-level split, no train/val overlap)
python src/convert_taovl.py --dataset psi --mode sft   --target_mode think_answer --out_dir data/psi
python src/convert_taovl.py --dataset psi --mode test  --out_dir data/psi
python src/convert_taovl.py --dataset tar --mode sft   --target_mode think_answer --out_dir data/tar
python src/convert_taovl.py --dataset tar --mode test  --out_dir data/tar

# 2. Train (edit scripts/cluster_env.sh first)
EXP=psi_cosmos_lora_r16 TRAIN=data/psi/train.jsonl EPOCHS=10 \
  LORA_RANK=16 LORA_ALPHA=32 LR=1e-4 PER_DEV_BS=1 GRAD_ACCUM=8 \
  sbatch --export=ALL,EXP,TRAIN,EPOCHS,LORA_RANK,LORA_ALPHA,LR,PER_DEV_BS,GRAD_ACCUM scripts/train.slurm

# 3. Pick the best checkpoint on held-out val
EXP=psi_cosmos_lora_r16 sbatch scripts/eval_psi_checkpoints.slurm

# 4. Inference on test + build submission (uniform fps 2)
BASE=$AICITY_MODEL_ROOT/Cosmos-Reason1-7B ADAPTER=outputs/psi_cosmos_lora_r16/checkpoint-XXX \
  MANIFEST=data/psi/test_infer.jsonl OUT=outputs/psi_cosmos_lora_r16 TAG=psi_test \
  sbatch scripts/infer.slurm

# 5. PSI headline (66.78): dense-frame decoding — MCQ at fps 8, everything else at fps 2, then merge
python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_mcq.jsonl  --include mcq
python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_rest.jsonl --exclude mcq
FPS=8 BASE=$AICITY_MODEL_ROOT/Cosmos-Reason1-7B ADAPTER=outputs/psi_cosmos_lora_r16/checkpoint-XXX \
  MANIFEST=data/psi/test_mcq.jsonl  OUT=outputs/psi_cosmos_lora_r16 TAG=psi_mcq  sbatch scripts/infer.slurm
FPS=2 BASE=$AICITY_MODEL_ROOT/Cosmos-Reason1-7B ADAPTER=outputs/psi_cosmos_lora_r16/checkpoint-XXX \
  MANIFEST=data/psi/test_rest.jsonl OUT=outputs/psi_cosmos_lora_r16 TAG=psi_rest sbatch scripts/infer.slurm
# merge the two disjoint submission CSVs:
O=outputs/psi_cosmos_lora_r16
head -1 "$O/psi_mcq_submission.csv" > "$O/psi_final.csv"
tail -n +2 "$O/psi_mcq_submission.csv"  >> "$O/psi_final.csv"
tail -n +2 "$O/psi_rest_submission.csv" >> "$O/psi_final.csv"
```

For the dense-frame finding, ensemble fusion, and the unified system, see
[`docs/methods.md`](docs/methods.md).

## Notes on the unified system

Track 3 asks for a single system across the leaderboards it enters. Our *submitted* PSI result
came from a PSI-specialized finetune; `scripts/train_psi_unified.slurm` is the remediation — one
Qwen3-VL-32B LoRA continue-finetuned from the TAR model on PSI data, so one checkpoint serves both
boards. `docs/methods.md` records the trade-off (the dense-frame lever does not transfer to the
multi-task model). FETV (Track 7) has its own pipeline under `fetv/`.

## Third-party components

Builds on [ms-swift](https://github.com/modelscope/ms-swift) (Apache-2.0) and uses the
Cosmos-Reason1 / Qwen3-VL model weights under their respective licenses.

## Acknowledgements

[ms-swift](https://github.com/modelscope/ms-swift), NVIDIA Cosmos-Reason1, Qwen3-VL, and the
AI City Challenge 2026 organizers.
