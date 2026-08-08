# Methods

The TAR + PSI pipelines. FETV (Track 7) has its own pipeline under [`../fetv/`](../fetv/).

## Metrics

- **TAR** — unweighted mean over 9 tasks (`bcq`, `mcq`, `bcq_openended`, `mcq_openended`,
  `open_qa`, `causal_linkage`, `scene_description`, `temporal_description`,
  `video_summarization`). Extraction tasks use accuracy; free-text tasks use BERTScore. Scored by
  the official `evaluate.py` (wrapped by `src/score_tar.py`).
- **PSI** — Final ×100 = mean of BCQ macro-F1, Open-QA cue-F1 (sentence-embedding cosine matching,
  threshold 0.55), MCQ accuracy, temporal-localization mIoU. `src/score_psi.py` is our local
  reconstruction for model selection; the leaderboard value is authoritative.

## Pipeline

1. **Data** — `convert_taovl.py` turns the official `tao-vl-reason` JSON into ms-swift video-SFT
   rows and inference manifests. The held-out val split is carved at the **video** level (no clip
   from a training video leaks into val). CoT targets use `<think>...</think>\n\n<answer>`.
2. **Train** — LoRA (rank 16, α 32, dropout 0.05, ViT frozen) on Cosmos-Reason1-7B (a
   Qwen2.5-VL–based physical-AI reasoning VLM, domain-matched to driving video) or
   Qwen3-VL-32B-Instruct, via ms-swift + DeepSpeed ZeRO-2/3 on 8×H200. Training frame rate fps 2,
   `MODEL_SEQ_LEN=8192` (~7.4k video tokens), `max_length` 12288.
3. **Select** — `eval_*_checkpoints.slurm` scores every saved checkpoint on held-out val; keep the
   best. `<think>` is stripped before scoring (the official scorer reads raw prediction text).
4. **Infer & fuse** — sharded `swift infer` (pt backend) or `infer_vllm.py` for n-sampling;
   `pool_swift_results.py` + `sc_aggregate.py` fuse per task (Yes/No & letter majority vote,
   median temporal interval, MBR-medoid for free text). `build_submission.py` writes the CSV.

## Key findings (PSI)

- **Dense-frame inference breaks the perception ceiling.** Raising the *inference* frame rate from
  fps 2 → fps 8 (same weights, resolution, prompt) lifted MCQ accuracy from **0.587 → 0.7826 on the
  leaderboard (+0.196)**. The ~0.65 fps-2 MCQ ceiling was identical across 7B/8B/32B — scale never
  moved it; frame coverage did. Sweep: fps 8 optimal, fps 12 flat, fps 16 degrades.
- **Temporal must keep the training frame rate.** The temporal head learns a frame→timestamp
  mapping at fps 2; changing the rate collapses temporal mIoU 0.73 → 0.14. So decode MCQ at fps 8
  but temporal at fps 2.
- **Greedy > self-consistency** for these confident finetuned models (val 74.4 → 67.5 with k=5,
  temp 0.7). Sampling adds noise voting cannot recover.
- **Heterogeneous ensemble helps, homogeneous hurts.** Cosmos×Qwen3 per-task fusion lifted val
  74.39 → 76.61; two Qwen3 checkpoints instead collapsed BCQ.
- **Negative results:** interval calibration, cue-trimming, BCQ class-balance calibration,
  cue-agreement pooling, source-annotation RAG / few-shot injection, higher spatial resolution —
  all ≤ the greedy baseline.

### Reproducing the dense-frame PSI result (66.78)

The shipped inference scripts read `FPS` from the environment (default 2). To reproduce the headline
number, decode MCQ at fps 8 and everything else at the fps-2 training rate, then merge:

```bash
python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_mcq.jsonl  --include mcq
python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_rest.jsonl --exclude mcq
FPS=8 BASE=... ADAPTER=... MANIFEST=data/psi/test_mcq.jsonl  OUT=out TAG=psi_mcq  sbatch scripts/infer.slurm
FPS=2 BASE=... ADAPTER=... MANIFEST=data/psi/test_rest.jsonl OUT=out TAG=psi_rest sbatch scripts/infer.slurm
# merge the two disjoint CSVs (see README quickstart step 5)
```

The model-selection eval (`eval_psi_checkpoints.slurm`) runs uniformly at fps 2; the dense-frame
split is applied only at final test inference.

## Unified system (`scripts/train_psi_unified.slurm`)

Track 3 asks for one system across the boards a team enters. The submitted PSI result used a
PSI-specialized finetune; the remediation continue-finetunes a single Qwen3-VL-32B LoRA from the
TAR model on PSI data (`--resume_from_checkpoint <tar_ckpt> --resume_only_model true`, then
full-resume on requeue), so one checkpoint serves both boards. Trade-off: the dense-frame lever
does **not** transfer to the multi-task model (MCQ 0.70 → 0.65 at fps 8), so the unified model
uses fps 2. Validation is on held-out val (the leaderboard is frozen post-deadline).
