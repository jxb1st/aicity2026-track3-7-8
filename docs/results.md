# Results

Public leaderboards score a fixed 50% subset of the test set.

## PSI-VQA (Track 8) — clean, our strongest result

| Metric | Value | Note |
|---|---|---|
| BCQ macro-F1 | 0.5714 | |
| Open-QA cue-F1 | 0.6120 | |
| MCQ accuracy | 0.7826 | dense-frame (fps 8) |
| Temporal mIoU | 0.7052 | field-best in competition |
| **Final ×100** | **66.78** | Rank 1; baseline 59.68 (**+7.10**) |

Held-out val (93 items) for model selection: single Cosmos-7B ≈ 74.4; Cosmos×Qwen3 heterogeneous
ensemble ≈ 76.6.

## TAR (Track 3) — in-domain

| Metric | Value | Note |
|---|---|---|
| 9-task mean (agentic per-task pipeline) | **~0.6144** | Cosmos3-Super + Qwen3-VL-8B specialists; see [`../tar/`](../tar/) |

Public training data + test-time techniques (BoN, BERTScore centroid, logprob optscore, per-task
specialists). The full pipeline and reproduction are documented in [`../tar/README.md`](../tar/README.md).

## FETV (Track 7)

| | Description | Categorical | Final |
|---|---|---|---|
| Leaderboard entry | 0.4148 | 0.5658 | **0.4908** (Rank 1) |

See [`../fetv/README.md`](../fetv/README.md) for the pipeline.
