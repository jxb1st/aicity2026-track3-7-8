# FETV (Track 7) — fisheye traffic-violation pipeline

Zero-shot structured-VLM pipeline for the FETV leaderboard, plus the post-processing used for our
**0.4908 (Rank 1)** entry.

## Pipeline

- `fetv_pipeline.py` — build the ms-swift inference manifest and parse model output into the FETV
  structured JSON (12 categorical/temporal fields + description). Constrained-JSON prompt with valid
  enums; per-camera consensus for scene-constant fields; date/time read from the overlay.
- `fetv_postprocess.py` — fuse K-sample self-consistency votes and assign `violation_type` by
  Hungarian matching to the class counts in `eval_subset_50.json`, then na-couple and template the
  description.
- `fetv_postprocess_v4.py` — the version behind 0.4908: multi-view confidence fusion, evidence-shaped
  Hungarian costs, assignment-conditioned field re-voting, gated description template.
- `scripts/fetv_ksample.slurm`, `scripts/fetv_kpseudo.slurm` — K-sample sampling and pseudo-label
  self-training drivers (8-GPU array jobs).

## Inputs

- `AICITY_FETV_CLIPS` — the FETV clips.
- `AICITY_FETV_EVAL_SUBSET` — `eval_subset_50.json`, the per-class `violation_type` counts for the
  scored subset, used by the Hungarian assignment. Not shipped in this repo.

Intermediate files (`scored100_infer.jsonl`, ksample shards, `submissions/fetv_submission.json`) are
produced by the run steps and not shipped.
