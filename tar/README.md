# TAR (Track 3, in-domain) — agentic per-task pipeline

Our stronger TAR system: an **agentic, per-task-routed** pipeline that reaches **~0.6144 (9-task
mean)** on the public leaderboard using only public training data + test-time techniques (no
test-set labels). Each of the 10 tasks is routed to whichever model + decoding strategy scores best
for that task.

## Architecture

```
                         questions.json
                               │
              ┌────────────────┴────────────────┐
              ▼                                  ▼
     Cosmos3-Super (NVIDIA)            Qwen3-VL-8B-Instruct + LoRA
     closed-form reasoning            style-matched to AICity train
              │                                  │
   ┌──────────┴──────────┐         ┌─────────────┼──────────────┐
   ▼                     ▼         ▼             ▼              ▼
  BCQ  (BoN n=15)   MCQ (BoN n=15  Temporal Loc   7 open-ended   Hybrid OE
  majority          + logprob      (Phase-5       tasks (BoN n=5  (BCQ_OE/MCQ_OE:
                    optscore)      temporal LoRA) + BERTScore     Cosmos3 letter
                                                  centroid)       + Qwen body)
```

## Per-task routing

| Task | Model | Decoding |
|---|---|---|
| BCQ | Cosmos3-Super | BoN n=15 majority vote |
| MCQ | Cosmos3-Super | BoN n=15 majority + per-option logprob optscore |
| BCQ_OE / MCQ_OE | Hybrid | Cosmos3 letter/Yes-No + Qwen body when they agree |
| Temporal localization | Qwen3-VL-8B + Phase-5 temporal LoRA | BoN n=15 (greedy) |
| Causal / Scene / Temporal-desc / Open-QA / Summarization | Qwen3-VL-8B (Phase-3 generalist) | BoN n=5 + BERTScore-F1 centroid |

## Techniques

- **Open-ended BoN + BERTScore centroid** — the OE metric is pairwise BERTScore, so the sample most
  similar to all others (medoid) is most likely correct (self-consistency under the eval metric).
- **Inference scaling** — 32 frames, 90k px, BoN n=15 for closed-form tasks.
- **Cosmos3-Super** for closed-form reasoning (BCQ/MCQ).
- **Phase-5 temporal LoRA** (rank 64) and **Phase-5c MCQ-with-reasoning LoRA** (rank 32), both
  trained only on AICity train items, stacked on the Phase-3 generalist.
- **Logprob optscore** — per MCQ option, read the model's `logP(Yes)` from a verification query;
  flip only on high model confidence (never on external labels).
- **Hybrid letter+body combiner** for BCQ_OE/MCQ_OE.

## Files

```
src/
  build_sft_data.py            train annotations -> ms-swift SFT JSONL (train split only)
  aicity_prompts*.py           per-task prompt wrappers
  aicity_io.py                 questions/submission IO
  run_sft_inference_bon.py     closed-form BoN majority/median (BCQ/MCQ/temporal)
  run_oe_bon_centroid.py       open-ended BoN + BERTScore centroid
  run_mcq_optscore_logprob.py  per-option logprob Yes/No optscore
  run_agentic_inference.py     router + worker cascade
  agent/ , agent_v3/           agentic router / ReAct tool modules
submit_jobs/                   example SLURM (SFT phases 3/5/5c, LoRA merge, vLLM servers)
```

## Checkpoints (Hugging Face)

Qwen3-VL-8B LoRA specialists on the Hub (`jxb1st/aicity2026-track3-7-8`):

| Subfolder | Role | Base |
|---|---|---|
| `tar_qwen3vl8b_generalist` | Phase-3 generalist (all 10 tasks) | `Qwen/Qwen3-VL-8B-Instruct` |
| `tar_qwen3vl8b_temporal` | Phase-5 temporal-localization specialist | Phase-3 generalist (merged) |
| `tar_qwen3vl8b_mcq` | Phase-5c MCQ-with-reasoning specialist | Phase-3 generalist (merged) |

**Stacking:** the temporal and MCQ specialists are LoRA trained *on top of the merged Phase-3
generalist*. To use them: load `Qwen/Qwen3-VL-8B-Instruct` → apply/merge the generalist adapter
(`submit_jobs/sft_merge_lora.slurm`) → apply the specialist adapter. BCQ/MCQ closed-form answers use
the **Cosmos3-Super** base model (not shipped here; from NVIDIA).

## Reproduction (sketch)

```bash
# 1. Build SFT data from train annotations
python src/build_sft_data.py --full

# 2. Train Phase-3 generalist, then merge; train Phase-5 / Phase-5c specialists (edit paths in the slurm)
sbatch submit_jobs/sft_qwen3vl_phase3_noreason.slurm
sbatch submit_jobs/sft_merge_lora.slurm
sbatch submit_jobs/sft_qwen3vl_phase5_temporal.slurm
sbatch submit_jobs/sft_qwen3vl_phase5c_mcq_with_reasoning.slurm

# 3. Serve models + run per-task inference
sbatch submit_jobs/vllm_qwen3vl_8b_server_tp8_scaled.slurm
sbatch submit_jobs/vllm_cosmos3_super_server.slurm
python src/run_sft_inference_bon.py     # BCQ/MCQ/temporal
python src/run_oe_bon_centroid.py       # 5 open-ended tasks
python src/run_mcq_optscore_logprob.py  # MCQ optscore
```

The agentic path (`run_agentic_inference.py`) optionally routes hard items through a Gemini/Qwen
worker cascade; it needs a `GEMINI_API_KEY` in the environment (never commit keys).
