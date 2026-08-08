"""Convert AI City Track 3 training annotations → ms-swift SFT JSONL.

Reads 10 task-type JSONs from ./data/aicity_track3/annotations/train/
and produces a single train.jsonl in ms-swift's expected format:

    {"messages": [{"role":"system",...}, {"role":"user",...}, {"role":"assistant",...}],
     "videos": ["/abs/path/to/video.mp4"]}

The user message wraps the question with the task-specific TASK_WRAPPERS prompt
(reused from src/aicity_prompts.py — same system + wrappers V2 inference uses),
plus the `<video>` token at the front so ms-swift knows where the video goes.
The assistant message uses the canonical envelope:
    <reasoning>{gt_reasoning}</reasoning>
    <answer>{gt_answer}</answer>

Sampling:
- --phase1 (5000 items): proportional stratified sample across the 10 task types
- --phase2 (full): use all 44,040 items

Usage:
    python src/build_sft_data.py --phase1 --out tmp/sft_phase1.jsonl
    python src/build_sft_data.py --phase2 --out tmp/sft_phase2.jsonl
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from aicity_prompts import (  # noqa: E402
    SYSTEM_PROMPT, SYSTEM_PROMPT_NO_REASONING, TASK_WRAPPERS,
)

ANN_DIR = Path("./data/aicity_track3/annotations/train")
VIDEO_DIR = Path("./data/aicity_track3/videos")

# Per-task counts in the full training set (from official spec)
TASK_COUNTS = {
    "bcq": 7340,
    "bcq_openended": 7340,
    "mcq": 3670,
    "mcq_openended": 3670,
    "open_qa": 3670,
    "scene_description": 3670,
    "video_summarization": 3670,
    "temporal_localization": 3670,
    "temporal_description": 3670,
    "causal_linkage": 3670,
}
TOTAL_ITEMS = sum(TASK_COUNTS.values())  # 44,040


def _format_user(task_type: str, question: str) -> str:
    """Wrap question with task-specific prompt + <video> token."""
    wrapper = TASK_WRAPPERS.get(task_type, "{question}")
    user_text = wrapper.format(question=question)
    # Replace the <video>...</video> placeholder used by V2/V3 prompt with
    # ms-swift's bare <video> token.
    user_text = user_text.replace("<video></video>\n", "").replace("<video></video>", "")
    return "<video>" + user_text


def _format_assistant(answer: str, reasoning: str, no_reasoning: bool) -> str:
    """Assistant envelope. Tier 0 ablation: drop the noisy auto-pseudo-labeled
    reasoning entirely and train only on the answer."""
    if no_reasoning:
        return f"<answer>{answer.strip()}</answer>"
    return f"<reasoning>{reasoning.strip()}</reasoning>\n<answer>{answer.strip()}</answer>"


def _build_record(item: dict, task_type: str, no_reasoning: bool) -> dict | None:
    """Convert one annotation item to ms-swift JSONL record. Returns None if
    the source video is missing (so we don't poison training with broken paths)."""
    video_id = item["video_id"]
    vp = VIDEO_DIR / video_id
    if not vp.is_file():
        return None
    system_prompt = (
        SYSTEM_PROMPT_NO_REASONING if no_reasoning else SYSTEM_PROMPT
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _format_user(task_type, item["question"])},
            {"role": "assistant",
             "content": _format_assistant(item["answer"], item["reasoning"],
                                          no_reasoning)},
        ],
        "videos": [str(vp)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--phase1", action="store_true",
                       help="Stratified-sample ~5000 items across 10 task types.")
    group.add_argument("--phase2", action="store_true",
                       help="Use the full 44,040-item train set.")
    group.add_argument("--n_per_task", type=int, default=None,
                       help="Take exactly N items per task (override).")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--ann_dir", type=Path, default=ANN_DIR,
        help=f"Default: {ANN_DIR}",
    )
    ap.add_argument(
        "--no_reasoning", action="store_true",
        help="Tier 0 ablation: drop the <reasoning>...</reasoning> block and "
             "train only on <answer>...</answer>. Also switches to the "
             "no-reasoning system prompt.",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Decide how many items per task
    if args.phase1:
        target_total = 5000
    elif args.phase2:
        target_total = TOTAL_ITEMS
    else:
        target_total = None  # n_per_task path

    n_written = 0
    n_missing = 0
    per_task_taken: dict[str, int] = {}
    with open(args.out, "w") as fout:
        for task_type, full_n in TASK_COUNTS.items():
            ann_path = args.ann_dir / f"{task_type}.json"
            doc = json.load(open(ann_path))
            items = doc.get("items", doc) if isinstance(doc, dict) else doc

            if args.n_per_task is not None:
                target_n = min(args.n_per_task, len(items))
            elif args.phase1:
                # Proportional stratified: same fraction across tasks
                target_n = max(1, round(len(items) * (target_total / TOTAL_ITEMS)))
            else:
                target_n = len(items)

            # Shuffle deterministically then take first N (so we can extend
            # later without re-picking already-trained items)
            indices = list(range(len(items)))
            rng.shuffle(indices)
            taken = 0
            for idx in indices:
                if taken >= target_n:
                    break
                rec = _build_record(items[idx], task_type, args.no_reasoning)
                if rec is None:
                    n_missing += 1
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                taken += 1
                n_written += 1
            per_task_taken[task_type] = taken
            print(f"  {task_type:25s}: target={target_n:5d}  taken={taken:5d}  "
                  f"missing_video={n_missing}", flush=True)

    print()
    print(f"wrote {n_written} records to {args.out}")
    print(f"per-task breakdown:")
    for t, c in per_task_taken.items():
        print(f"  {t:25s}: {c:5d}")
    if n_missing:
        print(f"warn: {n_missing} items dropped due to missing video files")


if __name__ == "__main__":
    main()
