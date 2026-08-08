"""Single source of truth for AI City Track 3 SFT prompts.

Decisions baked in (see plan + `aicity_code_guidance.md`):

* **System prompt has no view-specific keywords** (no CCTV / fisheye / dashcam /
  surveillance) — the OOD test sets (FishEye8K, PSI dashcam) reframe the visual
  surface while keeping the same task formulations, so we don't want the model
  to latch onto any one viewpoint.
* **Output format**: `<reasoning>...</reasoning>\\n<answer>...</answer>` — both
  blocks on their own. Reasoning *before* answer so CoT actually conditions the
  answer tokens.
* **Task framing** is delivered through the user message; we deliberately keep
  ten short wrappers rather than a single long prompt to avoid teaching the
  model to ignore the task instruction.

Two public functions:

  * `format_train_sample(item) -> dict`
        → `{"messages": [...], "videos": [path]}` for ms-swift JSONL.

  * `format_eval_prompt(item) -> list[dict]`
        → list of chat messages suitable for `processor.apply_chat_template`
        in the SFT inference script.
"""
from pathlib import Path

# Single canonical system prompt. View-keyword-free.
SYSTEM_PROMPT = (
    "You are an expert at analyzing video content for transportation safety. "
    "Watch the video carefully, then answer the user's question. "
    "First produce step-by-step reasoning inside <reasoning> and </reasoning> "
    "tags, then your final answer inside <answer> and </answer> tags. "
    "Output exactly: <reasoning>...</reasoning>\n<answer>...</answer> and "
    "nothing else."
)

# Tier 0 variant: no-reasoning. Used by `--no_reasoning` builds + inference.
# Eliminates the noisy/hallucinated training-reasoning vector entirely.
SYSTEM_PROMPT_NO_REASONING = (
    "You are an expert at analyzing video content for transportation safety. "
    "Watch the video carefully, then answer the user's question directly. "
    "Output your final answer inside <answer> and </answer> tags. "
    "Output exactly: <answer>...</answer> and nothing else."
)


def get_system_prompt(no_reasoning: bool | None = None) -> str:
    """Return the system prompt; defaults to env var `AICITY_NO_REASONING`."""
    import os
    if no_reasoning is None:
        no_reasoning = os.environ.get("AICITY_NO_REASONING", "0") == "1"
    return SYSTEM_PROMPT_NO_REASONING if no_reasoning else SYSTEM_PROMPT

# Per-task user-instruction wrappers. The original `question` field already
# contains everything the model needs (e.g. MCQ options inline); these wrappers
# add only the task-specific output discipline that's not already in the
# question. Keep them minimal.
TASK_WRAPPERS = {
    # Binary Yes/No.
    "bcq": "{question}",
    # Binary Yes/No + free-form explanation. The official `question` already
    # contains the explanation cue, so no wrapping is needed.
    "bcq_openended": "{question}",
    # Single-letter MCQ. Official question already lists the options.
    "mcq": "{question}",
    # MCQ with explanation. Official question already lists the options.
    "mcq_openended": "{question}",
    "open_qa": "{question}",
    # Scene description: the official `question` is generic; replace it with a
    # canonical instruction so the model sees the same prompt across the
    # dataset.
    "scene_description": "Describe the scene shown in the video.",
    "video_summarization": "Summarize what happens in the video.",
    # Temporal localization expects {start: MM:SS, end: MM:SS}. We push the
    # format onto the model in the user message and again in the answer.
    "temporal_localization": (
        "{question}\n"
        "Return the time interval as a JSON object: "
        "{{\"start\": \"MM:SS\", \"end\": \"MM:SS\"}}."
    ),
    "temporal_description": "{question}",
    "causal_linkage": "{question}",
}


def _user_text(item: dict) -> str:
    task = item["task_type"]
    wrapper = TASK_WRAPPERS[task]
    return wrapper.format(question=item["question"])


def _assistant_text(item: dict, no_reasoning: bool = False) -> str:
    """Train-time target.

    Default: `<reasoning>R</reasoning>\\n<answer>A</answer>` (both blocks).
    With `no_reasoning=True`: `<answer>A</answer>` only (Tier 0 ablation —
    drops the noisy auto-pseudo-labeled reasoning from the SFT target).
    """
    if no_reasoning:
        return f"<answer>{item['gt_answer']}</answer>"
    return (
        f"<reasoning>{item['gt_reasoning']}</reasoning>\n"
        f"<answer>{item['gt_answer']}</answer>"
    )


def format_train_sample(item: dict, video_path: str | Path,
                        no_reasoning: bool = False) -> dict:
    """Return the ms-swift JSONL record for one item.

    `item` is a flat record (see `build_aicity_track3_questions.py`):
        {video_id, task_type, question, gt_answer, gt_reasoning, gt_meta}

    `video_path` should be an absolute path on disk (ms-swift docs recommend
    absolute over relative).

    Output schema (matches ms-swift Custom-dataset.md §Multimodal):
        {"messages": [<system>, <user with <video> placeholder>, <assistant>],
         "videos": ["<abs/path/to/video>"]}
    """
    user_text = _user_text(item)
    assistant_text = _assistant_text(item, no_reasoning=no_reasoning)
    system_prompt = (
        SYSTEM_PROMPT_NO_REASONING if no_reasoning else SYSTEM_PROMPT
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<video>{user_text}"},
            {"role": "assistant", "content": assistant_text},
        ],
        "videos": [str(video_path)],
    }


def format_eval_prompt(item: dict, video_path: str | Path,
                       num_frames: int = 8) -> list[dict]:
    """Return a chat-message list for `processor.apply_chat_template`.

    Mirrors the train-time user content but drops the assistant turn (we want
    the model to generate it). The `<video>` token in the user content is
    replaced by the actual video tensor when the processor is called.
    """
    user_text = _user_text(item)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path), "nframes": num_frames},
                {"type": "text", "text": user_text},
            ],
        },
    ]


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def _selftest() -> None:
    """Round-trip parser sanity. Run with `python src/aicity_prompts.py`."""
    import re

    fake = {
        "video_id": "TAD/01.mp4",
        "task_type": "bcq",
        "question": "Does a rear-end collision occur in the video?\nAnswer with Yes or No.",
        "gt_answer": "Yes",
        "gt_reasoning": "The video shows a stopped car rear-ended at t=3s.",
        "gt_meta": {"source": "TAD", "src_index": 0},
    }

    rec = format_train_sample(fake, "/abs/TAD/01.mp4")
    assert rec["messages"][0]["role"] == "system"
    assert rec["messages"][1]["role"] == "user"
    assert rec["messages"][2]["role"] == "assistant"
    assert "<video>" in rec["messages"][1]["content"]
    assert rec["videos"] == ["/abs/TAD/01.mp4"]

    target = rec["messages"][2]["content"]
    m_r = re.search(r"<reasoning>(.*?)</reasoning>", target, re.DOTALL)
    m_a = re.search(r"<answer>(.*?)</answer>", target, re.DOTALL)
    assert m_r and m_r.group(1) == fake["gt_reasoning"], "reasoning round-trip broken"
    assert m_a and m_a.group(1) == fake["gt_answer"], "answer round-trip broken"

    # All 10 task types format successfully
    for task in TASK_WRAPPERS:
        f = dict(fake, task_type=task)
        rec = format_train_sample(f, "/x.mp4")
        assert rec["messages"][1]["content"].startswith("<video>")
        prompt = format_eval_prompt(f, "/x.mp4")
        assert prompt[1]["role"] == "user"
        assert prompt[1]["content"][0]["type"] == "video"

    print("[selftest] all passes — prompts module healthy")


if __name__ == "__main__":
    _selftest()
