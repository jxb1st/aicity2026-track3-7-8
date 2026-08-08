"""Stage 2 reasoner — dispatches to local Qwen3-VL-8B / Gemini Flash / Pro
based on the routing strategy. Returns the raw text from the chosen model
(should contain <reasoning>...</reasoning>\\n<answer>...</answer>).
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.clients.local_qwen import LocalQwenClient, build_video_message  # noqa: E402
from agent.clients.gemini import GeminiClient  # noqa: E402
from agent.router import Strategy  # noqa: E402
from agent.few_shot import format_few_shot_block  # noqa: E402
from aicity_prompts import SYSTEM_PROMPT, _user_text  # noqa: E402


# Task-specific extra instructions (V2) — fixes observed in val_100 sample
# inspection:
#   - temporal_localization: Pro sometimes denied the event existed and refused
#     to provide timestamps. Force "the event IS in the video" framing.
#   - causal_linkage: Pro hallucinated "video ends before X" — clarify both
#     timestamps are valid within the video.
#   - temporal_description: Pro gave generic "normal traffic" answers — push
#     for specific vehicle / action naming.
_TASK_EXTRAS: dict[str, str] = {
    "temporal_localization": (
        "The event described in the question IS present in the video. Provide "
        "your best estimate of the start and end timestamps even if the event "
        "is brief, occurs near the boundary, or is only partially visible. "
        "Never respond that the event does not exist."
    ),
    "causal_linkage": (
        "Both timestamps mentioned in the question are within the video's "
        "actual duration. If the visible content at a queried timestamp seems "
        "brief, analyze the surrounding frames; do not respond that the video "
        "has ended."
    ),
    "temporal_description": (
        "Name specific entities (vehicle colors, types, positions, lanes) and "
        "specific actions (e.g. 'overtakes', 'changes lane', 'turns left') in "
        "the answer, not generic terms like 'cars move normally'."
    ),
    "scene_description": (
        "After your reasoning, ensure your final answer is a paragraph "
        "describing the physical setting, lighting, road layout, and visible "
        "infrastructure. Do not just confirm/deny features."
    ),
}


def _augment_user_text(item: dict, perception_context: str) -> str:
    """Build user text. Order: few-shot example → perception context →
    task-specific extras → original task-wrapped question.
    """
    base = _user_text(item)
    task = item["task_type"]
    parts: list[str] = []

    # Few-shot example (only for tasks with a curated example in few_shot.py)
    fs = format_few_shot_block(task)
    if fs:
        parts.append(fs)

    if perception_context:
        parts.append(
            "Structured observations from a preliminary video analysis (use "
            "as supplementary context; trust the video frames as ground truth):\n"
            f"{perception_context}"
        )

    extra = _TASK_EXTRAS.get(task)
    if extra:
        parts.append(extra)

    parts.append(base)
    return "\n\n".join(parts)


def run(
    local_client: LocalQwenClient,
    gemini_flash: GeminiClient,
    gemini_pro: GeminiClient,
    video_path: str | Path,
    item: dict,
    perception_context: str,
    strategy: Strategy,
    max_tokens: int = 1024,
) -> str:
    """Run Stage 2. Returns raw model output text."""
    user_text = _augment_user_text(item, perception_context)
    tier = strategy.reasoner_tier
    if tier == "local":
        messages = build_video_message(SYSTEM_PROMPT, video_path, user_text)
        return local_client.chat(messages, max_tokens=max_tokens, temperature=0.0)
    if tier == "flash":
        return gemini_flash.generate_video(
            video_path, SYSTEM_PROMPT, user_text,
            max_output_tokens=max_tokens, temperature=0.0,
        )
    if tier == "pro":
        return gemini_pro.generate_video(
            video_path, SYSTEM_PROMPT, user_text,
            max_output_tokens=max_tokens, temperature=0.0,
        )
    raise ValueError(f"unknown tier: {tier!r}")
