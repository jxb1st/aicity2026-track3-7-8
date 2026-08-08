"""Stage 1 perception worker — local Qwen3-VL-8B via vLLM.

Returns a single-string "context bundle" that the reasoner prepends to its
prompt. Single-string (not structured) keeps the contract simple and lets the
reasoner do its own parsing if it wants.

Public:
    bundle_str = run(client, video_path, item)

`client` is a LocalQwenClient (passed in so the pipeline owns the connection).
`item` is the full record (task_type + question + ...). For most kinds we
ignore item.question; for frame_selector we condition on it.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.clients.local_qwen import LocalQwenClient, build_video_message  # noqa: E402
from agent.router import Strategy  # noqa: E402

# Perception-only system prompt — we DON'T want <reasoning>/<answer> here;
# we want a plain factual dump that the reasoner can use as context.
_PERCEPTION_SYSTEM = (
    "You are a video analyst. Watch the video carefully and produce a "
    "concise factual report following the user's exact instruction. "
    "Output plain text only — no tags, no preamble, no markdown."
)


# Per-kind user instructions. Each returns a short report formatted for
# downstream consumption by the reasoner.
_PROMPTS: dict[str, str] = {
    "dense_caption": (
        "Describe the visible scene in 4-6 bullet points. For each bullet, "
        "give a rough timestamp (e.g. 'at ~2s:'). Cover: scene setting, "
        "vehicles/people/objects present, any visible text/signs, lighting, "
        "and any notable events."
    ),
    "segment_caption": (
        "Split the video into 3 equal segments (early / middle / late). For "
        "each segment, describe in 1 sentence the visible objects (vehicles, "
        "pedestrians) and the events that occur (e.g. 'a red car enters from "
        "the left', 'two motorcycles pass on the right'). Do NOT judge whether "
        "an event is an anomaly — just enumerate what is visible. Output "
        "exactly 3 lines, prefixed 'EARLY:', 'MIDDLE:', 'LATE:'."
    ),
    "event_boundary": (
        "List all distinct events visible in the video, in temporal order. "
        "For each event, give: start timestamp (MM:SS or seconds), end "
        "timestamp, and a 1-line description. Format each event as:\n"
        "  - [start - end] description\n"
        "If you cannot reliably identify an event, omit it. Do not invent."
    ),
    "event_extraction": (
        "List the key events in the video in temporal order. For each event, "
        "give: (1) timestamp, (2) what happens, (3) likely cause if visible, "
        "(4) immediate consequence if visible. Use this format per event:\n"
        "  Event N (at TIME): WHAT. Cause: ... Consequence: ...\n"
        "If a cause or consequence is not visible, write 'not visible'."
    ),
    "frame_selector": (
        # For this kind the user-question is appended below
        "Given the following question about the video, identify the 4-6 "
        "moments (timestamps in seconds) that are most relevant to answering "
        "it. Output one timestamp per line followed by a 1-line note on why "
        "that moment matters. The question is:\n\n{question}"
    ),
}


def run(client: LocalQwenClient, video_path: str | Path, item: dict,
        strategy: Strategy, max_tokens: int = 512) -> str:
    """Run Stage 1 perception. Returns a plain-text context string."""
    kind = strategy.perception_kind
    if kind is None:
        return ""
    if kind not in _PROMPTS:
        raise KeyError(f"unknown perception_kind: {kind!r}")
    user_prompt = _PROMPTS[kind]
    if kind == "frame_selector":
        user_prompt = user_prompt.format(question=item["question"])
    messages = build_video_message(_PERCEPTION_SYSTEM, video_path, user_prompt)
    out = client.chat(messages, max_tokens=max_tokens, temperature=0.0)
    # Tag the output so the reasoner knows what kind of context this is
    header = f"[perception:{kind}]"
    return f"{header}\n{out.strip()}"
