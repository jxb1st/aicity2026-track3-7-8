"""Stage 3 verifier — Gemini Pro re-checks the initial answer against the
video. Used only for the two hardest tasks (temporal_localization,
causal_linkage). Same-family verification (Pro reviewing Pro) is weaker than
cross-model, but we only have Gemini available in V1.

The verifier prompt asks Pro to either KEEP the answer (output it verbatim)
or REWRITE it. Either way the output must be in the canonical
<reasoning>...</reasoning>\\n<answer>...</answer> format so downstream
parsing doesn't change.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.clients.gemini import GeminiClient  # noqa: E402
from aicity_prompts import SYSTEM_PROMPT, _user_text  # noqa: E402

_VERIFIER_INSTRUCTION = (
    "You are a verifier. An initial reasoning and answer have been produced "
    "for the question below. Re-examine the video, then decide:\n"
    "  - If the initial answer is correct and well-supported by the video, "
    "    output it verbatim (with the same <reasoning> and <answer> tags).\n"
    "  - If you find a clear error in the answer, OR the reasoning is missing "
    "    a piece of evidence visible in the video, output a CORRECTED "
    "    response — again in the same <reasoning>...</reasoning>\\n"
    "    <answer>...</answer> format.\n"
    "Do not output any other text outside the two tag blocks."
)


def run(
    gemini_pro: GeminiClient,
    video_path: str | Path,
    item: dict,
    initial_raw: str,
    max_tokens: int = 1024,
) -> str:
    """Run Stage 3. Returns raw verifier output (already in canonical format)."""
    base_q = _user_text(item)
    user_text = (
        f"{_VERIFIER_INSTRUCTION}\n\n"
        f"--- ORIGINAL QUESTION ---\n{base_q}\n\n"
        f"--- INITIAL RESPONSE ---\n{initial_raw.strip()}\n\n"
        f"--- YOUR REVIEW ---\n"
    )
    return gemini_pro.generate_video(
        video_path, SYSTEM_PROMPT, user_text,
        max_output_tokens=max_tokens, temperature=0.0,
    )
