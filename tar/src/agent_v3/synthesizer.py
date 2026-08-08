"""Final synthesizer — Gemini 2.5 Pro single call producing the final answer.

Receives:
  - original item (question, task_type)
  - full video upload (Gemini Files API)
  - all frames the agent collected during its loop (capped at 32)
  - the agent's final_handoff payload (hypothesis, evidence, uncertainty)

Produces:
  <reasoning>...</reasoning>\\n<answer>...</answer>

Reuses V2's SYSTEM_PROMPT, TASK_WRAPPERS, few-shot examples, and the
strengthen_format_prompt() trick so the envelope is identical to V2 and
run_submission.py works unchanged.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent.clients.gemini import (  # noqa: E402
    strengthen_format_prompt, _upload_video,
)
from agent.config import require_gemini_key  # noqa: E402
from agent.few_shot import format_few_shot_block  # noqa: E402
from aicity_prompts import SYSTEM_PROMPT, _user_text  # noqa: E402

from agent_v3.config import V3CFG, estimate_cost
from agent_v3.tools.base import CollectedFrame


_PRO_CLIENT: genai.Client | None = None


def _get_pro_client() -> genai.Client:
    global _PRO_CLIENT
    if _PRO_CLIENT is None:
        _PRO_CLIENT = genai.Client(api_key=require_gemini_key())
    return _PRO_CLIENT


def _subsample_frames(
    frames: list[CollectedFrame], cap: int
) -> list[CollectedFrame]:
    """If too many frames, take a uniform stride sample to <= cap."""
    if len(frames) <= cap:
        return frames
    step = len(frames) / cap
    return [frames[int(i * step)] for i in range(cap)]


def _build_user_text(item: dict, handoff: dict, n_frames: int) -> str:
    base = _user_text(item)
    fs = format_few_shot_block(item["task_type"])

    parts: list[str] = []
    if fs:
        parts.append(fs)
    parts.append(
        f"--- Agent investigation summary ({n_frames} extra frames attached below) ---\n"
        f"Hypothesis: {handoff.get('hypothesis', '(none)')}\n"
        f"Evidence: {handoff.get('evidence_summary', '(none)')}\n"
        f"Uncertainty: {handoff.get('uncertainty', 'none')}\n"
        f"\nThe frames above were selected by a perception agent that "
        "investigated the video. Use them as supplementary context but trust "
        "the full video (also attached) and your own analysis. Produce the "
        "final answer in the required <reasoning>/<answer> format."
    )
    parts.append(base)
    return "\n\n".join(parts)


def synthesize(
    item: dict,
    video_path: Path,
    handoff: dict,
    collected_frames: list[CollectedFrame],
) -> dict:
    """Run the Pro synthesizer once. Returns:
        {"text": str, "tokens_in": int, "tokens_out": int,
         "cost_usd": float, "latency_s": float, "finish_reason": str|None}
    """
    client = _get_pro_client()
    video = _upload_video(client, video_path)

    frames = _subsample_frames(collected_frames, V3CFG.max_synthesizer_frames)
    user_text = _build_user_text(item, handoff, n_frames=len(frames))

    contents: list = [video]
    for f in frames:
        contents.append(types.Part.from_bytes(
            data=f.jpeg_bytes, mime_type="image/jpeg",
        ))
    contents.append(user_text)

    cfg = types.GenerateContentConfig(
        system_instruction=strengthen_format_prompt(SYSTEM_PROMPT),
        temperature=0.0,
        max_output_tokens=V3CFG.pro_max_output_tokens,
    )

    last_err: Exception | None = None
    for attempt in range(5):
        t0 = time.time()
        try:
            resp = client.models.generate_content(
                model=V3CFG.pro_model, contents=contents, config=cfg,
            )
            latency = time.time() - t0
            text = resp.text or ""
            usage = getattr(resp, "usage_metadata", None)
            pt = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
            ct = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
            tt = int(getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0
            ct_total = ct + tt
            fr = None
            if resp.candidates:
                fr_obj = getattr(resp.candidates[0], "finish_reason", None)
                fr = getattr(fr_obj, "name", str(fr_obj)) if fr_obj else None
            return {
                "text": text,
                "tokens_in": pt,
                "tokens_out": ct_total,
                "cost_usd": estimate_cost(V3CFG.pro_model, pt, ct_total),
                "latency_s": latency,
                "finish_reason": fr,
            }
        except Exception as e:
            last_err = e
            if attempt + 1 == 5:
                break
            wait = 2 ** attempt
            print(
                f"[synth.pro] attempt {attempt+1} failed "
                f"({type(e).__name__}: {str(e)[:200]}); retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(
        f"Synthesizer Pro failed after 5 retries: {last_err}"
    ) from last_err
