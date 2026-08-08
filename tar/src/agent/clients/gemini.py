"""Gemini 2.5 Flash + Pro client for AI City agentic pipeline.

Uses google-genai 2.x SDK. For each video we upload once to Gemini Files API
and cache the handle (so repeated calls against the same video don't re-upload).

Public API:
    client = GeminiClient(tier="flash")           # or "pro"
    text = client.generate_video(video_path, system_prompt, user_text)

Self-test:
    python src/agent/clients/gemini.py [optional path/to/video.mp4]
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.config import CFG, require_gemini_key  # noqa: E402


class GeminiError(RuntimeError):
    pass


# Module-level cache: video_path → uploaded file handle. The Files API
# retains files for up to 48 hours, plenty for a single pipeline run.
_UPLOAD_CACHE: dict[str, object] = {}


# Gemini 2.x ignores or mis-renders angle-bracket tags in instruction-only
# system prompts (observed empirically: Flash outputs "reasoning\n..." instead
# of "<reasoning>..."). We strengthen the system prompt with an explicit
# one-shot example so the output format becomes unambiguous. Used by both
# Flash and Pro.
def strengthen_format_prompt(system_prompt: str) -> str:
    return (
        system_prompt
        + "\n\nIMPORTANT — output format example (use these exact angle-bracket "
          "tags, nothing else):\n"
          "<reasoning>The video shows a stopped car being hit by another car "
          "at t=3s.</reasoning>\n"
          "<answer>Yes</answer>"
    )


def _wait_active(client: genai.Client, file_obj, timeout_s: float = 600.0):
    """Poll until the uploaded video transitions out of PROCESSING."""
    t0 = time.time()
    while file_obj.state.name == "PROCESSING":
        if time.time() - t0 > timeout_s:
            raise GeminiError(
                f"video {file_obj.name} still PROCESSING after {timeout_s}s"
            )
        time.sleep(2)
        file_obj = client.files.get(name=file_obj.name)
    if file_obj.state.name != "ACTIVE":
        raise GeminiError(
            f"video upload ended in state {file_obj.state.name}: {file_obj}"
        )
    return file_obj


def _upload_video(client: genai.Client, video_path: Path):
    key = str(video_path.resolve())
    if key in _UPLOAD_CACHE:
        return _UPLOAD_CACHE[key]
    f = client.files.upload(file=str(video_path))
    f = _wait_active(client, f)
    _UPLOAD_CACHE[key] = f
    return f


def _delete_uploaded(client: genai.Client, video_path: Path) -> None:
    """Delete uploaded video from Gemini Files storage to free quota.

    Used by long-running batch jobs that process thousands of distinct videos
    (e.g. temporal_relabel) — without this, the 20 GB Files API quota fills
    after ~1000 videos.
    """
    key = str(video_path.resolve())
    f = _UPLOAD_CACHE.pop(key, None)
    if f is None:
        return
    try:
        client.files.delete(name=f.name)
    except Exception:
        pass  # best-effort; cache eviction is what matters


class GeminiClient:
    """Wraps google.genai with two pre-selected models (Flash, Pro)."""

    def __init__(self, tier: str, max_retries: int = 5):
        if tier not in ("flash", "pro"):
            raise ValueError(f"tier must be 'flash' or 'pro', got {tier!r}")
        self.tier = tier
        self.model = CFG.gemini_flash_model if tier == "flash" else CFG.gemini_pro_model
        # 5 attempts with 2**attempt backoff: 1+2+4+8+16 = 31s max — handles
        # 503 UNAVAILABLE / 429 rate-limit spikes during high-load periods.
        self.max_retries = max_retries
        self._client = genai.Client(api_key=require_gemini_key())

    # --- public --------------------------------------------------------
    def generate_video(
        self,
        video_path: str | Path,
        system_prompt: str,
        user_text: str,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
        delete_after: bool = False,
    ) -> str:
        """Single video + text-only user message → assistant text.

        Set `delete_after=True` for batch jobs to free Files API quota after
        each call (the 20 GB limit otherwise fills in ~1000 distinct videos).
        """
        vp = Path(video_path)
        if not vp.is_file():
            raise FileNotFoundError(f"video not found: {vp}")
        video = _upload_video(self._client, vp)
        contents = [video, user_text]
        cfg = types.GenerateContentConfig(
            system_instruction=strengthen_format_prompt(system_prompt),
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=contents, config=cfg
                )
                text = resp.text
                if text is None:
                    raise GeminiError(
                        f"Gemini returned no text. Finish reason: "
                        f"{getattr(resp.candidates[0], 'finish_reason', '?') if resp.candidates else '?'}"
                    )
                if delete_after:
                    _delete_uploaded(self._client, vp)
                return text
            except Exception as e:
                last_err = e
                if attempt + 1 == self.max_retries:
                    break
                wait = 2 ** attempt
                print(
                    f"[gemini.{self.tier}] attempt {attempt+1} failed ({type(e).__name__}: {str(e)[:200]}); "
                    f"retrying in {wait}s",
                    flush=True,
                )
                # On rate-limit / quota errors, ensure the cached upload is
                # cleared so we don't keep it around taking quota
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    _delete_uploaded(self._client, vp)
                time.sleep(wait)
        raise GeminiError(
            f"Gemini {self.tier} failed after {self.max_retries} retries: {last_err}"
        ) from last_err

    def generate_text(
        self,
        system_prompt: str,
        user_text: str,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Text-only call (used by the verifier when it already has a context bundle)."""
        cfg = types.GenerateContentConfig(
            system_instruction=strengthen_format_prompt(system_prompt),
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=[user_text], config=cfg
                )
                if resp.text is None:
                    raise GeminiError("Gemini returned no text (text-only call)")
                return resp.text
            except Exception as e:
                last_err = e
                if attempt + 1 == self.max_retries:
                    break
                time.sleep(2 ** attempt)
        raise GeminiError(
            f"Gemini {self.tier} text-only failed after {self.max_retries} retries: {last_err}"
        ) from last_err


def _smoke_test(video_path: str | None) -> None:
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from aicity_prompts import SYSTEM_PROMPT
    from aicity_io import resolve_video

    if video_path is None:
        questions_path = Path(__file__).resolve().parents[3] / "data/aicity_track3_test/test.json"
        doc = json.load(open(questions_path))
        items = doc["items"] if isinstance(doc, dict) and "items" in doc else doc
        video_dir = Path("./data/aicity_track3/videos")
        vp = resolve_video(video_dir, items[0]["video_id"])
    else:
        vp = Path(video_path)

    print(f"[smoke] using video: {vp}")

    for tier in ("flash", "pro"):
        print(f"\n[smoke] tier={tier}")
        client = GeminiClient(tier=tier)
        # Use the smoke-50 default max_new_tokens (1024) — Pro's thinking mode
        # needs headroom; Flash benefits from format-compliant generation budget.
        out = client.generate_video(
            vp,
            SYSTEM_PROMPT,
            "Does any abnormal event occur in this video? "
            "Answer with Yes or No, with brief reasoning.",
            max_output_tokens=1024,
        )
        print("=" * 60)
        print(out)
        print("=" * 60)

        from agent.parser import parse_output

        reasoning, answer = parse_output(out)
        print(f"[parse] reasoning={reasoning[:80]!r}...")
        print(f"[parse] answer={answer!r}")
        assert answer, f"no parseable answer block on {tier}"
        print(f"[smoke.{tier}] PASS")


if __name__ == "__main__":
    _smoke_test(sys.argv[1] if len(sys.argv) > 1 else None)
