"""read_clip tool — extract a sub-clip and upload to Gemini Files API.

For when the agent needs MOTION analysis (collisions, trajectories) that
frame-by-frame inspection can't capture. Slow (~5-15s per upload) and the
clip must be <= 15s; agent should use sparingly.
"""
from __future__ import annotations
import subprocess
import threading
import time
from pathlib import Path

from google import genai
from google.genai import types

from agent_v3.config import V3CFG
from agent_v3.tools.base import Tool, ToolContext


# Reuse the V2 GeminiClient's upload cache pattern but instantiate our own
# client because V2's _UPLOAD_CACHE is keyed differently (full-video uploads).
_CLIP_CLIENT: genai.Client | None = None
_CLIP_CLIENT_LOCK = threading.Lock()


def _get_client() -> genai.Client:
    global _CLIP_CLIENT
    if _CLIP_CLIENT is None:
        with _CLIP_CLIENT_LOCK:
            if _CLIP_CLIENT is None:
                # require_gemini_key validates GEMINI_API_KEY presence
                from agent.config import require_gemini_key
                _CLIP_CLIENT = genai.Client(api_key=require_gemini_key())
    return _CLIP_CLIENT


def _wait_active(client: genai.Client, f, timeout_s: float = 120.0):
    t0 = time.time()
    while f.state.name == "PROCESSING":
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"clip {f.name} still PROCESSING after {timeout_s}s")
        time.sleep(2)
        f = client.files.get(name=f.name)
    if f.state.name != "ACTIVE":
        raise RuntimeError(f"clip upload ended in state {f.state.name}")
    return f


class ReadClipTool(Tool):
    name = "read_clip"

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=(
                "Upload a sub-clip of the video to Gemini for MOTION-aware "
                "analysis (collision dynamics, vehicle trajectory, smooth "
                "actions that single frames can't capture). Max 15 seconds "
                "and slow (~5-15s upload), so use only when read_frames is "
                "insufficient. The clip is referenced in subsequent messages "
                "as a video Part."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "start_seconds": types.Schema(
                        type="NUMBER",
                        description="Sub-clip start time in seconds, >= 0.",
                    ),
                    "end_seconds": types.Schema(
                        type="NUMBER",
                        description="Sub-clip end time. end-start must be <= 15s.",
                    ),
                },
                required=["start_seconds", "end_seconds"],
            ),
        )

    def run(self, ctx: ToolContext, **kwargs) -> dict:
        try:
            start = float(kwargs["start_seconds"])
            end = float(kwargs["end_seconds"])
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"bad args for read_clip: {e}"}
        if end <= start:
            return {"error": f"end_seconds ({end}) must be > start_seconds ({start})"}
        start = max(0.0, start)
        duration = end - start
        if duration > V3CFG.max_read_clip_duration_s:
            return {"error": f"clip duration {duration:.2f}s > {V3CFG.max_read_clip_duration_s}s cap"}

        cache = ctx.cache.setdefault("read_clip", {})
        key = (round(start, 2), round(end, 2))
        if key in cache:
            return cache[key]

        clip_path = ctx.tmpdir / f"clip_{round(start*100)}_{round(end*100)}.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
            "-i", str(ctx.video_path),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-an",
            str(clip_path),
        ]
        try:
            subprocess.run(
                cmd, check=True, capture_output=True,
                timeout=V3CFG.ffmpeg_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"ffmpeg clip cut timed out (>{V3CFG.ffmpeg_timeout_s}s)"}
        except subprocess.CalledProcessError as e:
            return {"error": f"ffmpeg clip cut failed: {e.stderr.decode(errors='replace')[:200]}"}

        try:
            client = _get_client()
            f = client.files.upload(file=str(clip_path))
            f = _wait_active(client, f, timeout_s=120.0)
        except Exception as e:
            return {"error": f"clip upload failed: {type(e).__name__}: {e!s:.200}"}

        ctx.collected_clip_uris.append(f.uri)
        header = (
            f"Sub-clip from {start:.2f}s to {end:.2f}s ({duration:.2f}s "
            "duration) uploaded as a video. Attached below; refer to it in "
            "subsequent reasoning."
        )
        result = {
            "response": {"output": header, "clip_uri": f.uri},
            "parts": [
                types.Part.from_uri(file_uri=f.uri, mime_type="video/mp4"),
            ],
        }
        cache[key] = result
        return result
