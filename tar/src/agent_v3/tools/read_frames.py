"""read_frames tool — ffmpeg frame extraction in a time window.

Returned to the model as a sequence of inline JPEG parts following a text
header describing the window. Cached per (start,end,n) within the item.
"""
from __future__ import annotations
import subprocess
from pathlib import Path

from google.genai import types

from agent_v3.config import V3CFG
from agent_v3.tools.base import CollectedFrame, Tool, ToolContext


class ReadFramesTool(Tool):
    name = "read_frames"

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=(
                "Extract a sequence of evenly-spaced frames from the video in a "
                "specified time window. Use to look more carefully at a moment, "
                "verify a hypothesis, or check what happens in a region. "
                "Frames are returned in order with a header that lists the time "
                "window. Each call costs ~1s of local compute, no API charge."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "start_seconds": types.Schema(
                        type="NUMBER",
                        description="Start time in seconds, >= 0.",
                    ),
                    "end_seconds": types.Schema(
                        type="NUMBER",
                        description="End time in seconds, > start_seconds.",
                    ),
                    "num_frames": types.Schema(
                        type="INTEGER",
                        description="How many frames to extract evenly (1-16).",
                    ),
                },
                required=["start_seconds", "end_seconds", "num_frames"],
            ),
        )

    def run(self, ctx: ToolContext, **kwargs) -> dict:
        try:
            start = float(kwargs["start_seconds"])
            end = float(kwargs["end_seconds"])
            n = int(kwargs["num_frames"])
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"bad args for read_frames: {e}"}

        if end <= start:
            return {"error": f"end_seconds ({end}) must be > start_seconds ({start})"}
        start = max(0.0, start)
        n = max(1, min(n, V3CFG.max_read_frames))
        duration = end - start

        cache = ctx.cache.setdefault("read_frames", {})
        key = (round(start, 2), round(end, 2), n)
        if key in cache:
            cached = cache[key]
            return {
                "response": {"output": cached["header"]},
                "parts": cached["parts"],
            }

        out_dir = ctx.tmpdir / f"rf_{round(start*100)}_{round(end*100)}_{n}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # fps = n / duration → ffmpeg picks ~n frames in the window
        fps = n / duration
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
            "-i", str(ctx.video_path),
            "-vf", f"fps={fps:.6f}",
            "-vsync", "vfr",
            str(out_dir / "%04d.jpg"),
        ]
        try:
            subprocess.run(
                cmd, check=True, capture_output=True,
                timeout=V3CFG.ffmpeg_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"ffmpeg timed out (>{V3CFG.ffmpeg_timeout_s}s)"}
        except subprocess.CalledProcessError as e:
            return {"error": f"ffmpeg failed: {e.stderr.decode(errors='replace')[:200]}"}

        frame_files = sorted(out_dir.glob("*.jpg"))[:n]
        if not frame_files:
            return {"error": f"no frames extracted from {start:.2f}s-{end:.2f}s"}

        parts: list[types.Part] = []
        for i, fp in enumerate(frame_files):
            data = fp.read_bytes()
            parts.append(
                types.Part.from_bytes(data=data, mime_type="image/jpeg")
            )
            ts = start + (duration * i / max(1, len(frame_files) - 1)) \
                if len(frame_files) > 1 else (start + end) / 2.0
            ctx.collected_frames.append(
                CollectedFrame(timestamp_s=ts, jpeg_bytes=data)
            )

        header = (
            f"{len(frame_files)} frames extracted from "
            f"{start:.2f}s to {end:.2f}s (evenly spaced). "
            "Attached as inline images in order."
        )
        cache[key] = {"header": header, "parts": parts}
        return {"response": {"output": header}, "parts": parts}
