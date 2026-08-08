"""ocr tool — EasyOCR on a single frame.

Lazy-initializes the EasyOCR reader on first call (downloads ~200MB on cold
start). All calls serialized through a global lock because EasyOCR's Reader
isn't thread-safe for concurrent inference.
"""
from __future__ import annotations
import subprocess
import threading
from pathlib import Path

from google.genai import types

from agent_v3.config import V3CFG
from agent_v3.tools.base import Tool, ToolContext


_OCR_READER = None
_OCR_LOCK = threading.Lock()


def _get_reader():
    """Lazy singleton; serialized under _OCR_LOCK by the caller."""
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr  # heavy import; defer until first use
        _OCR_READER = easyocr.Reader(
            ["en"],
            model_storage_directory=V3CFG.easyocr_cache_dir,
            download_enabled=True,
            verbose=False,
        )
    return _OCR_READER


def _extract_single_frame(video_path: Path, time_s: float, out: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{time_s:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        str(out),
    ]
    try:
        subprocess.run(
            cmd, check=True, capture_output=True,
            timeout=V3CFG.ffmpeg_timeout_s,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False
    return out.is_file()


class OcrTool(Tool):
    name = "ocr"

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=(
                "Read text visible in a single frame at the given timestamp "
                "using EasyOCR. Useful for: license plates, street signs, "
                "traffic signal text, timestamps overlaid on CCTV, vehicle "
                "decals. Returns detected strings with confidence values. "
                "Region 'full' is default; use 'top' / 'bottom' / 'center' "
                "to focus the OCR on part of the frame (helpful for "
                "overlay timestamps vs license plates)."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "time_seconds": types.Schema(
                        type="NUMBER",
                        description="Timestamp in seconds.",
                    ),
                    "region": types.Schema(
                        type="STRING",
                        description="Optional. One of: full, top, bottom, center.",
                    ),
                },
                required=["time_seconds"],
            ),
        )

    def run(self, ctx: ToolContext, **kwargs) -> dict:
        try:
            time_s = float(kwargs["time_seconds"])
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"bad args for ocr: {e}"}
        region = kwargs.get("region", "full") or "full"
        if region not in ("full", "top", "bottom", "center"):
            return {"error": f"region must be one of full/top/bottom/center, got {region!r}"}
        time_s = max(0.0, time_s)

        cache = ctx.cache.setdefault("ocr", {})
        key = (round(time_s, 2), region)
        if key in cache:
            return {"response": {"output": cache[key]}}

        frame_path = ctx.tmpdir / f"ocr_{round(time_s*100)}.jpg"
        if not _extract_single_frame(ctx.video_path, time_s, frame_path):
            return {"error": f"ffmpeg failed to extract frame at {time_s:.2f}s"}

        # Crop region
        try:
            from PIL import Image
            img = Image.open(frame_path)
            w, h = img.size
            if region == "top":
                img = img.crop((0, 0, w, h // 2))
            elif region == "bottom":
                img = img.crop((0, h // 2, w, h))
            elif region == "center":
                img = img.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
            cropped_path = ctx.tmpdir / f"ocr_{round(time_s*100)}_{region}.jpg"
            img.save(cropped_path)
        except Exception as e:
            return {"error": f"PIL crop failed: {type(e).__name__}: {e!s:.100}"}

        with _OCR_LOCK:
            try:
                reader = _get_reader()
                results = reader.readtext(str(cropped_path))
            except Exception as e:
                return {"error": f"easyocr failed: {type(e).__name__}: {e!s:.100}"}

        if not results:
            text = f"OCR @ {time_s:.2f}s ({region}): no text detected"
        else:
            items = [f"{txt!r} ({conf:.2f})" for _bbox, txt, conf in results]
            text = f"OCR @ {time_s:.2f}s ({region}): [{', '.join(items)}]"

        cache[key] = text
        return {"response": {"output": text}}
