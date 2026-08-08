"""V3 runtime config — model names, pricing, loop limits, infra paths.

Pricing kept in sync with Gemini public pricing (Flash $0.30/$2.50 per 1M
in/out tokens, Pro $1.25/$10 per 1M as of 2026-06). Update when Gemini
changes pricing.
"""
from __future__ import annotations
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class V3Config:
    # Models — using Gemini 3.x (latest available as of 2026-06)
    flash_model: str = "gemini-3.5-flash"      # GA, not preview; latest Flash
    pro_model: str = "gemini-3.1-pro-preview"  # newest Pro, preview tier

    # USD per token — conservative estimates (Gemini 3.x preview pricing not
    # fully public; set ~2x of Gemini 2.5 as a safety margin so cost_meter
    # overestimates rather than underestimates).
    # If actual pricing is lower these numbers just give us bigger safety
    # buffers; update when Google publishes 3.x pricing.
    flash_in_price: float = 0.60 / 1e6
    flash_out_price: float = 5.00 / 1e6
    pro_in_price: float = 3.00 / 1e6
    pro_out_price: float = 25.00 / 1e6

    # Initial coarse glance attached to first agent turn
    initial_glance_frames: int = 16

    # Agent loop limits
    max_steps: int = 6
    flash_max_output_tokens_per_step: int = 512

    # Synthesizer
    pro_max_output_tokens: int = 4096
    max_synthesizer_frames: int = 32  # collected frames cap; over → uniformly subsample

    # Tool argument limits (defensive clamps; surfaced as observation if exceeded)
    max_read_frames: int = 16
    max_read_clip_duration_s: float = 15.0

    # Cost hard caps
    per_item_cap_usd: float = 0.20
    per_run_cap_usd: float = 200.0

    # Concurrency / infra
    default_concurrency: int = 4
    ffmpeg_timeout_s: float = 30.0

    # Tool model assets
    yolo_model: str = "yolov8m.pt"
    yolo_cache_dir: str = os.environ.get(
        "YOLO_CONFIG_DIR", "./.cache/yolo"
    )
    easyocr_cache_dir: str = os.environ.get(
        "EASYOCR_MODULE_PATH", "./.cache/easyocr"
    )


V3CFG = V3Config()


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """USD for one Gemini call given model and token counts."""
    if model == V3CFG.flash_model:
        return (
            tokens_in * V3CFG.flash_in_price
            + tokens_out * V3CFG.flash_out_price
        )
    if model == V3CFG.pro_model:
        return (
            tokens_in * V3CFG.pro_in_price
            + tokens_out * V3CFG.pro_out_price
        )
    return 0.0
