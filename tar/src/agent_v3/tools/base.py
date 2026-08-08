"""Tool base class + shared per-item context.

`run(ctx, **kwargs)` returns a dict describing what to feed back to the model:
  - "parts": list of google.genai.types.Part — extra parts attached AFTER
            the function_response part in the next message. Use this for
            images returned by read_frames / read_clip.
  - "response": dict — body of the function_response sent to the model.
            Default: {"output": <short summary str>}.
  - "error": str — non-fatal error; sent to model as observation; loop
            continues so the model can recover (try different args, etc.).
  - "terminate": bool — set True from final_handoff to stop the loop.
  - "handoff": dict — payload passed to the synthesizer (only final_handoff
            uses this).

The default if a key is absent: empty extras, no error, no terminate, empty
handoff.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.genai import types


@dataclass
class CollectedFrame:
    timestamp_s: float
    jpeg_bytes: bytes


@dataclass
class ToolContext:
    """Per-item state shared with every tool invocation in one loop.

    The same instance is passed to every tool call. Tools mutate
    `collected_frames` / `collected_clips` / `cache` as side effects.
    """
    video_path: Path
    tmpdir: Path
    cache: dict[str, dict] = field(default_factory=dict)
    collected_frames: list[CollectedFrame] = field(default_factory=list)
    collected_clip_uris: list[str] = field(default_factory=list)


class Tool(ABC):
    name: str

    @property
    @abstractmethod
    def function_declaration(self) -> types.FunctionDeclaration:
        ...

    @abstractmethod
    def run(self, ctx: ToolContext, **kwargs: Any) -> dict:
        ...
