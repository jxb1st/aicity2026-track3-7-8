"""V3 tool registry.

Each tool is a Tool subclass exposing:
  - .name (must match function_declaration.name)
  - .function_declaration (Gemini types.FunctionDeclaration)
  - .run(ctx, **kwargs) -> dict with "parts" / "text" / "error" / "terminate"

Importing this module instantiates all tools and exposes:
  TOOL_REGISTRY: dict[str, Tool]
  ALL_DECLARATIONS: list[types.FunctionDeclaration]
"""
from __future__ import annotations

from agent_v3.tools.base import Tool, ToolContext  # noqa: F401
from agent_v3.tools.read_frames import ReadFramesTool
from agent_v3.tools.read_clip import ReadClipTool
from agent_v3.tools.ocr import OcrTool
from agent_v3.tools.detect import DetectObjectsTool
from agent_v3.tools.final import FinalHandoffTool

_TOOLS: list[Tool] = [
    ReadFramesTool(),
    ReadClipTool(),
    OcrTool(),
    DetectObjectsTool(),
    FinalHandoffTool(),
]

TOOL_REGISTRY: dict[str, Tool] = {t.name: t for t in _TOOLS}
ALL_DECLARATIONS = [t.function_declaration for t in _TOOLS]
