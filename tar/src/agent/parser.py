"""Re-export the dependency-free parser/resolver from src/aicity_io.py.

Reason: src/aicity_sft_inference.py imports torch/transformers at top level, so
importing parse_output from there would pull all of that in for the agent
pipeline. src/aicity_io.py is the shared single source of truth.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aicity_io import parse_output, resolve_video  # noqa: E402,F401

__all__ = ["parse_output", "resolve_video"]
