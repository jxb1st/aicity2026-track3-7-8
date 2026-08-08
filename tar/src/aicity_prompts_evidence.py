"""Evidence-first prompt variant for AI City Track 3 SFT inference (Sprint 1).

Kept for compatibility with src/run_val_inference.py — the evidence-first
A/B test concluded -1.0pp on val so this is no longer recommended for use,
but the imports must still resolve.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aicity_prompts import SYSTEM_PROMPT, TASK_WRAPPERS  # noqa: F401,E402

EVIDENCE_FIRST_PREFIX = (
    "Important: Answer based on what is actually visible in the video. "
    "Do not assume any object, event, or cause mentioned in the question "
    "exists unless it is visually observable. If the question references a "
    "specific element (e.g. a collision, a vehicle of a certain color, a "
    "pedestrian, a driver intention), first verify it appears in the video. "
    "If it does not appear, your answer should reflect that absence rather "
    "than assert the element's existence.\n\n"
)


def evidence_first_user(item: dict) -> str:
    task = item["task_type"]
    wrapper = TASK_WRAPPERS[task]
    return EVIDENCE_FIRST_PREFIX + wrapper.format(question=item["question"])


def baseline_user(item: dict) -> str:
    task = item["task_type"]
    wrapper = TASK_WRAPPERS[task]
    return wrapper.format(question=item["question"])


USER_FORMATTERS = {
    "baseline": baseline_user,
    "evidence_first": evidence_first_user,
}
