"""Per-task routing for the agentic pipeline V1.

Maps each of the 10 task_types to a Strategy describing:
  - perception_kind: which Stage 1 perception worker to run (None = skip)
  - reasoner_tier: which Stage 2 model to use ("local"|"flash"|"pro")
  - verify:        whether to run the Stage 3 verifier

The routing table is the single source of truth. Change here, not in
pipeline.py / workers.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Tier = Literal["local", "flash", "pro"]
PerceptionKind = Literal[
    "dense_caption",
    "segment_caption",
    "frame_selector",
    "event_boundary",
    "event_extraction",
]


@dataclass(frozen=True)
class Strategy:
    perception_kind: PerceptionKind | None  # None = no Stage 1
    reasoner_tier: Tier
    verify: bool


ROUTING_TABLE: dict[str, Strategy] = {
    # Basic — local model is sufficient + free
    "bcq":                   Strategy(None,                "local", False),
    "bcq_openended":         Strategy(None,                "local", False),
    "mcq":                   Strategy(None,                "local", False),
    "mcq_openended":         Strategy(None,                "local", False),
    # Open-ended QA — Flash for stronger text quality at low cost
    "open_qa":               Strategy(None,                "flash", False),
    # Description-heavy — Stage 1 perception helps + Flash reasoner
    "scene_description":     Strategy("dense_caption",     "flash", False),
    # Hierarchical — Pro for long-form quality
    "video_summarization":   Strategy("segment_caption",   "pro",   False),
    # Question-conditional frame selection then Pro reasoning
    "temporal_description":  Strategy("frame_selector",    "pro",   False),
    # Hardest — perception + Pro + verifier
    "temporal_localization": Strategy("event_boundary",    "pro",   True),
    "causal_linkage":        Strategy("event_extraction",  "pro",   True),
}


def route(item: dict) -> Strategy:
    """Look up the Strategy for an item by its `task_type` field."""
    task = item.get("task_type")
    if task not in ROUTING_TABLE:
        raise KeyError(
            f"Unknown task_type: {task!r}. Known: {sorted(ROUTING_TABLE)}"
        )
    return ROUTING_TABLE[task]


def _selftest() -> None:
    """Sanity: every task in aicity_prompts.TASK_WRAPPERS has a Strategy."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from aicity_prompts import TASK_WRAPPERS

    missing = set(TASK_WRAPPERS) - set(ROUTING_TABLE)
    extra = set(ROUTING_TABLE) - set(TASK_WRAPPERS)
    assert not missing, f"router missing tasks: {missing}"
    assert not extra, f"router has extra tasks not in prompts: {extra}"
    for task in TASK_WRAPPERS:
        strat = route({"task_type": task})
        assert strat.reasoner_tier in ("local", "flash", "pro")
    print(f"[selftest] router OK (10 tasks, {sum(1 for s in ROUTING_TABLE.values() if s.verify)} with verifier)")


if __name__ == "__main__":
    _selftest()
