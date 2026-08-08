"""Per-item orchestration: Stage 1 (perception) → 2 (reasoner) → 3 (verifier).

Returns a dict matching the Stage-0 output schema PLUS three additive fields
(tier_used, n_calls, stage_outputs). The Stage-0 evaluator
(`src/aicity_evaluate.py`) ignores unknown keys, so the same evaluator works
zero-change.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.clients.local_qwen import LocalQwenClient  # noqa: E402
from agent.clients.gemini import GeminiClient  # noqa: E402
from agent.router import route  # noqa: E402
from agent.parser import parse_output  # noqa: E402
from agent.workers import perception, reasoner, verifier  # noqa: E402


class PipelineCtx:
    """Holds the three clients so we don't recreate them per item."""

    def __init__(
        self,
        local_client: LocalQwenClient | None = None,
        gemini_flash: GeminiClient | None = None,
        gemini_pro: GeminiClient | None = None,
    ):
        self.local = local_client
        self.flash = gemini_flash
        self.pro = gemini_pro

    def close(self):
        if self.local is not None:
            self.local.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def run_one(
    ctx: PipelineCtx,
    item: dict,
    video_path: Path,
    max_new_tokens: int = 1024,
) -> dict:
    """Run the full 3-stage pipeline on one item. Returns per-item result dict."""
    strategy = route(item)
    t0 = time.time()
    n_calls = 0
    stage_outputs: dict = {}

    # Stage 1 — perception (only if strategy requires it)
    perception_context = ""
    if strategy.perception_kind is not None:
        if ctx.local is None:
            raise RuntimeError(
                f"perception_kind={strategy.perception_kind} requires local Qwen "
                f"client but ctx.local is None"
            )
        perception_context = perception.run(
            ctx.local, video_path, item, strategy, max_tokens=512
        )
        n_calls += 1
        stage_outputs["perception"] = perception_context

    # Stage 2 — reasoner
    if strategy.reasoner_tier == "local" and ctx.local is None:
        raise RuntimeError("reasoner_tier=local but ctx.local is None")
    if strategy.reasoner_tier == "flash" and ctx.flash is None:
        raise RuntimeError("reasoner_tier=flash but ctx.flash is None")
    if strategy.reasoner_tier == "pro" and ctx.pro is None:
        raise RuntimeError("reasoner_tier=pro but ctx.pro is None")
    initial_raw = reasoner.run(
        ctx.local, ctx.flash, ctx.pro,
        video_path, item, perception_context, strategy,
        max_tokens=max_new_tokens,
    )
    n_calls += 1
    stage_outputs["reasoner_raw"] = initial_raw

    # Stage 3 — verifier (only if strategy.verify)
    if strategy.verify:
        if ctx.pro is None:
            raise RuntimeError("strategy.verify=True but ctx.pro is None")
        verified_raw = verifier.run(
            ctx.pro, video_path, item, initial_raw, max_tokens=max_new_tokens,
        )
        n_calls += 1
        stage_outputs["verifier_raw"] = verified_raw
        final_raw = verified_raw
        tier_used = f"{strategy.reasoner_tier}+verify"
    else:
        final_raw = initial_raw
        tier_used = strategy.reasoner_tier

    reasoning, answer = parse_output(final_raw)
    elapsed_s = round(time.time() - t0, 2)

    if "/" in item["video_id"]:
        video_path_relative = f"videos/{item['video_id']}"
    else:
        video_path_relative = f"videos/{Path(video_path).name}"

    return {
        **item,
        "video_path_relative": video_path_relative,
        "raw_output": final_raw,
        "predicted_reasoning": reasoning,
        "predicted_answer": answer,
        "elapsed_s": elapsed_s,
        "tier_used": tier_used,
        "n_calls": n_calls,
        "stage_outputs": stage_outputs,
    }
