"""Agentic inference runner — main entry for V2 (static cascade) and V3 (ReAct).

Accepts either the official `tao-vl-reason-v1.0` JSON layout
(`{format, metadata, items: [...]}`) or a bare JSON array of items.

Usage:
    # V2 (static cascade, requires vLLM server up)
    python src/run_agentic_inference.py --pipeline v2 \\
        --questions data/aicity_track3_test/test.json \\
        --out outputs/agentic_v2_test/predictions.json

    # V3 (ReAct, Gemini-only, no vLLM)
    python src/run_agentic_inference.py --pipeline v3 \\
        --questions data/aicity_track3_test/test.json \\
        --out outputs/agentic_v3_test/predictions.json \\
        --concurrency 4 --max_steps 6

Resumability:
    The runner streams per-item results to `<out>.jsonl` (one JSON per line).
    On restart, it re-reads that file and skips items already done. Final
    consolidated payload is written to `<out>`.
"""
from __future__ import annotations
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.config import CFG, read_vllm_url, require_gemini_key  # noqa: E402
from agent.clients.local_qwen import LocalQwenClient  # noqa: E402
from agent.clients.gemini import GeminiClient  # noqa: E402
from agent.pipeline import PipelineCtx, run_one  # noqa: E402
from agent.router import route  # noqa: E402
from aicity_io import resolve_video  # noqa: E402

# V3 imports are deferred to main() to avoid pulling ultralytics/easyocr deps
# when running V2.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()


def _item_key(it: dict) -> str:
    """Stable per-item key used for resume dedup. Encodes video + task + question."""
    qhash = hash(it.get("question", "")) & 0xFFFFFFFF
    return f"{it['video_id']}::{it['task_type']}::{qhash:08x}"


def _read_done_keys(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    done = set()
    bad = 0
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(_item_key(rec))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"[resume] WARN: {bad} unparseable lines in {jsonl_path}", flush=True)
    return done


def _append_jsonl(jsonl_path: Path, rec: dict) -> None:
    with _LOCK:
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _check_clients_needed(items: list[dict]) -> tuple[bool, bool, bool]:
    """Inspect items to decide which clients we actually need to create."""
    need_local, need_flash, need_pro = False, False, False
    for it in items:
        s = route(it)
        if s.perception_kind is not None or s.reasoner_tier == "local":
            need_local = True
        if s.reasoner_tier == "flash":
            need_flash = True
        if s.reasoner_tier == "pro" or s.verify:
            need_pro = True
    return need_local, need_flash, need_pro


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pipeline", choices=["v2", "v3"], default="v3",
        help="v2 = static cascade (router → perception → reasoner → verifier; "
             "needs vLLM). v3 = ReAct agent (Gemini-only).",
    )
    ap.add_argument(
        "--questions", type=Path,
        default=PROJECT_ROOT / "data/aicity_track3_test/test.json",
    )
    ap.add_argument(
        "--video_dir", type=Path,
        default=Path("./data/aicity_track3/videos"),
    )
    ap.add_argument(
        "--out", type=Path,
        default=PROJECT_ROOT / "outputs/agentic_v3_test/predictions.json",
    )
    ap.add_argument("--vllm_url", type=str, default=None,
                    help="(v2 only) Override vLLM server URL.")
    ap.add_argument("--concurrency", type=int, default=CFG.concurrency_default,
                    help="Thread pool size. V2 default 8 (API-bound); V3 "
                         "recommend 4 (CPU-bound from local YOLO/OCR).")
    ap.add_argument("--budget_usd", type=float, default=CFG.budget_usd_default,
                    help="Per-run cost cap. Aborts when exceeded.")
    ap.add_argument("--max_new_tokens", type=int, default=CFG.max_new_tokens,
                    help="(v2 only) Per-call max output tokens.")
    ap.add_argument("--num_frames", type=int, default=CFG.num_frames)
    # V3-specific
    ap.add_argument("--max_steps", type=int, default=6,
                    help="(v3 only) Max ReAct loop steps per item.")
    ap.add_argument("--per_item_cap_usd", type=float, default=0.20,
                    help="(v3 only) Per-item cost cap.")
    args = ap.parse_args()

    doc = json.load(open(args.questions))
    # Accept both layouts: official tao-vl-reason-v1.0 ({format, metadata, items}),
    # and a bare list (legacy/internal format).
    items_raw = doc["items"] if isinstance(doc, dict) and "items" in doc else doc
    print(f"[load] {len(items_raw)} items from {args.questions}", flush=True)

    # Resolve videos eagerly so we fail loud before any API call
    resolved = {}
    for it in items_raw:
        vid = it["video_id"]
        if vid not in resolved:
            resolved[vid] = resolve_video(args.video_dir, vid)
    print(f"[resolve] {len(resolved)} unique videos resolved", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out.with_suffix(".jsonl")

    done_keys = _read_done_keys(jsonl_path)
    if done_keys:
        print(f"[resume] {len(done_keys)} items already done; skipping",
              flush=True)
    pending = [it for it in items_raw if _item_key(it) not in done_keys]
    print(f"[pending] {len(pending)} items to process", flush=True)

    # --- Build pipeline-specific context ---
    if args.pipeline == "v2":
        need_local, need_flash, need_pro = _check_clients_needed(pending)
        print(f"[clients/v2] need local={need_local} flash={need_flash} pro={need_pro}",
              flush=True)
        local_client = None
        if need_local:
            vllm_url = args.vllm_url or read_vllm_url()
            local_client = LocalQwenClient(url=vllm_url)
            print(f"[clients/v2] local Qwen3-VL via vLLM @ {local_client.url}",
                  flush=True)
        flash_client = GeminiClient(tier="flash") if need_flash else None
        pro_client = GeminiClient(tier="pro") if need_pro else None
        if need_flash or need_pro:
            require_gemini_key()
            print(f"[clients/v2] gemini key resolved", flush=True)
        v2_ctx = PipelineCtx(local_client, flash_client, pro_client)
        v3_meter = None
    else:
        # V3: import here so V2 runs don't pay the ultralytics import cost
        from agent_v3.agent import run_one_v3  # noqa: E402
        from agent_v3.cost_meter import CostMeter  # noqa: E402
        require_gemini_key()
        print(f"[clients/v3] gemini key resolved", flush=True)
        v2_ctx = None
        v3_meter = CostMeter(
            per_item_cap_usd=args.per_item_cap_usd,
            per_run_cap_usd=args.budget_usd,
            persist_path=args.out.parent / "cost_meter.json",
        )
        print(f"[clients/v3] cost meter: per_item=${args.per_item_cap_usd} "
              f"per_run=${args.budget_usd} (run_total so far ${v3_meter.run_total_usd:.4f})",
              flush=True)

    # Process pool — threading is fine because we're I/O bound (HTTP / API).
    # For V3 each worker ALSO runs ffmpeg/YOLO/OCR locally, so cap concurrency
    # lower (recommended 4) via the SLURM script.
    t0 = time.time()
    n_done_now = 0
    n_fail = 0
    n_total = len(pending)
    log_every = max(1, n_total // 20)  # ~20 progress lines

    def _process(it: dict) -> dict | None:
        vp = resolved[it["video_id"]]
        try:
            if args.pipeline == "v2":
                return run_one(v2_ctx, it, vp, max_new_tokens=args.max_new_tokens)
            else:
                return run_one_v3(it, vp, v3_meter)
        except Exception as e:
            print(f"[fail] {_item_key(it)}: {type(e).__name__}: {e}",
                  flush=True)
            return None

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(_process, it): it for it in pending}
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is None:
                    n_fail += 1
                else:
                    _append_jsonl(jsonl_path, rec)
                n_done_now += 1
                if n_done_now % log_every == 0 or n_done_now == n_total:
                    elapsed = time.time() - t0
                    rate = n_done_now / max(elapsed, 1e-9)
                    eta_s = (n_total - n_done_now) / max(rate, 1e-9)
                    print(
                        f"[progress] {n_done_now}/{n_total} ({100*n_done_now/n_total:.1f}%) "
                        f"fails={n_fail} rate={rate:.2f}/s "
                        f"elapsed={elapsed/60:.1f}m eta={eta_s/60:.1f}m",
                        flush=True,
                    )
    finally:
        if args.pipeline == "v2" and v2_ctx is not None:
            v2_ctx.close()

    # Consolidate jsonl → final JSON (same schema for V2/V3)
    final_items = []
    seen = set()
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            k = _item_key(rec)
            if k in seen:
                continue  # dedup
            seen.add(k)
            final_items.append(rec)
    # Preserve original order from `items_raw`
    by_key = {_item_key(r): r for r in final_items}
    ordered = [by_key[_item_key(it)] for it in items_raw if _item_key(it) in by_key]

    payload = {
        "model_id": "agentic_v3" if args.pipeline == "v3" else "agentic_v2",
        "pipeline": args.pipeline,
        "attn_implementation": (
            "gemini-flash+gemini-pro+tools(ffmpeg,yolo,easyocr)"
            if args.pipeline == "v3"
            else "vllm+gemini-api"
        ),
        "num_frames": args.num_frames,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "items": ordered,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(
        f"[done] wrote {len(ordered)}/{len(items_raw)} items to {args.out} "
        f"({n_fail} failures, elapsed {elapsed/60:.1f}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
