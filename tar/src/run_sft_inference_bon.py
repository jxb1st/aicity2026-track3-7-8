"""Best-of-N inference for SFT'd Qwen3-VL-8B (Phase 3 merged).

Re-runs ONLY the closed-form tasks (BCQ, MCQ, BCQ OE, MCQ OE, temporal_loc)
with N samples per item at temperature > 0, then aggregates by majority vote
(or median for temporal). Open-ended tasks (open_qa, causal_linkage, scene/
temporal_description, summarization) are skipped — caller should re-use the
greedy Phase 3 predictions for those.

Output: a fresh predictions.json containing ONLY the closed-form tasks with
per-item aggregated answers. Merge separately with the greedy predictions.

Usage:
    python src/run_sft_inference_bon.py \\
        --questions data/aicity_track3_test/test.json \\
        --out outputs/sft_phase3_test_bon/closed_form_predictions.json
"""
from __future__ import annotations
import argparse
import json
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.clients.local_qwen import LocalQwenClient, build_video_message  # noqa: E402
from agent.config import read_vllm_url  # noqa: E402
from aicity_io import parse_output, resolve_video  # noqa: E402
from aicity_prompts import TASK_WRAPPERS, get_system_prompt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()

# Per-task sampling config — only closed-form tasks (4 vote-able + 1 median).
# Open-ended free-text tasks are intentionally omitted; caller should reuse
# Phase 3 greedy predictions for them.
SAMPLING_CONFIG = {
    "bcq":                   {"n": 15, "temperature": 0.5, "top_p": 0.95},
    "mcq":                   {"n": 15, "temperature": 0.5, "top_p": 0.95},
    "bcq_openended":         {"n": 15, "temperature": 0.5, "top_p": 0.95},
    "mcq_openended":         {"n": 15, "temperature": 0.5, "top_p": 0.95},
    "temporal_localization": {"n": 15, "temperature": 0.3, "top_p": 0.95},
}


def _parse_time(ts: str) -> float:
    """Parse 'MM:SS' or 'MM:SS.FF' to seconds. Raise ValueError on garbage."""
    parts = str(ts).strip().split(":")
    if len(parts) != 2:
        raise ValueError(ts)
    return int(parts[0]) * 60 + float(parts[1])


def _format_time(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:05.2f}"


def _extract_yn(ans: str) -> str | None:
    """First word of `ans` mapped to 'Yes' or 'No', else None."""
    s = ans.strip().lower()
    if not s:
        return None
    if s.startswith("yes") or s.startswith("y "):
        return "Yes"
    if s.startswith("no") or s.startswith("n "):
        return "No"
    # First standalone Yes/No anywhere in the string
    m = re.search(r"\b(yes|no)\b", s)
    if m:
        return m.group(1).capitalize()
    return None


def _extract_letter(ans: str) -> str | None:
    """First A/B/C/D letter mention in `ans`, else None."""
    s = ans.strip()
    # Forms: "B", "B)", "(B)", "B. blah", "B - blah", "Option B", "Answer: B"
    m = re.match(r"^\(?([A-Da-d])\)?[).\s,:]", s)
    if m:
        return m.group(1).upper()
    if re.fullmatch(r"[A-Da-d]", s):
        return s.upper()
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1) if m else None


def aggregate_bcq(raws: list[str]) -> str:
    """Majority vote on Yes/No; return first raw matching the majority label."""
    parsed = [(r, _extract_yn(parse_output(r)[1])) for r in raws]
    votes = [yn for _, yn in parsed if yn is not None]
    if not votes:
        return raws[0]
    majority = Counter(votes).most_common(1)[0][0]
    for r, yn in parsed:
        if yn == majority:
            return r
    return raws[0]


def aggregate_mcq(raws: list[str]) -> str:
    """Majority vote on A/B/C/D; return first raw matching the majority letter."""
    parsed = [(r, _extract_letter(parse_output(r)[1])) for r in raws]
    votes = [l for _, l in parsed if l is not None]
    if not votes:
        return raws[0]
    majority = Counter(votes).most_common(1)[0][0]
    for r, l in parsed:
        if l == majority:
            return r
    return raws[0]


def aggregate_temporal(raws: list[str]) -> str:
    """Pick the prediction whose start/end times are closest to the median."""
    parsed = []
    for i, raw in enumerate(raws):
        _, ans = parse_output(raw)
        try:
            # Find first JSON object in the answer text
            m = re.search(r"\{[^{}]*\}", ans, re.DOTALL)
            if not m:
                continue
            obj = json.loads(m.group(0))
            s = _parse_time(obj["start"])
            e = _parse_time(obj["end"])
            parsed.append((i, s, e))
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
    if not parsed:
        return raws[0]
    starts = [p[1] for p in parsed]
    ends = [p[2] for p in parsed]
    s_med = statistics.median(starts)
    e_med = statistics.median(ends)
    best_i = min(parsed, key=lambda p: abs(p[1] - s_med) + abs(p[2] - e_med))[0]
    return raws[best_i]


AGGREGATORS = {
    "bcq": aggregate_bcq,
    "mcq": aggregate_mcq,
    "bcq_openended": aggregate_bcq,    # vote on Yes/No, take majority's text
    "mcq_openended": aggregate_mcq,    # vote on letter, take majority's text
    "temporal_localization": aggregate_temporal,
}


def _format_user(item: dict) -> str:
    wrapper = TASK_WRAPPERS.get(item["task_type"], "{question}")
    return wrapper.format(question=item["question"])


def _item_key(it: dict) -> str:
    if it.get("item_index"):
        return it["item_index"]
    qhash = hash(it.get("question", "")) & 0xFFFFFFFF
    return f"{it.get('video_id', '?')}::{it.get('task_type', '?')}::{qhash:08x}"


def _read_done_keys(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    done = set()
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(_item_key(rec))
            except json.JSONDecodeError:
                pass
    return done


def _append_jsonl(jsonl_path: Path, rec: dict) -> None:
    with _LOCK:
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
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
        default=PROJECT_ROOT / "outputs/sft_phase3_test_bon/closed_form_predictions.json",
    )
    ap.add_argument("--vllm_url", type=str, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=4096)
    args = ap.parse_args()

    doc = json.load(open(args.questions))
    items_raw = doc["items"] if isinstance(doc, dict) and "items" in doc else doc

    # Filter to only the closed-form tasks defined in SAMPLING_CONFIG
    closed_form_tasks = set(SAMPLING_CONFIG.keys())
    items_filtered = [it for it in items_raw if it["task_type"] in closed_form_tasks]
    print(f"[load] {len(items_raw)} items total, {len(items_filtered)} closed-form items "
          f"({sorted(closed_form_tasks)})", flush=True)

    # Resolve videos eagerly
    resolved = {}
    for it in items_filtered:
        vid = it["video_id"]
        if vid not in resolved:
            resolved[vid] = resolve_video(args.video_dir, vid)
    print(f"[resolve] {len(resolved)} unique videos resolved", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out.with_suffix(".jsonl")

    done_keys = _read_done_keys(jsonl_path)
    if done_keys:
        print(f"[resume] {len(done_keys)} items already done; skipping", flush=True)
    pending = [it for it in items_filtered if _item_key(it) not in done_keys]
    print(f"[pending] {len(pending)} items to process (best-of-N)", flush=True)

    vllm_url = args.vllm_url or read_vllm_url()
    client = LocalQwenClient(url=vllm_url, model=args.model)
    print(f"[client] vLLM @ {client.url} model={client.model}", flush=True)

    t0 = time.time()
    n_done = 0
    n_fail = 0
    n_total = len(pending)
    log_every = max(1, n_total // 20)

    def _process(it: dict) -> dict | None:
        task = it["task_type"]
        cfg = SAMPLING_CONFIG[task]
        vp = resolved[it["video_id"]]
        try:
            messages = build_video_message(get_system_prompt(), vp, _format_user(it))
            t_item = time.time()
            samples = client.chat(
                messages,
                max_tokens=args.max_tokens,
                temperature=cfg["temperature"],
                n=cfg["n"],
                top_p=cfg.get("top_p", 1.0),
            )
            if isinstance(samples, str):
                samples = [samples]
            aggregator = AGGREGATORS[task]
            raw = aggregator(samples)
            reasoning, answer = parse_output(raw)
            video_id = it.get("video_id", "")
            video_path_rel = (
                f"videos/{video_id}" if "/" in video_id
                else f"videos/{vp.name}"
            )
            return {
                **it,
                "video_path_relative": video_path_rel,
                "raw_output": raw,
                "predicted_reasoning": reasoning,
                "predicted_answer": answer,
                "elapsed_s": round(time.time() - t_item, 2),
                "pipeline": "sft_local_qwen_bon",
                "bon_n": cfg["n"],
                "bon_temperature": cfg["temperature"],
                "bon_all_samples": samples,
            }
        except Exception as e:
            print(f"[fail] {_item_key(it)}: {type(e).__name__}: {e!s:.200}", flush=True)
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
                n_done += 1
                if n_done % log_every == 0 or n_done == n_total:
                    elapsed = time.time() - t0
                    rate = n_done / max(elapsed, 1e-9)
                    eta = (n_total - n_done) / max(rate, 1e-9)
                    print(
                        f"[progress] {n_done}/{n_total} ({100*n_done/n_total:.1f}%) "
                        f"fails={n_fail} rate={rate:.2f}/s "
                        f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )
    finally:
        client.close()

    # Consolidate jsonl → JSON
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
                continue
            seen.add(k)
            final_items.append(rec)
    by_key = {_item_key(r): r for r in final_items}
    ordered = [by_key[_item_key(it)] for it in items_filtered if _item_key(it) in by_key]

    payload = {
        "model_id": "sft_qwen3vl_8b_phase3_bon",
        "pipeline": "sft_local_qwen_bon",
        "attn_implementation": "vllm",
        "num_frames": 0,
        "max_new_tokens": args.max_tokens,
        "do_sample": True,
        "sampling_config": SAMPLING_CONFIG,
        "items": ordered,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(
        f"[done] wrote {len(ordered)}/{len(items_filtered)} closed-form items to {args.out} "
        f"({n_fail} failures, elapsed {elapsed/60:.1f}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
