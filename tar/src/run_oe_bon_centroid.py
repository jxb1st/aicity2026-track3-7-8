"""Best-of-N sampling for the 5 pure open-ended tasks with centroid aggregation.

Tasks: open_qa, causal_linkage, scene_description, temporal_description,
video_summarization. Each has 80 items in the test set, currently predicted
by single greedy decoding.

Pipeline:
  1. For each item, sample N candidates with temperature.
  2. Pick the *centroid* sample: the one with highest mean pairwise BERTScore
     F1 against the other N-1 samples. Intuition: centroid is the model's
     "most consensual" rendition — outliers in style/content get filtered.

This is the open-ended analogue of the BCQ/MCQ majority vote (which works
because the answer space is discrete). For free-form text we need a similarity
proxy; BERTScore is the metric we'll be scored on, so picking by BERTScore
self-consistency aligns the aggregation with the eval.

Usage:
    python src/run_oe_bon_centroid.py \\
        --questions data/aicity_track3_test/test.json \\
        --out outputs/oe_bon_test/predictions.json \\
        --vllm_url http://host:8000/v1 \\
        --n 5 --temperature 0.5 \\
        --concurrency 16
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from agent.clients.local_qwen import LocalQwenClient, build_video_message  # noqa: E402
from agent.config import read_vllm_url  # noqa: E402
from aicity_io import parse_output, resolve_video  # noqa: E402
from aicity_prompts import TASK_WRAPPERS, get_system_prompt  # noqa: E402

OE_TASKS = {
    "open_qa", "causal_linkage", "scene_description",
    "temporal_description", "video_summarization",
}

_LOCK = threading.Lock()
_BERTSCORER = None
_BS_LOCK = threading.Lock()


def _format_user(item: dict) -> str:
    wrapper = TASK_WRAPPERS.get(item["task_type"], "{question}")
    return wrapper.format(question=item["question"])


def _get_scorer():
    """Lazy-load and cache the BERTScorer (thread-safe)."""
    global _BERTSCORER
    if _BERTSCORER is not None:
        return _BERTSCORER
    with _BS_LOCK:
        if _BERTSCORER is None:
            from bert_score import BERTScorer
            _BERTSCORER = BERTScorer(
                lang="en", rescale_with_baseline=True, device="cpu")
    return _BERTSCORER


def _warm_bertscore():
    """Force model load on main thread before any workers start."""
    s = _get_scorer()
    _, _, _ = s.score(["test sentence"], ["test sentence"])


def _extract_text(raw: str) -> str:
    """Return the answer body; fall back to raw if parsing fails."""
    _, ans = parse_output(raw)
    return (ans or raw).strip()


def centroid_pick(raws: list[str]) -> tuple[int, dict]:
    """Return (idx, info) of the BoN sample with highest mean pairwise
    BERTScore F1 against the other samples."""
    texts = [_extract_text(r) for r in raws]
    n = len(texts)
    if n <= 1:
        return 0, {"reason": "single_sample"}
    scorer = _get_scorer()
    # Build all (i,j) pairs with i!=j
    cand_list, ref_list, idx_list = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            cand_list.append(texts[i])
            ref_list.append(texts[j])
            idx_list.append((i, j))
    # Batch score
    _, _, F = scorer.score(cand_list, ref_list, batch_size=64)
    # Sum F1 per source i
    sums = [0.0] * n
    for k, (i, j) in enumerate(idx_list):
        sums[i] += F[k].item()
    means = [s / (n - 1) for s in sums]
    best_i = max(range(n), key=lambda x: means[x])
    return best_i, {
        "n": n,
        "best_mean_f1": means[best_i],
        "all_means": [round(m, 4) for m in means],
    }


def _item_key(it: dict) -> str:
    if it.get("item_index"):
        return it["item_index"]
    qhash = hash(it.get("question", "")) & 0xFFFFFFFF
    return f"{it.get('video_id','?')}::{it.get('task_type','?')}::{qhash:08x}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video_dir", type=Path,
                    default=Path("./data/aicity_track3/videos"))
    ap.add_argument("--vllm_url", type=str, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--task_filter", type=str, default=None,
                    help="Comma-separated subset of OE tasks to run. "
                         "Default = all 5. Example: "
                         "'causal_linkage,video_summarization,temporal_description,open_qa' "
                         "to skip scene_description.")
    args = ap.parse_args()
    if args.task_filter:
        selected = {t.strip() for t in args.task_filter.split(",") if t.strip()}
        unknown = selected - OE_TASKS
        if unknown:
            raise SystemExit(f"unknown task(s) in --task_filter: {unknown}")
        global _OE_ACTIVE
        _OE_ACTIVE = selected
    else:
        _OE_ACTIVE = OE_TASKS
    args.out.parent.mkdir(parents=True, exist_ok=True)

    doc = json.load(open(args.questions))
    all_items = doc["items"] if isinstance(doc, dict) else doc
    oe_items = [it for it in all_items if it["task_type"] in _OE_ACTIVE]
    print(f"[load] {len(all_items)} total, {len(oe_items)} open-ended "
          f"({sorted(_OE_ACTIVE)})", flush=True)

    # Resolve videos
    resolved = {}
    for it in oe_items:
        vid = it["video_id"]
        if vid not in resolved:
            try:
                resolved[vid] = resolve_video(args.video_dir, vid)
            except Exception as e:
                print(f"[skip-video] {vid}: {e}", flush=True)
                resolved[vid] = None
    pending = [it for it in oe_items if resolved[it["video_id"]] is not None]
    print(f"[resolve] {len(pending)} items with valid video", flush=True)

    url = args.vllm_url or read_vllm_url()
    client = LocalQwenClient(url=url, model=args.model)
    print(f"[client] vLLM @ {client.url}", flush=True)

    # Pre-warm BERTScore on main thread
    print(f"[bertscore] warming up …", flush=True)
    _warm_bertscore()
    print(f"[bertscore] ready", flush=True)

    t0 = time.time()
    results = []
    log_every = max(1, len(pending) // 20)
    done = 0

    def _process(it: dict) -> dict | None:
        vp = resolved[it["video_id"]]
        sys_prompt = get_system_prompt()
        user_text = _format_user(it)
        try:
            messages = build_video_message(sys_prompt, vp, user_text)
            t_item = time.time()
            raws = client.chat(
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                n=args.n,
            )
            if isinstance(raws, str):
                raws = [raws]
            best_i, info = centroid_pick(raws)
            best_raw = raws[best_i]
            reasoning, answer = parse_output(best_raw)
            return {
                **it,
                "raw_output": best_raw,
                "predicted_reasoning": reasoning,
                "predicted_answer": answer,
                "elapsed_s": round(time.time() - t_item, 2),
                "pipeline": "sft_local_qwen_bon_centroid",
                "bon_n": args.n,
                "bon_temperature": args.temperature,
                "bon_all_samples": raws,
                "bon_best_idx": best_i,
                "centroid_info": info,
            }
        except Exception as e:
            print(f"[fail] {_item_key(it)}: {type(e).__name__}: {e!s:.200}",
                  flush=True)
            return None

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = [ex.submit(_process, it) for it in pending]
            for fut in as_completed(futures):
                r = fut.result()
                if r is not None:
                    results.append(r)
                done += 1
                if done % log_every == 0 or done == len(pending):
                    el = time.time() - t0
                    rate = done / max(el, 1e-9)
                    eta = (len(pending) - done) / max(rate, 1e-9)
                    with _LOCK:
                        print(
                            f"[progress] {done}/{len(pending)} "
                            f"({100*done/len(pending):.1f}%) "
                            f"rate={rate:.2f}/s elapsed={el/60:.1f}m "
                            f"eta={eta/60:.1f}m",
                            flush=True,
                        )
    finally:
        client.close()

    # Write
    payload = {
        "model_id": "sft_qwen3vl_8b_phase3_noreason_oe_bon_centroid",
        "pipeline": "sft_local_qwen_bon_centroid",
        "attn_implementation": "vllm",
        "num_frames": 0,
        "max_new_tokens": args.max_tokens,
        "do_sample": True,
        "bon_n": args.n,
        "bon_temperature": args.temperature,
        "items": results,
    }
    json.dump(payload, open(args.out, "w"), indent=2, ensure_ascii=False)
    elapsed = time.time() - t0
    print(f"\n[done] wrote {len(results)}/{len(pending)} OE items to {args.out}")
    print(f"  elapsed {elapsed/60:.1f}m")


if __name__ == "__main__":
    main()
