"""MCQ option scoring via per-option Yes/No logprob.

Strategy
--------
Tier 0 SFT (no-reasoning) hit BCQ=0.85 but MCQ=0.75 on the leaderboard. The
hypothesis: the model is well-calibrated for Yes/No discrimination but loses
points at the bare-letter MCQ format because 4-way discrimination is a harder
output space than 2-way. Decompose each MCQ into 4 BCQ-style verification
questions ("Is option X the right answer? Yes/No"), then pick the option
whose 'Yes' has the highest logprob.

This is the *logprob-form* of P(option | video, Q) — for each option we read
logP(Yes) at the answer position rather than just the argmax token. That way
even when the model says Yes to multiple options we still get a confidence
ordering instead of a tie.

Format is in-distribution: the user-side prompt asks "Answer with Yes or No",
the model emits `<answer>Yes</answer>` (Tier 0 trained format).

Output
------
Builds a new submission CSV that replaces only the MCQ rows in
`--baseline_submission` with our picks; all other tasks pass through
unchanged.

Diagnostics: `mcq_optscore_diagnostics.json` records per-item per-option
logP(Yes), the picked letter, and the baseline pick for A/B comparison.

Usage
-----
    python src/run_mcq_optscore_logprob.py \
        --questions data/aicity_track3_test/test.json \
        --baseline_submission outputs/sft_phase3_noreason_test_bon/submission_postB.csv \
        --out_dir outputs/sft_phase3_noreason_test_optscore \
        --concurrency 8

Concurrency is per-item; the 4 option calls for one item run sequentially
inside that worker.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.config import read_vllm_url  # noqa: E402
from aicity_io import resolve_video  # noqa: E402
from aicity_prompts import SYSTEM_PROMPT_NO_REASONING  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PRINT_LOCK = threading.Lock()

LETTERS = ("A", "B", "C", "D")
OPTION_RE = re.compile(
    r"^\s*\(?([ABCD])[\.\):]\s*(.+?)(?=^\s*\(?[ABCD][\.\):]|\Z)",
    re.MULTILINE | re.DOTALL,
)


def parse_options(question: str) -> dict[str, str]:
    """Extract {letter: option_text} from an MCQ question."""
    opts = {}
    for m in OPTION_RE.finditer(question):
        letter = m.group(1).upper()
        text = m.group(2).strip()
        for marker in ("\nAnswer with", "\nReply with", "\nChoose the correct"):
            if marker in text:
                text = text.split(marker)[0].strip()
        opts[letter] = text
    return opts


def question_stem(question: str) -> str:
    """Return the question text BEFORE the options block."""
    m = OPTION_RE.search(question)
    if m:
        return question[:m.start()].strip()
    return question.strip()


def build_prompt_text(stem: str, letter: str, option_text: str) -> str:
    """Per-option BCQ-style verification prompt.

    Mirrors the BCQ training format (which Tier 0 hit 0.85 on): a question
    paired with "Answer with only Yes or No." Model emits
    `<answer>Yes</answer>` or `<answer>No</answer>`.
    """
    return (
        f"{stem}\n\n"
        f"Candidate answer: {letter}) {option_text}\n\n"
        f"Based ONLY on what is visible in the video, is this candidate the "
        f"correct answer to the question? Answer with only Yes or No."
    )


def build_video_messages(video_path: Path, user_text: str) -> list[dict]:
    encoded = urllib.parse.quote(str(video_path.resolve()), safe="/:")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_NO_REASONING},
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": f"file://{encoded}"}},
            {"type": "text", "text": user_text},
        ]},
    ]


def _clean_token(s: str) -> str:
    """Strip all non-alphanumeric chars and lowercase. Handles BPE merges
    like '>Yes' / '>No' / 'Yes!' / ' yes' uniformly."""
    return re.sub(r"[^A-Za-z0-9]+", "", s).lower()


def _is_yes_token(s: str) -> bool:
    c = _clean_token(s)
    return c == "yes"


def _is_no_token(s: str) -> bool:
    c = _clean_token(s)
    return c == "no"


def score_option_yes_logprob(
    http: httpx.Client, url: str, model: str,
    video_path: Path, stem: str, letter: str, option_text: str,
    max_tokens: int = 12, top_k: int = 20,
) -> dict:
    """Returns {'logP_yes': float, 'logP_no': float, 'picked': 'yes'|'no'|None,
                'gen': str, 'error': str|None, 'raw_tokens': list[str]}.

    We generate up to `max_tokens` greedily with logprobs enabled, scan the
    generated tokens for the first one that decodes to 'Yes' or 'No', and
    extract that position's top_logprobs. logP(yes) and logP(no) come from
    the SAME distribution (the model's next-token distribution at the answer
    slot), so the comparison is well-formed.

    On parse failure (model emits something other than Yes/No), logP_yes
    falls back to -inf so this option is downranked.
    """
    body = {
        "model": model,
        "messages": build_video_messages(
            video_path, build_prompt_text(stem, letter, option_text)),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_k,
    }
    r = http.post(f"{url}/chat/completions", json=body)
    if r.status_code != 200:
        return {
            "logP_yes": float("-inf"),
            "logP_no": float("-inf"),
            "picked": None,
            "gen": "",
            "error": f"HTTP {r.status_code}: {r.text[:200]}",
            "raw_tokens": [],
        }
    data = r.json()
    choice = data["choices"][0]
    gen = choice["message"]["content"]
    logprobs = (choice.get("logprobs") or {}).get("content") or []

    # Scan generated tokens for the first Yes/No-decoding token.
    target_tok = None
    raw_tokens = []
    for tok in logprobs:
        raw_tokens.append(tok["token"])
        t = tok["token"]
        if _is_yes_token(t) or _is_no_token(t):
            target_tok = tok
            break

    if target_tok is None:
        return {
            "logP_yes": float("-inf"),
            "logP_no": float("-inf"),
            "picked": None,
            "gen": gen,
            "error": "no_yesno_token_emitted",
            "raw_tokens": raw_tokens,
        }

    # Scan the top_logprobs at this position for Yes / No.
    logP_yes = float("-inf")
    logP_no = float("-inf")
    for tlp in target_tok.get("top_logprobs") or []:
        t = tlp["token"]
        lp = tlp["logprob"]
        if _is_yes_token(t) and lp > logP_yes:
            logP_yes = lp
        elif _is_no_token(t) and lp > logP_no:
            logP_no = lp

    # The argmax token (target_tok itself) also counts.
    if _is_yes_token(target_tok["token"]) and target_tok["logprob"] > logP_yes:
        logP_yes = target_tok["logprob"]
    if _is_no_token(target_tok["token"]) and target_tok["logprob"] > logP_no:
        logP_no = target_tok["logprob"]

    picked = "yes" if logP_yes >= logP_no else "no"
    return {
        "logP_yes": logP_yes,
        "logP_no": logP_no,
        "picked": picked,
        "gen": gen,
        "error": None,
        "raw_tokens": raw_tokens,
    }


def pick_baseline_letter(s: str) -> str:
    m = re.match(r"\(?([A-Da-d])", str(s).strip())
    return m.group(1).upper() if m else "A"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--baseline_submission", type=Path, required=True)
    ap.add_argument("--video_dir", type=Path,
                    default=Path("./data/aicity_track3/videos"))
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--vllm_url", type=str, default=None)
    ap.add_argument("--vllm_status_file", type=Path, default=None,
                    help="Path to vllm_*.txt status file (override auto-discovery)")
    ap.add_argument("--model", type=str,
                    default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=12)
    ap.add_argument("--top_k_logprobs", type=int, default=20)
    ap.add_argument("--timeout_s", type=float, default=600.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve vLLM URL
    if args.vllm_url:
        url = args.vllm_url
    elif args.vllm_status_file is not None:
        url = args.vllm_status_file.read_text().strip()
        if not url:
            raise SystemExit(f"vllm status file is empty: {args.vllm_status_file}")
    else:
        url = read_vllm_url()
    url = url.rstrip("/")
    print(f"[vllm] {url}", flush=True)

    # Load test set & filter MCQ
    doc = json.load(open(args.questions))
    all_items = doc["items"] if isinstance(doc, dict) else doc
    mcq_items = [it for it in all_items if it["task_type"] == "mcq"]
    print(f"[load] {len(all_items)} total items, {len(mcq_items)} MCQ", flush=True)

    # Load baseline
    baseline = {r["item_index"]: r["prediction"]
                for r in csv.DictReader(open(args.baseline_submission))}
    print(f"[baseline] {len(baseline)} rows from {args.baseline_submission}",
          flush=True)

    # Resolve videos
    resolved: dict[str, Path | None] = {}
    for it in mcq_items:
        vid = it["video_id"]
        if vid not in resolved:
            try:
                resolved[vid] = resolve_video(args.video_dir, vid)
            except Exception as e:
                print(f"[skip-video] {vid}: {e}", flush=True)
                resolved[vid] = None
    valid = [it for it in mcq_items if resolved[it["video_id"]] is not None]
    print(f"[resolve] {len(valid)}/{len(mcq_items)} MCQ with valid video",
          flush=True)

    # Run
    t0 = time.time()
    results: dict[str, dict] = {}
    n_total = len(valid)
    n_done = 0

    def _process(it: dict) -> tuple[str, dict]:
        idx = it["item_index"]
        opts = parse_options(it["question"])
        stem = question_stem(it["question"])
        baseline_pred = baseline.get(idx, "A").strip()
        baseline_letter = pick_baseline_letter(baseline_pred)
        if len(opts) < 2:
            return idx, {
                "scores": {},
                "picked": baseline_letter,
                "baseline_letter": baseline_letter,
                "error": f"only {len(opts)} options parsed",
            }
        # Score each option (sequential per item to keep server load steady)
        with httpx.Client(timeout=args.timeout_s) as http:
            scores: dict[str, dict] = {}
            for letter in sorted(opts.keys()):
                scores[letter] = score_option_yes_logprob(
                    http, url, args.model,
                    resolved[it["video_id"]],
                    stem, letter, opts[letter],
                    max_tokens=args.max_tokens,
                    top_k=args.top_k_logprobs,
                )
        # Pick: argmax over logP_yes
        ranked = sorted(scores.items(),
                        key=lambda kv: kv[1]["logP_yes"], reverse=True)
        if ranked and math.isfinite(ranked[0][1]["logP_yes"]):
            picked = ranked[0][0]
        else:
            picked = baseline_letter
        return idx, {
            "scores": {k: {
                "logP_yes": v["logP_yes"],
                "logP_no": v["logP_no"],
                "picked": v["picked"],
                "gen": v["gen"][:200],
                "error": v["error"],
            } for k, v in scores.items()},
            "picked": picked,
            "baseline_letter": baseline_letter,
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(_process, it) for it in valid]
        for fut in as_completed(futures):
            idx, rec = fut.result()
            results[idx] = rec
            n_done += 1
            with _PRINT_LOCK:
                if n_done % max(1, n_total // 20) == 0 or n_done == n_total:
                    el = time.time() - t0
                    rate = n_done / max(el, 1e-9)
                    eta = (n_total - n_done) / max(rate, 1e-9)
                    print(
                        f"[mcq] {n_done}/{n_total} "
                        f"rate={rate:.2f}/s elapsed={el/60:.1f}m "
                        f"eta={eta/60:.1f}m",
                        flush=True,
                    )

    # Build new submission CSV
    out_csv = args.out_dir / "submission.csv"
    n_changed = n_same = 0
    flip_log = []
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_index", "prediction"])
        for it in all_items:
            idx = it["item_index"]
            if it["task_type"] == "mcq" and idx in results:
                rec = results[idx]
                pred = rec["picked"]
                base = rec["baseline_letter"]
                if pred != base:
                    n_changed += 1
                    flip_log.append({
                        "item_index": idx,
                        "video_id": it["video_id"],
                        "baseline": base,
                        "new": pred,
                        "scores": {k: {
                            "yes": v["logP_yes"],
                            "no": v["logP_no"],
                        } for k, v in rec["scores"].items()},
                    })
                else:
                    n_same += 1
                w.writerow([idx, pred])
            else:
                w.writerow([idx, baseline.get(idx, "")])

    # Save diagnostics
    with open(args.out_dir / "mcq_optscore_diagnostics.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    with open(args.out_dir / "mcq_optscore_flips.json", "w") as f:
        json.dump(flip_log, f, indent=2, ensure_ascii=False, default=str)

    print()
    print(f"=== logprob option scoring done ===")
    print(f"  scored: {n_total}")
    print(f"  changed vs baseline: {n_changed} ({100*n_changed/max(n_total,1):.1f}%)")
    print(f"  same as baseline:    {n_same}")
    print(f"  elapsed:             {(time.time()-t0)/60:.1f}m")
    print(f"  submission CSV:      {out_csv}")
    print(f"  flips log:           {args.out_dir/'mcq_optscore_flips.json'}")


if __name__ == "__main__":
    main()
