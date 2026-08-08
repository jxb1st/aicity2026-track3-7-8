#!/usr/bin/env python3
"""Turn an ms-swift `swift infer` result jsonl into an AI City submission CSV.

ms-swift's dataset loader strips extra columns, so the infer result rows only carry
{response, messages, videos} — NOT item_index. We therefore join each result row back to the
manifest (val.jsonl/test.jsonl, which has item_index+task_type+video+question) on the key
(video_path, user_message_content). Robust to shard reordering.

We strip the model's <think>...</think> reasoning trace (the official scorer uses raw prediction
text; reasoning would corrupt Yes/No / letter extraction), then write `item_index,prediction`.
"""
import argparse
import csv
import json
import re
from collections import defaultdict, deque

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text):
    """Return the post-reasoning answer. Handles complete <think>...</think>, a dangling
    (truncated) <think> with no close, and <answer>..</answer> wrappers. Never returns empty
    if the model produced ANY text: a truncated reasoning block (no answer emitted) falls back
    to the reasoning content itself, which is the only signal available."""
    raw = str(text)
    t = THINK_RE.sub("", raw)  # drop complete think blocks
    if "<think>" in t and "</think>" not in t:
        # truncated: reasoning never closed, no separate answer -> use the reasoning text
        t = t.split("<think>", 1)[1]
    t = t.replace("<think>", "").replace("</think>", "")
    m = re.search(r"<answer>(.*?)</answer>", t, re.DOTALL)
    if m:
        t = m.group(1)
    t = t.strip()
    if not t:  # answer-only-think and nothing after, or empty -> fall back to raw text minus tags
        t = re.sub(r"</?think>|</?answer>", "", raw).strip()
    return t


def user_content(messages):
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    raise ValueError("no user message in row")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infer_result", required=True, help="swift infer result jsonl (concat of shards)")
    p.add_argument("--manifest", required=True, help="the *_infer.jsonl fed to swift infer (has item_index)")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--keep_think", action="store_true")
    args = p.parse_args()

    # manifest key -> queue of item_index (handle rare duplicate (video,question))
    man_keys = defaultdict(deque)
    n_man = 0
    for l in open(args.manifest):
        if not l.strip():
            continue
        m = json.loads(l)
        man_keys[(m["videos"][0], user_content(m["messages"]))].append(m["item_index"])
        n_man += 1

    out, n_empty, seen = [], 0, set()
    for l in open(args.infer_result):
        if not l.strip():
            continue
        r = json.loads(l)
        key = (r["videos"][0], user_content(r["messages"]))
        if not man_keys[key]:
            raise KeyError(f"no manifest match (or duplicate exhausted) for key={key}")
        iidx = man_keys[key].popleft()
        if iidx in seen:
            raise ValueError(f"duplicate item_index resolved: {iidx}")
        seen.add(iidx)
        pred = r["response"] if args.keep_think else strip_think(r["response"])
        if not pred.strip():
            n_empty += 1
            pred = "."  # guarantee non-empty: pandas reads "" as NaN and the scorer crashes
        out.append((iidx, pred))

    leftover = sum(len(q) for q in man_keys.values())
    if leftover:
        raise ValueError(f"{leftover}/{n_man} manifest items had no prediction (infer incomplete?)")

    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_index", "prediction"])
        for iidx, pred in out:
            w.writerow([iidx, pred])
    print(f"wrote {args.out_csv}: {len(out)}/{n_man} rows ({n_empty} empty predictions)")


if __name__ == "__main__":
    main()
