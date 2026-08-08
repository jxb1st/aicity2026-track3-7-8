#!/usr/bin/env python3
"""Pool ms-swift `swift infer` result files into the {item_index, task_type, responses[]} format
used by sc_aggregate.py. Pooling across files = self-consistency (k runs of one model) AND/OR
ensemble (one run each of several models).

swift infer rows carry {response, messages:[system,user "<video>\\n{q}"], videos:[path]} but NOT
item_index, so we join each row to the manifest by key (video_path, user_message_content).
"""
import argparse
import json
from collections import defaultdict


def user_content(messages):
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    raise ValueError("no user message")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="infer manifest with item_index+task_type (val_infer/test_infer)")
    ap.add_argument("--results", nargs="+", required=True, help="one or more swift infer result jsonls")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    key2meta = {}
    for l in open(args.manifest):
        if not l.strip():
            continue
        m = json.loads(l)
        key2meta[(m["videos"][0], user_content(m["messages"]))] = (m["item_index"], m.get("task_type", ""))

    pooled = defaultdict(lambda: {"task": None, "video": None, "responses": []})
    n_unmatched = 0
    for fp in args.results:
        for l in open(fp):
            if not l.strip():
                continue
            r = json.loads(l)
            key = (r["videos"][0], user_content(r["messages"]))
            if key not in key2meta:
                n_unmatched += 1
                continue
            iidx, task = key2meta[key]
            pooled[iidx]["task"] = task
            pooled[iidx]["video"] = r["videos"][0]
            pooled[iidx]["responses"].append(r["response"])

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for iidx, d in pooled.items():
            f.write(json.dumps({"item_index": iidx, "task_type": d["task"],
                                "video": d["video"], "responses": d["responses"]}) + "\n")
    print(f"pooled {len(pooled)} items from {len(args.results)} file(s); unmatched rows={n_unmatched}")


if __name__ == "__main__":
    main()
