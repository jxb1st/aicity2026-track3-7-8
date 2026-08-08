#!/usr/bin/env python3
"""Aggregate n-sample (and/or multi-model ensemble) vLLM outputs into a submission CSV.

Input: one or more infer_vllm jsonls (rows {item_index, task_type, responses:[...]}). Passing
multiple files pools their responses per item_index = ENSEMBLE.

Per-task fusion:
  bcq           -> majority Yes/No
  mcq           -> majority letter; emit the (medoid) full response carrying that letter
  temporal_localization -> median start & median end interval
  <text tasks>  -> MBR medoid (max mean pairwise cosine via MiniLM); n=1 -> the sample

Run in vlmevalkit env with PYTHONPATH=pylibs_score (sentence-transformers) for the medoid step.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict

import numpy as np

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
VOTE_YESNO = {"bcq"}
VOTE_LETTER = {"mcq"}
TEMPORAL = {"temporal_localization"}

_ST = None


def emb():
    global _ST
    if _ST is None:
        from sentence_transformers import SentenceTransformer
        _ST = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _ST


def strip_think(t):
    raw = str(t)
    x = THINK.sub("", raw)
    if "<think>" in x and "</think>" not in x:
        x = x.split("<think>", 1)[1]
    x = x.replace("<think>", "").replace("</think>", "")
    m = re.search(r"<answer>(.*?)</answer>", x, re.DOTALL)
    if m:
        x = m.group(1)
    x = x.strip()
    return x if x else re.sub(r"</?think>|</?answer>", "", raw).strip()


def yesno(t):
    s = t.strip().lower()
    m = re.match(r"^(yes|no)\b", s) or re.search(r"\b(yes|no)\b", s)
    return m.group(1) if m else None


def letter(t):
    s = t.strip()
    m = re.match(r"^\(?([A-Da-d])\)?[).\s,:]", s) or (re.fullmatch(r"[A-Da-d]", s) and re.match(r"(.)", s))
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1) if m else None


def parse_ts(x):
    parts = str(x).strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return float(x)


def fmt_ts(sec):
    m = int(sec // 60)
    s = sec - 60 * m
    return f"{m:02d}:{s:05.2f}"


def parse_interval(t):
    m = re.search(r"\{[^{}]*\"start\"[^{}]*\}", t, re.DOTALL)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        return parse_ts(o["start"]), parse_ts(o["end"])
    except Exception:
        return None


def medoid(texts):
    texts = [t for t in texts if t.strip()]
    if not texts:
        return "."
    if len(texts) == 1:
        return texts[0]
    e = emb().encode(texts, normalize_embeddings=True)
    sim = e @ e.T
    np.fill_diagonal(sim, 0)
    return texts[int(sim.mean(axis=1).argmax())]


def aggregate(task, responses):
    preds = [strip_think(r) for r in responses]
    if task in VOTE_YESNO:
        votes = [yesno(p) for p in preds if yesno(p)]
        if not votes:
            return "No"
        win = Counter(votes).most_common(1)[0][0]
        return "Yes" if win == "yes" else "No"
    if task in VOTE_LETTER:
        votes = [letter(p) for p in preds if letter(p)]
        if not votes:
            return medoid(preds)
        win = Counter(votes).most_common(1)[0][0]
        cand = [p for p in preds if letter(p) == win]
        return medoid(cand)  # full-text response carrying the winning letter
    if task in TEMPORAL:
        ivs = [parse_interval(p) for p in preds]
        ivs = [iv for iv in ivs if iv]
        if not ivs:
            return '{"start": "00:00", "end": "00:01"}'
        s = float(np.median([a for a, _ in ivs]))
        e = float(np.median([b for _, b in ivs]))
        return json.dumps({"start": fmt_ts(s), "end": fmt_ts(e)})
    return medoid(preds)  # text tasks -> MBR medoid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infer", nargs="+", required=True, help="one or more infer_vllm jsonls (pooled=ensemble)")
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()

    pool = defaultdict(lambda: {"task": None, "responses": []})
    for fp in args.infer:
        for l in open(fp):
            if not l.strip():
                continue
            r = json.loads(l)
            pool[r["item_index"]]["task"] = r["task_type"]
            pool[r["item_index"]]["responses"].extend(r["responses"])

    rows = []
    for iidx, d in pool.items():
        rows.append((iidx, aggregate(d["task"], d["responses"])))

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_index", "prediction"])
        for iidx, pred in rows:
            w.writerow([iidx, pred if pred.strip() else "."])
    print(f"wrote {args.out_csv}: {len(rows)} rows (from {len(args.infer)} model(s))")


if __name__ == "__main__":
    main()
