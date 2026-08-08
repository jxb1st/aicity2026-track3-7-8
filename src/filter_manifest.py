#!/usr/bin/env python3
"""Filter an inference manifest by task_type.

Used for per-task frame-rate decoding on PSI: the dense-frame finding means MCQ questions want
fps 8 while temporal-localization must stay at the fps-2 training rate (see docs/methods.md). Split
the test manifest by task, decode each subset at its own FPS, then concatenate the two submission
CSVs (they are disjoint by item_index):

  python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_mcq.jsonl   --include mcq
  python src/filter_manifest.py --inp data/psi/test_infer.jsonl --out data/psi/test_rest.jsonl  --exclude mcq
  # then: sbatch ... FPS=8 ... MANIFEST=data/psi/test_mcq.jsonl  (see scripts/infer.slurm)
  #       sbatch ... FPS=2 ... MANIFEST=data/psi/test_rest.jsonl
  # merge: head -1 mcq.csv > final.csv && tail -n +2 mcq.csv >> final.csv && tail -n +2 rest.csv >> final.csv

No silent fallbacks: a row missing task_type raises.
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--include", nargs="+", help="keep only rows whose task_type is in this set")
    g.add_argument("--exclude", nargs="+", help="drop rows whose task_type is in this set")
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    inc = set(a.include) if a.include else None
    exc = set(a.exclude) if a.exclude else None
    kept = []
    for r in rows:
        t = r["task_type"]  # raise if absent
        if (t in inc) if inc is not None else (t not in exc):
            kept.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"filtered {len(rows)} -> {len(kept)} rows -> {a.out}")


if __name__ == "__main__":
    main()
