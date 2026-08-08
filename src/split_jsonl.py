#!/usr/bin/env python3
"""Split a jsonl into N shards (round-robin) -> <out_prefix>.<i>.jsonl. For data-parallel infer."""
import argparse, json, os

p = argparse.ArgumentParser()
p.add_argument("--inp", required=True)
p.add_argument("--out_prefix", required=True)
p.add_argument("--n", type=int, required=True)
a = p.parse_args()

rows = [l for l in open(a.inp) if l.strip()]
os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)) or ".", exist_ok=True)
fhs = [open(f"{a.out_prefix}.{i}.jsonl", "w") for i in range(a.n)]
for idx, line in enumerate(rows):
    fhs[idx % a.n].write(line)
for fh in fhs:
    fh.close()
print(f"split {len(rows)} rows into {a.n} shards -> {a.out_prefix}.<0..{a.n-1}>.jsonl")
