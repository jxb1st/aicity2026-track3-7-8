#!/usr/bin/env python3
"""Local PSI-VQA (Track 8) scorer for held-out val (official scoring is server-side).

Metrics (per the Track 8 leaderboard):
  - BCQ:  Macro-F1 (primary) + Accuracy   (Yes/No)
  - MCQ:  Accuracy (single letter A-D)
  - Open QA: Cue-F1 via sentence-transformers all-MiniLM-L6-v2, cosine threshold 0.55
  - Temporal Localization: mean temporal IoU
  Final = 100 * mean(bcq_macro_f1, openqa_cue_f1, mcq_acc, temporal_miou)

The Open-QA Cue-F1 here is our best reconstruction of the official cue-level matching:
each answer is a bulleted list of cues (or "None"); a predicted cue counts as matched if its
max cosine similarity to any reference cue >= 0.55. Per-item F1, averaged. This is an
APPROXIMATION used only for local model selection; the leaderboard value is authoritative.

Env: needs sentence-transformers (scratch PYLIB) + all-MiniLM-L6-v2 (HF cache). No fallback:
if sentence-transformers is unavailable, the script raises.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

_ST = None
THRESH = 0.55


def _embedder():
    global _ST
    if _ST is None:
        from sentence_transformers import SentenceTransformer
        _ST = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _ST


def _extract_yesno(text):
    s = str(text).strip().lower()
    m = re.match(r"^(yes|no)\b", s) or re.search(r"\b(yes|no)\b", s)
    return m.group(1) if m else None


def _extract_letter(text):
    s = str(text).strip()
    m = re.match(r"^\(?([A-Da-d])\)?[).\s,:]", s)
    if m:
        return m.group(1).upper()
    if re.fullmatch(r"[A-Da-d]", s):
        return s.upper()
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1) if m else None


def _parse_ts(ts):
    parts = str(ts).strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return float(ts)


def _extract_interval(text):
    m = re.search(r"\{[^{}]*\"start\"[^{}]*\}", str(text), re.DOTALL)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        return _parse_ts(o["start"]), _parse_ts(o["end"])
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None


def _cues(text):
    """Split a bulleted-cue answer into individual cues; 'None'/empty -> []."""
    s = str(text).strip()
    if not s or s.lower() == "none":
        return []
    lines = [re.sub(r"^[-*•]\s*", "", ln).strip() for ln in s.splitlines()]
    return [ln for ln in lines if ln]


def score_bcq(df):
    gts, preds = [], []
    for _, r in df.iterrows():
        g = _extract_yesno(r["answer"])
        p = _extract_yesno(r["prediction"])
        assert g in ("yes", "no"), f"bad BCQ gt: {r['answer']!r}"
        gts.append(g)
        preds.append(p if p in ("yes", "no") else ("no" if g == "yes" else "yes"))  # wrong on unparse
    acc = float(np.mean([g == p for g, p in zip(gts, preds)]))
    macro = float(f1_score(gts, preds, labels=["yes", "no"], average="macro", zero_division=0))
    return {"bcq_macro_f1": macro, "bcq_accuracy": acc}


def score_mcq(df):
    correct = 0
    for _, r in df.iterrows():
        g = _extract_letter(r["answer"])
        p = _extract_letter(r["prediction"])
        assert g, f"bad MCQ gt: {r['answer']!r}"
        correct += int(g == p)
    return {"mcq_accuracy": correct / len(df)}


def score_temporal(df):
    ious = []
    for _, r in df.iterrows():
        gt = _extract_interval(r["answer"])
        pred = _extract_interval(r["prediction"])
        if gt is None:
            raise ValueError(f"unparseable temporal GT: {r['answer']!r}")
        if pred is None:
            ious.append(0.0)
            continue
        gs, ge = gt
        ps, pe = pred
        inter = max(0.0, min(ge, pe) - max(gs, ps))
        union = max(0.0, (ge - gs) + (pe - ps) - inter)
        ious.append(inter / union if union > 0 else 0.0)
    return {"temporal_localization_miou": float(np.mean(ious))}


def score_openqa(df):
    emb = _embedder()
    f1s = []
    for _, r in df.iterrows():
        gc = _cues(r["answer"])
        pc = _cues(r["prediction"])
        if not gc and not pc:
            f1s.append(1.0)
            continue
        if not gc or not pc:
            f1s.append(0.0)
            continue
        ge = emb.encode(gc, normalize_embeddings=True)
        pe = emb.encode(pc, normalize_embeddings=True)
        sim = pe @ ge.T  # (n_pred, n_gt) cosine
        tp_p = int(np.sum(sim.max(axis=1) >= THRESH))
        tp_g = int(np.sum(sim.max(axis=0) >= THRESH))
        prec = tp_p / len(pc)
        rec = tp_g / len(gc)
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return {"openqa_cue_f1": float(np.mean(f1s))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True, help="PSI val_gt.json (tao-vl-reason, real answers)")
    p.add_argument("--submission", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    gt = pd.DataFrame(json.load(open(args.gt))["items"])
    sub = pd.read_csv(args.submission)
    df = gt.merge(sub, on="item_index", how="inner")
    assert len(df) == len(gt), f"merge mismatch: {len(df)} vs {len(gt)} (missing predictions?)"

    metrics = {}
    by = {t: df[df["task_type"] == t] for t in df["task_type"].unique()}
    if "bcq" in by:
        metrics.update(score_bcq(by["bcq"]))
    if "mcq" in by:
        metrics.update(score_mcq(by["mcq"]))
    if "open_qa" in by:
        metrics.update(score_openqa(by["open_qa"]))
    if "temporal_localization" in by:
        metrics.update(score_temporal(by["temporal_localization"]))

    final_parts = [metrics.get("bcq_macro_f1"), metrics.get("openqa_cue_f1"),
                   metrics.get("mcq_accuracy"), metrics.get("temporal_localization_miou")]
    if all(x is not None for x in final_parts):
        metrics["final_score_x100"] = 100.0 * float(np.mean(final_parts))
    print(json.dumps(metrics, indent=2, sort_keys=True))
    if args.out:
        json.dump(metrics, open(args.out, "w"), indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
