#!/usr/bin/env python3
"""Convert AI City 2026 tao-vl-reason JSON -> ms-swift video-SFT jsonl + inference manifests.

Outputs (under --out_dir):
  train.jsonl     ms-swift rows: {"messages":[...], "videos":[abs_path]}  (training split)
  val.jsonl       inference manifest rows (held-out val): {item_index, task_type, video, question, answer}
  val_gt.json     tao-vl-reason-v1.0 doc with REAL answers (scoreable by the official evaluate.py)
  (test mode) test.jsonl  inference manifest rows (no answers)

Design rule: NO silent fallbacks. A missing video, unknown task, or missing field raises
immediately.

Data locations are read from environment variables (see configs/env.example.sh):
  AICITY_DATA_ROOT   root that holds the two dataset trees   (default ./data)
  AICITY_TRACK3_DIR  TAR (track 3) tao-vl-reason tree         (default $AICITY_DATA_ROOT/aicity_track3)
  AICITY_PSI_DIR     PSI (track 8) tao-vl-reason tree         (default $AICITY_DATA_ROOT/psi_vqa)
"""
import argparse
import hashlib
import json
import os
import random
from collections import defaultdict

_DATA_ROOT = os.environ.get("AICITY_DATA_ROOT", "./data")
TRACK3 = os.environ.get("AICITY_TRACK3_DIR", os.path.join(_DATA_ROOT, "aicity_track3"))
PSI = os.environ.get("AICITY_PSI_DIR", os.path.join(_DATA_ROOT, "psi_vqa"))

# Tasks scored by BERTScore (free-text); the rest are bcq/mcq (extraction) / temporal (mIoU).
OPEN_ENDED_TASKS = frozenset({
    "bcq_openended", "mcq_openended", "open_qa",
    "causal_linkage", "scene_description", "temporal_description",
    "video_summarization",
})

# Per-dataset train task -> annotation filename.
TAR_TASKS = {
    "bcq": "bcq.json", "bcq_openended": "bcq_openended.json",
    "mcq": "mcq.json", "mcq_openended": "mcq_openended.json",
    "open_qa": "open_qa.json", "causal_linkage": "causal_linkage.json",
    "scene_description": "scene_description.json",
    "temporal_description": "temporal_description.json",
    "temporal_localization": "temporal_localization.json",
    "video_summarization": "video_summarization.json",
}
PSI_TASKS = {
    "bcq": "bcq.json", "mcq": "mcq.json",
    "open_qa": "open_qa.json", "temporal_localization": "temporal_localization.json",
}
PSI_TEST_TASKS = {
    "bcq": "bcq_questions.json", "mcq": "mcq_questions.json",
    "open_qa": "open_qa_questions.json",
    "temporal_localization": "temporal_localization_questions.json",
}

SYSTEM_PROMPT = "You are an expert traffic-video analyst. Answer the question about the video precisely."


def video_path_for(dataset, split, video_id, variant):
    if dataset == "tar":
        # video_id e.g. "Accident-Bench/.../000001.mp4" (train) or "tar_test/xxx.mp4" (test)
        return os.path.join(TRACK3, variant, video_id)
    if dataset == "psi":
        # video_id e.g. "PSI/ambiguous/video_0001_track_0.mp4" ; "PSI/" -> "{split}/videos/"
        if not video_id.startswith("PSI/"):
            raise ValueError(f"PSI video_id without 'PSI/' prefix: {video_id!r}")
        return os.path.join(PSI, split, "videos", video_id[len("PSI/"):])
    raise ValueError(f"unknown dataset {dataset!r}")


def resolve_video(dataset, split, video_id, variant, on_missing="error"):
    """Map a tao-vl-reason video_id to an absolute mp4 path.

    on_missing='error' -> raise (default; required for test). 'skip' -> return None so the
    caller can drop the item (used for training, where a few source videos are undownloaded).
    """
    path = video_path_for(dataset, split, video_id, variant)
    if not os.path.exists(path):
        if on_missing == "skip":
            return None
        raise FileNotFoundError(f"video not found: {path} (video_id={video_id!r})")
    return path


def stable_index(dataset, task, video_id, i):
    """Deterministic 16-hex item_index for train-derived val items (train JSONs lack item_index)."""
    h = hashlib.sha1(f"{dataset}|{task}|{video_id}|{i}".encode()).hexdigest()
    return h[:16]


def gt_answer_for_scoring(item, task):
    """Normalize an answer to the format the OFFICIAL evaluate.py GT parsers expect.

    The official `_gt_letter` requires closed-MCQ GT in 'X)' form, but TAR train
    answers are bare letters ('B'). The private test GT uses 'X) ...'. We mirror that
    so local val scoring matches the leaderboard scorer. Other tasks pass through.
    """
    answer = item["answer"]
    if task == "mcq":
        s = str(answer).strip()
        if len(s) == 1 and s.isalpha():
            return f"{s.upper()})"
    return answer


def make_target(item, task, target_mode):
    answer = item["answer"]
    if not str(answer).strip():
        raise ValueError(f"empty answer for task={task}")
    if target_mode == "answer":
        return answer
    if target_mode == "think_answer":
        reasoning = item.get("reasoning", "")
        if reasoning and str(reasoning).strip():
            return f"<think>\n{reasoning.strip()}\n</think>\n\n{answer}"
        return answer
    raise ValueError(f"unknown target_mode {target_mode!r}")


def sft_row(video_path, question, target):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"<video>\n{question}"},
            {"role": "assistant", "content": target},
        ],
        "videos": [video_path],
    }


def infer_row(video_path, question, item_index, task_type):
    """ms-swift inference row: user-only messages + extra keys preserved in `swift infer` output."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"<video>\n{question}"},
        ],
        "videos": [video_path],
        "item_index": item_index,
        "task_type": task_type,
    }


def build_sft(dataset, target_mode, variant, val_frac, out_dir, tasks, seed, limit=0, on_missing="error"):
    os.makedirs(out_dir, exist_ok=True)
    task_files = TAR_TASKS if dataset == "tar" else PSI_TASKS
    ann_dir = os.path.join(TRACK3, "annotations", "train") if dataset == "tar" \
        else os.path.join(PSI, "train")
    if tasks == ["all"]:
        tasks = list(task_files.keys())

    # Group items by video_id across all tasks, so val split has no video leakage.
    all_items = []  # (task, i, item)
    vid_to_items = defaultdict(list)
    for task in tasks:
        if task not in task_files:
            raise ValueError(f"task {task!r} not in {dataset} task set {list(task_files)}")
        doc = json.load(open(os.path.join(ann_dir, task_files[task])))
        items = doc["items"][:limit] if limit else doc["items"]
        for i, item in enumerate(items):
            all_items.append((task, i, item))
            vid_to_items[item["video_id"]].append(len(all_items) - 1)

    vids = sorted(vid_to_items.keys())
    rng = random.Random(seed)
    rng.shuffle(vids)
    n_val = int(len(vids) * val_frac)
    val_vids = set(vids[:n_val])

    train_rows, val_rows, val_gt_items = [], [], []
    n_skip_video = 0
    for idx, (task, i, item) in enumerate(all_items):
        video_id = item["video_id"]
        video_path = resolve_video(dataset, "train", video_id, variant, on_missing)
        if video_path is None:
            n_skip_video += 1
            continue
        question = item["question"]
        target = make_target(item, task, target_mode)
        if video_id in val_vids:
            iidx = stable_index(dataset, task, video_id, i)
            gt_answer = gt_answer_for_scoring(item, task)
            val_rows.append({"item_index": iidx, "task_type": task,
                             "video": video_path, "question": question, "answer": gt_answer})
            val_gt_items.append({"item_index": iidx, "task_type": task,
                                 "video_id": video_id, "question": question, "answer": gt_answer})
        else:
            train_rows.append(sft_row(video_path, question, target))

    with open(os.path.join(out_dir, "train.jsonl"), "w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "val.jsonl"), "w") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")
    # ms-swift inference-format val (user-only messages, carries item_index/task_type)
    with open(os.path.join(out_dir, "val_infer.jsonl"), "w") as f:
        for r in val_rows:
            f.write(json.dumps(infer_row(r["video"], r["question"], r["item_index"], r["task_type"])) + "\n")
    val_gt = {"format": "tao-vl-reason-v1.0",
              "metadata": {"type": "annotation", "task": "mixed", "answers_redacted": False},
              "media_root": None, "items": val_gt_items}
    json.dump(val_gt, open(os.path.join(out_dir, "val_gt.json"), "w"), indent=2)
    print(f"[{dataset}] train_rows={len(train_rows)} val_rows={len(val_rows)} "
          f"(val_vids={len(val_vids)}/{len(vids)}) skipped_missing_video={n_skip_video} "
          f"tasks={tasks} target_mode={target_mode}")


def build_test(dataset, variant, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    if dataset == "tar":
        doc = json.load(open(os.path.join(TRACK3, "annotations_test", "test", "test.json")))
        for item in doc["items"]:
            video_path = resolve_video("tar", "test", item["video_id"], variant)
            rows.append({"item_index": item["item_index"], "task_type": item["task_type"],
                         "video": video_path, "question": item["question"]})
    elif dataset == "psi":
        for task, fn in PSI_TEST_TASKS.items():
            doc = json.load(open(os.path.join(PSI, "test_public", fn)))
            for item in doc["items"]:
                video_path = resolve_video("psi", "test_public", item["video_id"], variant)
                rows.append({"item_index": item["item_index"], "task_type": item["task_type"],
                             "video": video_path, "question": item["question"]})
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    with open(os.path.join(out_dir, "test.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "test_infer.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(infer_row(r["video"], r["question"], r["item_index"], r["task_type"])) + "\n")
    print(f"[{dataset}] test_rows={len(rows)} -> {out_dir}/test.jsonl (+test_infer.jsonl)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["tar", "psi"])
    p.add_argument("--mode", required=True, choices=["sft", "test"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--target_mode", choices=["answer", "think_answer"], default=None,
                   help="required for --mode sft")
    p.add_argument("--variant", default="videos",
                   help="tar video subdir: videos | videos_numpro_train (train) | "
                        "videos_numpro | videos_timecoded (test). psi ignores this.")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--tasks", nargs="+", default=["all"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="debug: cap items per task (0=all)")
    p.add_argument("--on_missing", choices=["error", "skip"], default="error",
                   help="sft only: skip (and count) items whose video is not downloaded")
    args = p.parse_args()

    if args.mode == "sft":
        if args.target_mode is None:
            raise ValueError("--target_mode is required for --mode sft (no default)")
        build_sft(args.dataset, args.target_mode, args.variant, args.val_frac,
                  args.out_dir, args.tasks, args.seed, args.limit, args.on_missing)
    else:
        build_test(args.dataset, args.variant, args.out_dir)


if __name__ == "__main__":
    main()
