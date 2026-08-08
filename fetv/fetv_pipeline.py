#!/usr/bin/env python3
"""FETV (Track 7) zero-shot pipeline: build ms-swift infer manifest + parse to submission JSON.

See fetv/README.md for the full pipeline.

No public labels (only 2 README-labeled clips). Strategy (from roadmap):
  - Single constrained-JSON prompt with exact valid-value enumerations + 2 README few-shot examples.
  - Model reads the burned-in datetime overlay (Qwen-VL OCR) for answer_time; date hard-set to
    2018-07-17 (verified constant across all 9 cameras).
  - Post-process: snap categoricals to valid enums; per-camera consensus for intersection_type &
    weather (constant per fixed camera); template the description in README phrasing.

Usage:
  python fetv_pipeline.py build_manifest --out data/fetv/test_infer.jsonl
  # (run swift infer -> result.jsonl)
  python fetv_pipeline.py build_submission --infer_result <res.jsonl> --manifest data/fetv/test_infer.jsonl \
      --out_json outputs/fetv/submission.json
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

CLIPS_DIR = os.environ.get("AICITY_FETV_CLIPS", "./data/fetv/FETV_public_clips")
HARD_DATE = "2018-07-17"

ENUMS = {
    "answer_violation_type": ["wrong_way", "jaywalking", "red_light", "uturn", "lane_use_control", "lane_discipline", "no_violation"],
    "answer_violator_type": ["car", "motorcycle", "pedestrian", "bus", "truck", "na"],
    "answer_color": ["dark", "light", "red", "green", "yellow", "blue", "mixed", "na"],
    "answer_initial_position": ["Top-Left", "Top-Center", "Top-Right", "Middle-Left", "Middle-Center", "Middle-Right", "Bottom-Left", "Bottom-Center", "Bottom-Right", "na"],
    "answer_final_position": ["Top-Left", "Top-Center", "Top-Right", "Middle-Left", "Middle-Center", "Middle-Right", "Bottom-Left", "Bottom-Center", "Bottom-Right", "na"],
    "answer_initial_lane": ["1", "2", "3", "4", "na"],
    "answer_final_lane": ["1", "2", "3", "4", "na"],
    "answer_intersection_type": ["T-intersection", "four-way intersection"],
    "answer_weather": ["clear", "rainy", "cloudy"],
    "answer_light": ["daylight", "night"],
}
ALL_FIELDS = ["answer_date", "answer_time"] + list(ENUMS) + ["answer_description"]
# safe defaults = dominant class (from the test-subset class stats / common sense)
DEFAULTS = {
    "answer_violation_type": "no_violation", "answer_violator_type": "na", "answer_color": "na",
    "answer_initial_position": "Middle-Center", "answer_final_position": "Middle-Center",
    "answer_initial_lane": "na", "answer_final_lane": "na",
    "answer_intersection_type": "four-way intersection", "answer_weather": "clear", "answer_light": "daylight",
}

EX1 = {"clip_name": "001_001.mp4", "answer_date": "2018-07-17", "answer_time": "06:04:50",
       "answer_violation_type": "jaywalking", "answer_violator_type": "pedestrian", "answer_color": "mixed",
       "answer_initial_position": "Bottom-Right", "answer_final_position": "Middle-Right",
       "answer_initial_lane": "na", "answer_final_lane": "na", "answer_intersection_type": "T-intersection",
       "answer_weather": "clear", "answer_light": "daylight",
       "answer_description": "On 2018-07-17 at 06:04:50, a pedestrian wearing mixed-colored clothing crosses the roadway outside a marked crosswalk at a T-intersection."}
EX2 = {"clip_name": "002_014.mp4", "answer_date": "2018-07-17", "answer_time": "17:06:47",
       "answer_violation_type": "wrong_way", "answer_violator_type": "motorcycle", "answer_color": "red",
       "answer_initial_position": "Top-Right", "answer_final_position": "Middle-Left",
       "answer_initial_lane": "1", "answer_final_lane": "2", "answer_intersection_type": "T-intersection",
       "answer_weather": "clear", "answer_light": "daylight",
       "answer_description": "On 2018-07-17 at 17:06:47, a red motorcycle travels against the legal direction of traffic at a T-intersection."}

SYSTEM = "You are an expert traffic-violation analyst for fisheye intersection surveillance cameras."

def _enum_block():
    lines = ["- answer_time: the exact timestamp shown in the corner overlay, format HH:MM:SS (read it from the overlay)."]
    for f, vals in ENUMS.items():
        lines.append(f"- {f}: one of [{', '.join(vals)}]")
    lines.append("- answer_description: one concise third-person sentence using ONLY visible evidence, in the style 'On <date> at <time>, a <color> <violator> <action> at a <intersection_type>.'")
    return "\n".join(lines)

PROMPT = (
    "Analyze this fisheye traffic intersection clip and report the traffic-violation attributes.\n"
    "Return ONLY a JSON object with EXACTLY these keys, choosing values ONLY from the allowed sets:\n"
    + _enum_block() +
    "\n\nUse 'na' for violator_type/color/positions/lanes when there is no violator (e.g. no_violation clips).\n"
    "Two reference examples (different clips):\n"
    + json.dumps({k: EX1[k] for k in ALL_FIELDS}) + "\n"
    + json.dumps({k: EX2[k] for k in ALL_FIELDS}) + "\n\n"
    "Now output ONLY the JSON object for THIS video."
)


def build_manifest(out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    clips = sorted(f for f in os.listdir(CLIPS_DIR) if f.endswith(".mp4"))
    with open(out, "w") as fh:
        for clip in clips:
            row = {"messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": f"<video>\n{PROMPT}"}],
                   "videos": [os.path.join(CLIPS_DIR, clip)],
                   "clip_name": clip}
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {out}: {len(clips)} clips")


def _user_content(messages):
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    raise ValueError("no user msg")


def _parse_json(text):
    s = str(text)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL) or re.search(r"(\{.*\})", s, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}


def _snap(field, val):
    """Snap a model value to the nearest valid enum (case-insensitive); default if unmatched."""
    vals = ENUMS[field]
    s = str(val).strip()
    low = {v.lower(): v for v in vals}
    if s.lower() in low:
        return low[s.lower()]
    # substring / token match
    for v in vals:
        if v.lower() in s.lower() or s.lower() in v.lower():
            return v
    return DEFAULTS[field]


def _norm_time(val):
    m = re.search(r"(\d{1,2}):(\d{2}):(\d{2})", str(val))
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 0 <= h <= 23 and 0 <= mi <= 59 and 0 <= se <= 59:
            return f"{h:02d}:{mi:02d}:{se:02d}"
    return "12:00:00"


def build_submission(infer_result, manifest, out_json):
    key2clip = {}
    for l in open(manifest):
        if not l.strip():
            continue
        r = json.loads(l)
        key2clip[(r["videos"][0], _user_content(r["messages"]))] = r["clip_name"]

    raw = {}
    for l in open(infer_result):
        if not l.strip():
            continue
        r = json.loads(l)
        clip = key2clip[(r["videos"][0], _user_content(r["messages"]))]
        raw[clip] = _parse_json(r["response"])

    # first pass: per-clip fields
    recs = {}
    cam_votes = defaultdict(lambda: defaultdict(Counter))  # cam -> field -> Counter
    for clip, obj in raw.items():
        cam = clip.split("_")[0]
        rec = {"clip_name": clip, "answer_date": HARD_DATE, "answer_time": _norm_time(obj.get("answer_time", ""))}
        for f in ENUMS:
            rec[f] = _snap(f, obj.get(f, DEFAULTS[f]))
        rec["answer_description"] = str(obj.get("answer_description", "")).strip()
        recs[clip] = rec
        # per-camera-constant fields: intersection_type, weather (fixed scene per camera)
        cam_votes[cam]["answer_intersection_type"][rec["answer_intersection_type"]] += 1
        cam_votes[cam]["answer_weather"][rec["answer_weather"]] += 1

    # second pass: enforce per-camera consensus for scene-constant fields
    for clip, rec in recs.items():
        cam = clip.split("_")[0]
        for f in ("answer_intersection_type", "answer_weather"):
            rec[f] = cam_votes[cam][f].most_common(1)[0][0]
        # template description if model gave none/too-short
        if len(rec["answer_description"]) < 15:
            viol = rec["answer_violation_type"].replace("_", " ")
            actor = rec["answer_violator_type"]
            color = rec["answer_color"]
            it = rec["answer_intersection_type"]
            actor_str = "no target road user" if actor == "na" else f"a {color if color!='na' else ''} {actor}".strip()
            rec["answer_description"] = (f"On {rec['answer_date']} at {rec['answer_time']}, {actor_str} "
                                         f"is involved in a {viol} event at a {it}.")

    submission = [recs[c] for c in sorted(recs)]
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(submission, open(out_json, "w"), indent=1)
    print(f"wrote {out_json}: {len(submission)} clips")
    print("violation_type dist:", Counter(r["answer_violation_type"] for r in submission))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build_manifest"); a.add_argument("--out", required=True)
    b = sub.add_parser("build_submission")
    b.add_argument("--infer_result", required=True); b.add_argument("--manifest", required=True)
    b.add_argument("--out_json", required=True)
    args = ap.parse_args()
    if args.cmd == "build_manifest":
        build_manifest(args.out)
    else:
        build_submission(args.infer_result, args.manifest, args.out_json)


if __name__ == "__main__":
    main()
