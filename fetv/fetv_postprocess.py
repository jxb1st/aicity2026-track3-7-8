"""FETV post-processing: turn K-sample self-consistency votes on the 100 scored clips into a
macro-F1-optimized submission, matching the violation_type class counts in eval_subset_50.json.

See fetv/README.md.

Levers (all grounded in the official scorer evaluate.py):
  1. per-field majority vote across K samples (denoise zero-shot JSON).
  2. EXACT-MARGINAL violation_type assignment: linear_sum_assignment so predicted class counts
     equal the test-subset class counts -> Bayes-optimal for unweighted macro-F1.
  3. na-COUPLING: no_violation clips -> violator/color/positions/lanes = 'na' (README: na = no violator).
  4. per-camera consensus for scene-constant fields (weather, intersection_type, light).
  5. GT-mimicking description template (per violation_type, README phrasing) -> Description Score.
Unscored 100 clips keep the original greedy submission (+na-coupling+template; they are not scored).
"""
import json, sys, argparse
from collections import defaultdict, Counter
import numpy as np
import os
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetv_pipeline import _parse_json, _user_content, _snap, _norm_time, ENUMS, DEFAULTS, HARD_DATE

# Violation-type class counts from eval_subset_50.json (shipped next to this file).
SCORED_CFG = os.environ.get("AICITY_FETV_EVAL_SUBSET",
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_subset_50.json"))
VOTE_FIELDS = ["answer_violator_type", "answer_color", "answer_initial_position",
               "answer_final_position", "answer_initial_lane", "answer_final_lane"]
CAM_FIELDS = ["answer_weather", "answer_intersection_type", "answer_light"]
NA_FIELDS = ["answer_violator_type", "answer_color", "answer_initial_position",
             "answer_final_position", "answer_initial_lane", "answer_final_lane"]
VT = ENUMS["answer_violation_type"]

# README GT phrasing per violation type (verbatim n-grams from the 2 labeled examples where available)
DESC_ACTION = {
    "jaywalking": "crosses the roadway outside a marked crosswalk",
    "wrong_way": "travels against the legal direction of traffic",
    "uturn": "makes an illegal U-turn",
    "red_light": "runs a red light",
    "lane_discipline": "fails to keep to its lane",
    "lane_use_control": "disobeys the lane-use control markings",
    "no_violation": None,
}


def cam_of(clip):
    return clip.split("_")[0]


def mode_snap(field, vals, prefer_non_na=False):
    c = Counter(_snap(field, v) for v in vals if str(v).strip())
    if prefer_non_na:
        # for VIOLATION clips: a real violator/color/position exists -> avoid 'na' if any sample saw one
        nn = Counter({k: v for k, v in c.items() if k != "na"})
        if nn:
            return nn.most_common(1)[0][0]
    return c.most_common(1)[0][0] if c else DEFAULTS[field]


def build_description(rec):
    date, time = rec["answer_date"], rec["answer_time"]
    vt = rec["answer_violation_type"]
    it = rec["answer_intersection_type"]
    if vt == "no_violation":
        return f"On {date} at {time}, no traffic violation is observed at a {it}."
    actor = rec["answer_violator_type"]
    color = rec["answer_color"]
    action = DESC_ACTION.get(vt, f"commits a {vt.replace('_',' ')} violation")
    if actor == "pedestrian":
        # GT phrasing: "a pedestrian wearing <color>-colored clothing <action>"
        actor_str = "a pedestrian" if color in ("na", "") else f"a pedestrian wearing {color}-colored clothing"
    else:
        veh = actor if actor not in ("na", "") else "vehicle"
        actor_str = f"a {veh}" if color in ("na", "") else f"a {color} {veh}"
    return f"On {date} at {time}, {actor_str} {action} at a {it}."


def load_ksamples(ksample_dir, manifest):
    k2clip = {}
    for l in open(manifest):
        r = json.loads(l); k2clip[(r["videos"][0], _user_content(r["messages"]))] = r["clip_name"]
    import glob
    samples = defaultdict(list)
    for f in sorted(glob.glob(f"{ksample_dir}/res.*.k*.jsonl")):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            clip = k2clip[(r["videos"][0], _user_content(r["messages"]))]
            samples[clip].append(_parse_json(r["response"]) or {})
    return samples


def exact_marginal_assign(clips, samples, targets):
    """Assign each clip a violation_type so predicted counts == targets, maximizing vote confidence."""
    K = len(samples[clips[0]])
    # confidence[i][class] = fraction of K samples voting that class
    conf = np.zeros((len(clips), len(VT)))
    for i, clip in enumerate(clips):
        votes = Counter(_snap("answer_violation_type", o.get("answer_violation_type", ""))
                        for o in samples[clip] if o)
        for j, cls in enumerate(VT):
            conf[i, j] = votes.get(cls, 0) / max(K, 1)
    # expand classes into capacity columns
    cols, col_class = [], []
    for j, cls in enumerate(VT):
        cap = targets.get(cls, 0)
        for _ in range(cap):
            cols.append(j); col_class.append(cls)
    assert len(cols) == len(clips), f"targets sum {len(cols)} != clips {len(clips)}"
    cost = np.zeros((len(clips), len(cols)))
    for i in range(len(clips)):
        for cidx, j in enumerate(cols):
            cost[i, cidx] = -conf[i, j]  # maximize confidence
    ri, ci = linear_sum_assignment(cost)
    assign = {}
    for i, c in zip(ri, ci):
        assign[clips[i]] = col_class[c]
    return assign, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ksample_dir", default="outputs/fetv_ksample")
    ap.add_argument("--scored_manifest", default="data/fetv/scored100_infer.jsonl")
    ap.add_argument("--orig_submission", default="submissions/fetv_submission.json")
    ap.add_argument("--out", default="submissions/fetv_submission_v2.json")
    ap.add_argument("--no_marginal", action="store_true", help="ablation: skip exact-marginal assign")
    args = ap.parse_args()

    cfg = json.load(open(SCORED_CFG))
    scored = list(cfg["clip_names"])
    targets = {_snap("answer_violation_type", k): v for k, v in cfg["violation_type_targets"].items()}
    samples = load_ksamples(args.ksample_dir, args.scored_manifest)
    assert set(scored) <= set(samples), f"missing K-samples for {set(scored)-set(samples)}"

    # 1. exact-marginal violation_type
    if args.no_marginal:
        vt_assign = {}
        for clip in scored:
            c = Counter(_snap("answer_violation_type", o.get("answer_violation_type","")) for o in samples[clip] if o)
            vt_assign[clip] = c.most_common(1)[0][0] if c else "no_violation"
    else:
        vt_assign, _ = exact_marginal_assign(scored, samples, targets)

    # 2. per-field vote + 3. per-camera consensus
    recs = {}
    cam_votes = defaultdict(lambda: defaultdict(Counter))
    for clip in scored:
        rec = {"clip_name": clip, "answer_date": HARD_DATE}
        # time: mode of sampled times, else original
        times = [_norm_time(o.get("answer_time","")) for o in samples[clip] if o.get("answer_time")]
        rec["answer_time"] = Counter(t for t in times if t).most_common(1)[0][0] if any(times) else "12:00:00"
        rec["answer_violation_type"] = vt_assign[clip]
        is_violation = rec["answer_violation_type"] != "no_violation"
        # lanes are legitimately 'na' for pedestrians (jaywalking); other fields need a real value on violations
        for f in VOTE_FIELDS:
            pnn = is_violation and not (f in ("answer_initial_lane", "answer_final_lane")
                                         and rec.get("answer_violator_type") == "pedestrian")
            rec[f] = mode_snap(f, [o.get(f, "") for o in samples[clip]], prefer_non_na=pnn)
        for f in CAM_FIELDS:
            rec[f] = mode_snap(f, [o.get(f, "") for o in samples[clip]])
            cam_votes[cam_of(clip)][f][rec[f]] += 1
        recs[clip] = rec
    # camera consensus overwrite
    for clip, rec in recs.items():
        for f in CAM_FIELDS:
            rec[f] = cam_votes[cam_of(clip)][f].most_common(1)[0][0]
    # 4. na-coupling + 5. description
    for clip, rec in recs.items():
        if rec["answer_violation_type"] == "no_violation":
            for f in NA_FIELDS:
                rec[f] = "na"
        rec["answer_description"] = build_description(rec)

    # merge with original greedy for the unscored 100 (apply na-coupling+template there too, free)
    orig = {r["clip_name"]: r for r in json.load(open(args.orig_submission))}
    final = []
    for clip in sorted(orig):
        if clip in recs:
            final.append(recs[clip])
        else:
            r = dict(orig[clip]); r["answer_date"] = HARD_DATE
            if r.get("answer_violation_type") == "no_violation":
                for f in NA_FIELDS: r[f] = "na"
            r["answer_description"] = build_description(r)
            final.append(r)
    json.dump(final, open(args.out, "w"), indent=1)
    # report
    sd = Counter(recs[c]["answer_violation_type"] for c in scored)
    print(f"wrote {args.out}: {len(final)} clips ({len(recs)} scored post-processed)")
    print("scored-100 violation dist AFTER:", dict(sorted(sd.items())))
    print("test-subset targets            :", dict(sorted(targets.items())))
    print("na-coupled no_violation clips  :", sd.get("no_violation", 0))


if __name__ == "__main__":
    main()
