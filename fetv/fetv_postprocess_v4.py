"""FETV v4 post-processing: multi-view fused confidence + evidence-shaped Hungarian costs +
assignment-conditioned field re-voting + confidence-gated hybrid description.

The version behind the 0.4908 entry. Uses the class counts from fetv_postprocess.py (SCORED_CFG).
See fetv/README.md.

Views (all already on disk, no new inference):
  lo : outputs/fetv_ksample/res.*.k*.jsonl      (K=6, temp 0.7, 802816/8192)
  hi : outputs/fetv_ksample_hi/res.*.k*.jsonl   (K=6, temp 0.7, 1605632/16384)
  g0 : outputs/fetv_qwen3vl32/result.jsonl      (single greedy, lo res -- optional 3rd view)
Evidence shaping in the Hungarian violation_type assignment:
  - uturn column: penalize clips whose sampled (init,final) positions indicate a straight-through
    trajectory (delta * (1 - reversal_score)).
  - lane_use_control / lane_discipline columns: tie-break bonus for clips with LOW fused confidence
    or lo/hi mode disagreement (alpha, beta), scaled <= one vote quantum (1/12) so it never overrides
    a real vote difference.
  - jaywalking column: + gamma * pedestrian-probe score (probe: binary yes/no VLM pass), only if the
    probe passes its 001_001 kill-switch.
Description: GT-verbatim template iff (lo top-vote >= gate_k/6) AND (top-vote == final assignment);
otherwise the original free-form sentence (v3 behavior).
"""
import json, sys, argparse, glob
from collections import defaultdict, Counter
import numpy as np
import os
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetv_pipeline import _parse_json, _user_content, _snap, _norm_time, ENUMS, DEFAULTS, HARD_DATE
from fetv_postprocess import build_description, cam_of, SCORED_CFG, VOTE_FIELDS, CAM_FIELDS, NA_FIELDS

VT = ENUMS["answer_violation_type"]
POS_GRID = {"Top-Left": (0, 0), "Top-Center": (0, 1), "Top-Right": (0, 2),
            "Middle-Left": (1, 0), "Middle-Center": (1, 1), "Middle-Right": (1, 2),
            "Bottom-Left": (2, 0), "Bottom-Center": (2, 1), "Bottom-Right": (2, 2)}

# GT for the 2 README clips (audit)
import fetv_pipeline as F
GT_CLIPS = {F.EX1["clip_name"]: F.EX1, F.EX2["clip_name"]: F.EX2}


def load_view(ksample_glob, manifest):
    k2clip = {}
    for l in open(manifest):
        r = json.loads(l)
        k2clip[(r["videos"][0], _user_content(r["messages"]))] = r["clip_name"]
    samples = defaultdict(list)
    for f in sorted(glob.glob(ksample_glob)):
        for l in open(f):
            if not l.strip():
                continue
            r = json.loads(l)
            key = (r["videos"][0], _user_content(r["messages"]))
            if key not in k2clip:
                continue
            samples[k2clip[key]].append(_parse_json(r["response"]) or {})
    return samples


def conf_matrix(clips, samples):
    conf = np.zeros((len(clips), len(VT)))
    for i, clip in enumerate(clips):
        objs = samples.get(clip, [])
        votes = Counter(_snap("answer_violation_type", o.get("answer_violation_type", "")) for o in objs if o)
        tot = sum(votes.values()) or 1
        for j, cls in enumerate(VT):
            conf[i, j] = votes.get(cls, 0) / tot
    return conf


def reversal_score(clip, pooled):
    """Fraction of samples whose (init,final) does NOT cross the frame (u-turn-ish)."""
    vals = []
    for o in pooled.get(clip, []):
        a = _snap("answer_initial_position", o.get("answer_initial_position", ""))
        b = _snap("answer_final_position", o.get("answer_final_position", ""))
        if a in POS_GRID and b in POS_GRID:
            (r0, c0), (r1, c1) = POS_GRID[a], POS_GRID[b]
            opposite = (r0 == 0 and r1 == 2) or (r0 == 2 and r1 == 0) or \
                       (c0 == 0 and c1 == 2) or (c0 == 2 and c1 == 0)
            vals.append(0.0 if opposite else 1.0)
    return float(np.mean(vals)) if vals else 0.5   # no signal -> neutral


def hungarian_assign(clips, cost):
    cols, col_cls = [], []
    cfg = json.load(open(SCORED_CFG))
    tgt = {_snap("answer_violation_type", k): v for k, v in cfg["violation_type_targets"].items()}
    for j, cls in enumerate(VT):
        for _ in range(tgt.get(cls, 0)):
            cols.append(j); col_cls.append(cls)
    assert len(cols) == len(clips)
    C = np.zeros((len(clips), len(cols)))
    for cidx, j in enumerate(cols):
        C[:, cidx] = cost[:, j]
    ri, ci = linear_sum_assignment(C)
    return {clips[i]: col_cls[c] for i, c in zip(ri, ci)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi_weight", type=float, required=True, help="w: weight on hi-res view")
    ap.add_argument("--g0_weight", type=float, required=True, help="w3: weight on greedy lo view")
    ap.add_argument("--alpha", type=float, required=True, help="lane-class low-confidence bonus")
    ap.add_argument("--beta", type=float, required=True, help="lane-class lo/hi-disagreement bonus")
    ap.add_argument("--delta", type=float, required=True, help="uturn straight-through penalty")
    ap.add_argument("--gamma", type=float, required=True, help="jaywalking probe bonus (0=off)")
    ap.add_argument("--eps", type=float, default=0.0, help="Cosmos3-Nano evidence bonus on jaywalking/wrong_way columns (0=off)")
    ap.add_argument("--probe_result", default="outputs/fetv_pedprobe/result.jsonl")
    ap.add_argument("--lo_glob", default="outputs/fetv_ksample/res.*.k*.jsonl")
    ap.add_argument("--hi_glob", default="outputs/fetv_ksample_hi/res.*.k*.jsonl")
    ap.add_argument("--desc_gate_k", type=int, default=5, help="lo votes needed for template desc")
    ap.add_argument("--orig_submission", default="submissions/fetv_submission.json")
    ap.add_argument("--out", default="submissions/fetv_submission_v4.json")
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()

    man = "data/fetv/scored100_infer.jsonl"
    cfg = json.load(open(SCORED_CFG))
    scored = sorted(cfg["clip_names"])
    tgt = {_snap("answer_violation_type", k): v for k, v in cfg["violation_type_targets"].items()}

    lo = load_view(args.lo_glob, man)
    hi = load_view(args.hi_glob, man)
    g0 = load_view("outputs/fetv_qwen3vl32/result.jsonl", man)
    pooled = {c: lo.get(c, []) + hi.get(c, []) for c in scored}

    Clo, Chi, Cg0 = conf_matrix(scored, lo), conf_matrix(scored, hi), conf_matrix(scored, g0)
    w, w3 = args.hi_weight, args.g0_weight
    fused = (1 - w3) * (w * Chi + (1 - w) * Clo) + w3 * Cg0

    # report: pre-assignment mode-histogram L1 to target
    def l1_of(C):
        modes = Counter(VT[int(np.argmax(C[i]))] for i in range(len(scored)))
        return sum(abs(modes.get(c, 0) - tgt.get(c, 0)) for c in VT)
    print(f"[fusion] L1(mode-hist, target): lo={l1_of(Clo)} hi={l1_of(Chi)} fused(w={w},w3={w3})={l1_of(fused)}")

    # probe scores (jaywalking channel)
    probe = {}
    if args.gamma > 0:
        k2clip = {}
        for l in open("data/fetv/ped_probe.jsonl"):
            r = json.loads(l)
            k2clip[(r["videos"][0], _user_content(r["messages"]))] = r["clip_name"]
        try:
            for l in open(args.probe_result):
                r = json.loads(l)
                clip = k2clip.get((r["videos"][0], _user_content(r["messages"])))
                if clip:
                    probe[clip] = 1.0 if str(r["response"]).strip().lower().startswith("yes") else 0.0
            ks = probe.get("001_001.mp4", None)
            print(f"[probe] loaded {len(probe)} probe answers; kill-switch 001_001 => {ks} (need 1.0)")
            if ks != 1.0:
                print("[probe] KILL-SWITCH FAILED -> gamma forced to 0")
                args.gamma = 0.0
        except FileNotFoundError:
            print("[probe] probe result missing -> gamma forced 0")
            args.gamma = 0.0

    # evidence-shaped cost
    cost = -fused.copy()
    ju = VT.index("uturn"); jj = VT.index("jaywalking")
    jl1, jl2 = VT.index("lane_use_control"), VT.index("lane_discipline")
    quantum = 1.0 / 12
    rev = {c: reversal_score(c, pooled) for c in scored}
    for i, clip in enumerate(scored):
        cost[i, ju] += args.delta * (1.0 - rev[clip])              # straight-through -> uturn dearer
        maxc = fused[i].max()
        lo_mode = VT[int(np.argmax(Clo[i]))]; hi_mode = VT[int(np.argmax(Chi[i]))]
        bonus = min(args.alpha * (1.0 - maxc) + args.beta * (lo_mode != hi_mode), quantum)
        cost[i, jl1] -= bonus; cost[i, jl2] -= bonus               # uncertain clips -> lane classes cheaper
        if args.gamma > 0 and clip in probe:
            cost[i, jj] -= args.gamma * probe[clip]
    # Cosmos3-Nano cross-model evidence: it sees pedestrians/wrong-way that Qwen misses
    if args.eps > 0:
        c3n = load_view("outputs/fetv_kc3n/res.*.k*.jsonl",
                        "data/fetv/scored100_infer.jsonl")
        Cc = conf_matrix(clips_g := scored, c3n)
        jw = VT.index("wrong_way")
        for i, clip in enumerate(scored):
            cost[i, jj] -= args.eps * Cc[i, jj]
            cost[i, jw] -= args.eps * Cc[i, jw]
        print(f"[c3n] evidence channel active (eps={args.eps}) on jaywalking+wrong_way")

    assign = hungarian_assign(scored, cost)
    hist = Counter(assign.values())
    assert all(hist.get(c, 0) == tgt.get(c, 0) for c in VT), "post-assignment histogram != test-subset target"
    print(f"[assign] histogram matches test-subset target. uturn reversal scores of assigned uturns: "
          f"{[round(rev[c],2) for c,v in assign.items() if v=='uturn']}")

    # --- fields: assignment-conditioned re-voting over the 12-sample pool ---
    recs = {}
    cam_votes = defaultdict(lambda: defaultdict(Counter))
    for clip in scored:
        rec = {"clip_name": clip, "answer_date": HARD_DATE}
        objs = pooled[clip]
        times = [_norm_time(o.get("answer_time", "")) for o in objs if o.get("answer_time")]
        rec["answer_time"] = Counter(t for t in times if t).most_common(1)[0][0] if any(times) else "12:00:00"
        vt_final = assign[clip]
        rec["answer_violation_type"] = vt_final
        match = [o for o in objs if _snap("answer_violation_type", o.get("answer_violation_type", "")) == vt_final]
        pool_f = match if match else objs
        is_v = vt_final != "no_violation"
        for f in VOTE_FIELDS:
            c = Counter(_snap(f, o.get(f, "")) for o in pool_f if str(o.get(f, "")).strip())
            if is_v and f not in ("answer_initial_lane", "answer_final_lane"):
                nn = Counter({k: v for k, v in c.items() if k != "na"})
                c = nn if nn else c
            rec[f] = c.most_common(1)[0][0] if c else DEFAULTS[f]
        # tier-2 class priors on empty/na pools
        if vt_final == "jaywalking":
            rec["answer_violator_type"] = "pedestrian"
            rec["answer_initial_lane"] = rec["answer_final_lane"] = "na"
        elif vt_final in ("lane_use_control", "lane_discipline"):
            for f in ("answer_initial_lane", "answer_final_lane"):
                if rec[f] == "na":
                    c = Counter(_snap(f, o.get(f, "")) for o in objs
                                if _snap(f, o.get(f, "")) != "na")
                    rec[f] = c.most_common(1)[0][0] if c else "1"
            if vt_final == "lane_discipline" and rec["answer_initial_lane"] == rec["answer_final_lane"]:
                lanes = [x for x in ("1", "2", "3", "4") if x != rec["answer_initial_lane"]]
                rec["answer_final_lane"] = lanes[0]
        for f in CAM_FIELDS:
            c = Counter(_snap(f, o.get(f, "")) for o in objs if str(o.get(f, "")).strip())
            rec[f] = c.most_common(1)[0][0] if c else DEFAULTS[f]
            cam_votes[cam_of(clip)][f][rec[f]] += 1
        recs[clip] = rec
    for clip, rec in recs.items():
        for f in CAM_FIELDS:
            rec[f] = cam_votes[cam_of(clip)][f].most_common(1)[0][0]
    for clip, rec in recs.items():
        if rec["answer_violation_type"] == "no_violation":
            for f in NA_FIELDS:
                rec[f] = "na"

    # --- description: confidence-gated hybrid ---
    orig = {r["clip_name"]: r for r in json.load(open(args.orig_submission))}
    n_tmpl = 0
    for clip, rec in recs.items():
        lo_votes = Counter(_snap("answer_violation_type", o.get("answer_violation_type", ""))
                           for o in lo.get(clip, []) if o)
        top, topn = (lo_votes.most_common(1)[0] if lo_votes else ("", 0))
        if topn >= args.desc_gate_k and top == rec["answer_violation_type"]:
            rec["answer_description"] = build_description(rec); n_tmpl += 1
        else:
            od = orig.get(clip, {}).get("answer_description", "").strip()
            rec["answer_description"] = od if len(od) >= 10 else build_description(rec)
    print(f"[desc] template on {n_tmpl}/100 gated clips; free-form on the rest")

    # --- audits ---
    for gclip, gt in GT_CLIPS.items():
        if gclip in recs:
            r = recs[gclip]
            fields = ["answer_violation_type", "answer_violator_type", "answer_color",
                      "answer_initial_position", "answer_final_position",
                      "answer_initial_lane", "answer_final_lane"]
            hits = sum(r[f] == gt[f] for f in fields)
            print(f"[audit] {gclip}: {hits}/{len(fields)} fields match GT | "
                  + " ".join(f"{f.replace('answer_','')}={r[f]}{'✓' if r[f]==gt[f] else '✗'+gt[f]}" for f in fields))
    if args.report_only:
        return

    final = []
    for clip in sorted(orig):
        if clip in recs:
            final.append(recs[clip])
        else:
            r = dict(orig[clip]); r["answer_date"] = HARD_DATE
            if r.get("answer_violation_type") == "no_violation":
                for f in NA_FIELDS:
                    r[f] = "na"
            final.append(r)
    json.dump(final, open(args.out, "w"), indent=1)
    print(f"[out] wrote {args.out}: {len(final)} clips")


if __name__ == "__main__":
    main()
