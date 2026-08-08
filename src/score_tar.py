#!/usr/bin/env python3
"""Score a TAR/PSI submission CSV against a held-out val GT using the OFFICIAL evaluator.

Thin wrapper around the official AI City scorer shipped in the TAR test split
(annotations_test/test/evaluate.py). Use this on our held-out val_gt.json (which has
real answers) to estimate leaderboard scores locally.

Run with an env that has pandas + numpy + bert_score, e.g.:
  python src/score_tar.py --gt val_gt.json --submission val_submission.csv

The official evaluator path is read from AICITY_TAR_EVALUATOR (see configs/env.example.sh);
it ships inside the TAR test split as annotations_test/test/evaluate.py.
"""
import argparse
import importlib.util
import json
import os

OFFICIAL = os.environ.get(
    "AICITY_TAR_EVALUATOR",
    os.path.join(os.environ.get("AICITY_TRACK3_DIR",
                                os.path.join(os.environ.get("AICITY_DATA_ROOT", "./data"), "aicity_track3")),
                 "annotations_test", "test", "evaluate.py"),
)


def load_official():
    spec = importlib.util.spec_from_file_location("tar_official_eval", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True, help="tao-vl-reason GT json WITH real answers (val_gt.json)")
    p.add_argument("--submission", required=True, help="item_index,prediction CSV")
    p.add_argument("--out", default=None, help="optional json path to dump metrics")
    args = p.parse_args()

    ev = load_official()
    result = ev.evaluate(args.gt, args.submission, allow_missing=False, validate_only=False)
    print(json.dumps(result.get("metrics", result), indent=2, sort_keys=True))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2, sort_keys=True)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
