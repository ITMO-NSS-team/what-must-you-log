#!/usr/bin/env python
"""Score a run directory using TRAIL's own metric code, with two corrections.

TRAIL's calculate_scores.py increments `files_processed` INSIDE the try block, so a trace whose
model output cannot be parsed is dropped from the denominator entirely. A config that produces more
malformed JSON would therefore be scored on fewer (and possibly easier) traces: invalid for
cross-config comparison. We report:
  * `trail_native`  : exactly TRAIL's convention (parse failures dropped), for comparability
  * `corrected`     : parse failures counted as 0.0, denominator = all attempted traces
plus the parse-failure count itself, which is a per-config result worth reporting.
"""
import argparse, glob, importlib.util, json, os, sys, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "trail" / "benchmarking"

spec = importlib.util.spec_from_file_location("trail_calc", BENCH / "calculate_scores.py")
_c = importlib.util.module_from_spec(spec); sys.modules["trail_calc"] = _c
spec.loader.exec_module(_c)

ALL_CATEGORIES = [
    "Language-only", "Tool-related", "Poor Information Retrieval", "Incorrect Memory Usage",
    "Tool Output Misinterpretation", "Incorrect Problem Identification", "Tool Selection Errors",
    "Formatting Errors", "Instruction Non-compliance", "Tool Definition Issues",
    "Environment Setup Errors", "Rate Limiting", "Authentication Errors", "Service Errors",
    "Resource Not Found", "Resource Exhaustion", "Timeout Issues", "Context Handling Failures",
    "Resource Abuse", "Goal Deviation", "Task Orchestration",
]

def load_gt(path):
    import re
    s = open(path).read()
    try: return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[\]}])", r"\1", s))   # documented trailing-comma repair

def score_dir(run_dir, split="gaia", restrict=None):
    gt_dir = BENCH / f"processed_annotations_{split}"
    per = []
    for gen_file in sorted(glob.glob(str(Path(run_dir) / "*.json"))):
        name = os.path.basename(gen_file)
        if restrict is not None and name not in restrict:
            continue
        gt_file = gt_dir / name
        if not gt_file.exists():
            continue
        gt = load_gt(gt_file)
        rec = {"file": name, "parsed": False, "location_accuracy": 0.0, "joint_accuracy": 0.0,
               "y_true": [], "y_pred": []}
        try:
            gen = _c.extract_json_from_text(open(gen_file).read())
            m = _c.calculate_metrics(gt, gen, ALL_CATEGORIES)
            rec.update(parsed=True, location_accuracy=m["location_accuracy"],
                       joint_accuracy=m["joint_accuracy"], y_true=m["y_true"], y_pred=m["y_pred"])
        except Exception as e:
            rec["error"] = str(e)[:120]
        per.append(rec)
    return per

def agg(per, idx=None):
    rows = per if idx is None else [per[i] for i in idx]
    if not rows: return None
    ok = [r for r in rows if r["parsed"]]
    from sklearn.metrics import f1_score
    import numpy as np
    def f1(rs):
        # TRAIL's convention: per-trace 21-dim multi-label indicator vectors, vstacked,
        # then multilabel weighted F1. Flattening them instead counts absent categories
        # as a class and inflates the score. Do not do that.
        rs = [r for r in rs if len(r["y_true"])]
        if not rs: return 0.0
        yt = np.vstack([r["y_true"] for r in rs]); yp = np.vstack([r["y_pred"] for r in rs])
        return f1_score(yt, yp, average="weighted", zero_division=0)
    return {
        "n_attempted": len(rows), "n_parsed": len(ok), "n_parse_fail": len(rows) - len(ok),
        "trail_native": {
            "location_accuracy": sum(r["location_accuracy"] for r in ok) / len(ok) if ok else 0.0,
            "joint_accuracy": sum(r["joint_accuracy"] for r in ok) / len(ok) if ok else 0.0,
            "weighted_f1": f1(ok),
        },
        "corrected": {
            "location_accuracy": sum(r["location_accuracy"] for r in rows) / len(rows),
            "joint_accuracy": sum(r["joint_accuracy"] for r in rows) / len(rows),
            "weighted_f1": f1(rows),
        },
    }

def cv_folds(per, k=5, seed=0):
    idx = list(range(len(per))); random.Random(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--split", default="gaia")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--restrict-to", default=None,
                    help="path to a run dir; score only trace ids present there (matched comparison)")
    args = ap.parse_args()
    restrict = None
    if args.restrict_to:
        restrict = {os.path.basename(f) for f in glob.glob(os.path.join(args.restrict_to, "*.json"))
                    if not os.path.basename(f).startswith("_")}
        print(f"restricting to {len(restrict)} trace ids from {args.restrict_to}")
    out = {}
    for rd in args.run_dirs:
        per = score_dir(rd, args.split, restrict)
        if not per:
            print(f"{rd}: no scored files"); continue
        a = agg(per)
        folds = [agg(per, f) for f in cv_folds(per, args.folds)]
        import statistics as st
        loc = [f["corrected"]["location_accuracy"] for f in folds if f]
        joint = [f["corrected"]["joint_accuracy"] for f in folds if f]
        a["fold_std"] = {"location_accuracy": st.pstdev(loc), "joint_accuracy": st.pstdev(joint)}
        a["fold_loc"] = [round(x, 4) for x in loc]
        out[os.path.basename(rd.rstrip("/"))] = a
        n = a
        print(f"\n=== {rd}")
        print(f"  attempted {n['n_attempted']}  parsed {n['n_parsed']}  parse-fail {n['n_parse_fail']}")
        for k in ("trail_native", "corrected"):
            m = n[k]
            print(f"  {k:13} LocAcc {m['location_accuracy']:.4f}  Joint {m['joint_accuracy']:.4f}  "
                  f"CatF1 {m['weighted_f1']:.4f}")
        print(f"  fold sd (corrected): LocAcc {a['fold_std']['location_accuracy']:.4f}  "
              f"Joint {a['fold_std']['joint_accuracy']:.4f}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json_out}")

if __name__ == "__main__":
    main()
