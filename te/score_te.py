#!/usr/bin/env python
"""Score a TraceElephant arm with TraceElephant's own metric code.

Their `_parse_prediction_from_text` (lib/utils.py) and `evaluate_accuracy` (evaluate.py) are both
imported unmodified and used as the primary numbers.

A second, strict scoring is reported alongside, because their matcher is a substring test:

    agent_correct = actual_agent in pred['predicted_agent']
    step_correct  = actual_step  in pred['predicted_step']

Both operands are strings, so ground-truth step "1" counts as correct against any prediction
containing a 1: "11", "21", "31". Ground-truth agent "Coder" likewise matches a predicted
"MagenticOneCoderAgent". The strict variant requires equality on the agent name and on the parsed
integer step. Every table reports both; the gap between them is a property of the metric, not of
the arm, and it is the same for every arm so the contrasts are unaffected either way.
"""
import argparse, importlib.util, io, json, re, sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data" / "data"
TE = (ROOT / "external/TraceElephant/code/trace_locate")


def _import(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


_utils = _import("te_utils", TE / "lib" / "utils.py")
_eval = _import("te_evaluate", TE / "evaluate.py")
parse_prediction = _utils._parse_prediction_from_text


def trace_dirs():
    return sorted((p.parent for p in DATA.rglob("trace_metadata.json")), key=lambda d: d.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--restrict-to", default=None,
                    help="another results/<tag>; score only traces present in both (paired comparison)")
    args = ap.parse_args()

    outdir = ROOT / "results" / args.tag
    dirs = trace_dirs()
    if args.restrict_to:
        keep = {p.stem for p in (ROOT / "results" / args.restrict_to).glob("*.txt")}
        dirs = [d for d in dirs if d.name in keep]

    rows, preds_jsonl, cle, missing = [], [], 0, 0
    for d in dirs:
        f = outdir / f"{d.name}.txt"
        if not f.exists():
            missing += 1
            continue
        text = f.read_text(encoding="utf-8")
        if text.startswith("Context window exceeded"):
            cle += 1
            agent, step = "", ""
        else:
            agent, step, _ = parse_prediction(text)
            agent, step = agent or "", step or ""
        md = json.loads((d / "trace_metadata.json").read_text(encoding="utf-8"))
        rows.append({"trace": d.name, "split": d.parent.name,
                     "gt_agent": str(md.get("mistake_agent")), "gt_step": str(md.get("mistake_step")),
                     "pred_agent": agent, "pred_step": step})
        preds_jsonl.append({"task_id": d.name, "predicted_agent": agent, "predicted_step": step})

    # --- their scorer, verbatim -----------------------------------------------------------
    tmp = outdir / "_their_format.jsonl"
    tmp.write_text("\n".join(json.dumps(r) for r in preds_jsonl), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        predictions = _eval.read_predictions(str(tmp))
        theirs = _eval.evaluate_accuracy(predictions, str(DATA), len(dirs))
    their_agent, their_step = theirs[0], theirs[1]

    # --- strict: equality on the name, equality on the parsed integer step -----------------
    def as_int(s):
        m = re.search(r"\d+", str(s))
        return int(m.group()) if m else None

    n_agent = len(rows)
    strict_agent = sum(1 for r in rows if r["pred_agent"] == r["gt_agent"])
    # One trace carries mistake_step "none": no step label exists, so it is excluded from step
    # accuracy and only from step accuracy. It still counts for agent accuracy.
    step_rows = [r for r in rows if as_int(r["gt_step"]) is not None]
    strict_step = sum(1 for r in step_rows if as_int(r["pred_step"]) == as_int(r["gt_step"]))
    joint = sum(1 for r in step_rows
                if r["pred_agent"] == r["gt_agent"] and as_int(r["pred_step"]) == as_int(r["gt_step"]))

    by_split = {}
    for r in rows:
        s = by_split.setdefault(r["split"], {"n": 0, "agent": 0, "step_n": 0, "step": 0})
        s["n"] += 1
        s["agent"] += r["pred_agent"] == r["gt_agent"]
        if as_int(r["gt_step"]) is not None:
            s["step_n"] += 1
            s["step"] += as_int(r["pred_step"]) == as_int(r["gt_step"])

    out = {
        "tag": args.tag, "n_traces": len(rows), "missing_outputs": missing, "cle": cle,
        "restricted_to": args.restrict_to,
        "their_scorer": {"agent_accuracy": round(their_agent, 2), "step_accuracy": round(their_step, 2)},
        "strict": {
            "n_agent": n_agent, "agent_accuracy": round(100 * strict_agent / n_agent, 2),
            "n_step": len(step_rows), "step_accuracy": round(100 * strict_step / len(step_rows), 2),
            "joint_accuracy": round(100 * joint / len(step_rows), 2),
        },
        "unparsed_predictions": sum(1 for r in rows if not r["pred_agent"] and not r["pred_step"]),
        "by_split_strict": {k: {"n": v["n"],
                                "agent": round(100 * v["agent"] / v["n"], 2),
                                "step": round(100 * v["step"] / v["step_n"], 2) if v["step_n"] else None}
                            for k, v in sorted(by_split.items())},
    }
    print(json.dumps(out, indent=1))
    (outdir / "_score.json").write_text(json.dumps(out, indent=1))
    (outdir / "_rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
