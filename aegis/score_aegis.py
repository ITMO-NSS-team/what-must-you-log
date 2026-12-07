#!/usr/bin/env python
"""Score an AEGIS arm with AEGIS's own metric code.

`calculate_metrics` is imported unmodified from their `evaluation/evaluate.py`. The prediction
parse chain below is a line-for-line copy of theirs (final_answer / Final Answer dict, then a bare
faulty_agents key), and `--verify` re-runs their `evaluate_results` as a subprocess on the same
jsonl and asserts the printed Exact Match Ratio agrees with ours. If those ever disagree, our copy
of the parse chain has drifted and every number here is suspect.

Reported twice, because the two are different questions:
  all       every record, exactly as their published protocol scores it
  reachable only records where every ground-truth agent name resolves to an agent that actually
            speaks in the trace (after case/punctuation normalisation): i.e. excluding labels no
            judge could hit. On revision 18fecc56 this is all 600; on ced13443 it was 369.
"""
import argparse, collections, importlib.util, io, json, re, sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AEGIS_EVAL = (ROOT / "external/AEGIS/evaluation/evaluate.py")

_spec = importlib.util.spec_from_file_location("aegis_evaluate", AEGIS_EVAL)
_m = importlib.util.module_from_spec(_spec)
sys.modules["aegis_evaluate"] = _m
_spec.loader.exec_module(_m)
calculate_metrics = _m.calculate_metrics
evaluate_results = _m.evaluate_results

sys.path.insert(0, str(HERE))
from serialize_aegis import roster


def norm(s):
    return "".join(c for c in str(s).lower() if c.isalnum())


def parse_prediction(response_text):
    """AEGIS's own chain, in their order. Returns a list of {agent_name, error_type} dicts."""
    t = (response_text or "").strip()
    if t.startswith("```json"):
        t = t[7:]
    if t.endswith("```"):
        t = t[:-3]
    try:
        d = json.loads(t.strip())
    except Exception:
        return []
    if not isinstance(d, dict):
        return []
    for k in ("final_answer", "Final Answer"):
        if isinstance(d.get(k), dict) and "faulty_agents" in d[k]:
            v = d[k]["faulty_agents"]
            return v if isinstance(v, list) else []
    v = d.get("faulty_agents")
    return v if isinstance(v, list) else []


def load_keyed(revision):
    recs = [json.loads(l, strict=False) for l in
            (HERE / "data" / f"aegis_{revision}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, keyed = {}, []
    for r in recs:
        seen[r["id"]] = seen.get(r["id"], 0) + 1
        keyed.append((f'{r["id"]}_{seen[r["id"]]}', r))
    return keyed


def fully_reachable(rec):
    ro = set(map(norm, roster(rec)))
    return all(norm(d["agent_name"]) in ro for d in rec["ground_truth"]["injected_agents"])


def score(rows):
    """rows: list of (gt_list, pred_list). Returns AEGIS's six numbers plus EMR."""
    t_pair = [set((d["agent_name"], d["error_type"]) for d in gt) for gt, _ in rows]
    p_pair = [set((d.get("agent_name"), d.get("error_type")) for d in pr if isinstance(d, dict)) for _, pr in rows]
    t_ag = [set(d["agent_name"] for d in gt) for gt, _ in rows]
    p_ag = [set(d.get("agent_name") for d in pr if isinstance(d, dict)) for _, pr in rows]
    t_er = [set(d["error_type"] for d in gt) for gt, _ in rows]
    p_er = [set(d.get("error_type") for d in pr if isinstance(d, dict)) for _, pr in rows]
    g, a, e = calculate_metrics(t_pair, p_pair), calculate_metrics(t_ag, p_ag), calculate_metrics(t_er, p_er)
    six = [g["f1_micro"], g["f1_macro"], a["f1_micro"], a["f1_macro"], e["f1_micro"], e["f1_macro"]]
    return {
        "n": len(rows),
        "emr": round(sum(1 for t, p in zip(t_pair, p_pair) if t == p) / len(rows), 4) if rows else 0.0,
        "pair_microF1": round(100 * g["f1_micro"], 2), "pair_macroF1": round(100 * g["f1_macro"], 2),
        "agent_microF1": round(100 * a["f1_micro"], 2), "agent_macroF1": round(100 * a["f1_macro"], 2),
        "error_microF1": round(100 * e["f1_micro"], 2), "error_macroF1": round(100 * e["f1_macro"], 2),
        "avg": round(100 * sum(six) / 6, 2),
        "preds_per_trace": round(sum(len(p) for p in p_pair) / len(rows), 2) if rows else 0.0,
        "empty_preds": sum(1 for p in p_pair if not p),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="results/<tag> directory")
    ap.add_argument("--revision", default="18fecc56")
    ap.add_argument("--verify", action="store_true", help="cross-check against their evaluate_results")
    args = ap.parse_args()

    outdir = ROOT / "results" / args.tag
    keyed = load_keyed(args.revision)

    rows_all, rows_reach, missing, cle = [], [], 0, 0
    jsonl_for_them = []
    per_framework = collections.defaultdict(list)
    for key, rec in keyed:
        f = outdir / f"{key}.txt"
        if not f.exists():
            missing += 1
            continue
        text = f.read_text(encoding="utf-8")
        if text.startswith("Context window exceeded"):
            cle += 1
            text = ""
        pred = parse_prediction(text)
        gt = rec["ground_truth"]["injected_agents"]
        rows_all.append((gt, pred))
        per_framework[rec["metadata"]["framework"]].append((gt, pred))
        if fully_reachable(rec):
            rows_reach.append((gt, pred))
        # Mirror exactly what their api_model.py stores: response_text is the reply with the
        # ```json fences already stripped, model_detection is the parsed object. Their scorer
        # needs both: the response_text branch only fires for a final_answer wrapper, and the
        # bare-faulty_agents shape is picked up from model_detection.
        stripped = text.strip()
        if stripped.startswith("```json"):
            stripped = stripped[7:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        stripped = stripped.strip()
        try:
            detection = json.loads(stripped)
        except Exception:
            detection, stripped = {"faulty_agents": []}, ""
        jsonl_for_them.append({"id": key, "ground_truth": rec.get("output"),
                               "model_detection": detection, "response_text": stripped})

    out = {"tag": args.tag, "revision": args.revision, "missing_outputs": missing, "cle": cle,
           "all": score(rows_all), "reachable": score(rows_reach),
           "by_framework": {k: score(v) for k, v in sorted(per_framework.items())}}

    if args.verify:
        tmp = outdir / "_their_format.jsonl"
        tmp.write_text("\n".join(json.dumps(r) for r in jsonl_for_them), encoding="utf-8")
        import pandas as pd
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 50)
        buf = io.StringIO()
        with redirect_stdout(buf):
            evaluate_results(str(tmp))
        printed = buf.getvalue()
        out["their_table"] = printed

        def row(label):
            for line in printed.splitlines():
                if line.startswith(label):
                    return [float(x) for x in re.findall(r"-?\d+\.\d+", line[len(label):])]
            return []

        theirs = {"emr": row("Overall")[2] if len(row("Overall")) > 2 else None,
                  "pair_microF1": row("Global Level (Exact Pair Matching)")[2:3],
                  "agent_microF1": row("Agent Level")[2:3],
                  "error_microF1": row("Error Type Level")[2:3]}
        ours = {"emr": out["all"]["emr"],
                "pair_microF1": [round(out["all"]["pair_microF1"] / 100, 4)],
                "agent_microF1": [round(out["all"]["agent_microF1"] / 100, 4)],
                "error_microF1": [round(out["all"]["error_microF1"] / 100, 4)]}
        agree = all(
            (theirs[k] is not None) if k == "emr" else bool(theirs[k])
            for k in theirs) and abs(theirs["emr"] - ours["emr"]) < 5e-3 and all(
            abs(theirs[k][0] - ours[k][0]) < 5e-3 for k in ("pair_microF1", "agent_microF1", "error_microF1"))
        out["their_numbers"] = theirs
        out["parse_chain_agrees"] = agree
        assert agree, f"parse chain drifted: ours {ours} vs theirs {theirs}"

    print(json.dumps(out, indent=1))
    (outdir / "_score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
