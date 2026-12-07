#!/usr/bin/env python
"""Cluster bootstrap over traces for the AEGIS arms.

AEGIS's headline numbers are corpus-level micro/macro F1, so a per-trace paired test does not apply
directly: the statistic is only defined on a set of traces. The resampling unit is therefore the
trace. Each replicate draws 600 traces with replacement, recomputes the metric for both arms on the
SAME resample, and records the difference, which keeps the comparison paired, as every arm sees an
identical draw.
"""
import argparse, json, random, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_aegis import ROOT, load_keyed, parse_prediction, score

TRIALS = 2000
METRICS = ("error_microF1", "error_macroF1", "agent_microF1", "avg")


def arm(tag, revision):
    rows = []
    for key, rec in load_keyed(revision):
        f = ROOT / "results" / tag / f"{key}.txt"
        text = f.read_text(encoding="utf-8") if f.exists() else ""
        if text.startswith("Context window exceeded"):
            text = ""
        rows.append((rec["ground_truth"]["injected_agents"], parse_prediction(text)))
    return rows


def compare(la, lb, A, B, seed=0):
    assert len(A) == len(B)
    rng = random.Random(seed)
    draws = {m: [] for m in METRICS}
    for _ in range(TRIALS):
        idx = [rng.randrange(len(A)) for _ in range(len(A))]
        sa, sb = score([A[i] for i in idx]), score([B[i] for i in idx])
        for m in METRICS:
            draws[m].append(sa[m] - sb[m])
    out = {"comparison": f"{la} vs {lb}", "n": len(A), "trials": TRIALS}
    fa, fb = score(A), score(B)
    for m in METRICS:
        d = sorted(draws[m])
        out[m] = {"a": fa[m], "b": fb[m], "delta": round(fa[m] - fb[m], 2),
                  "ci": [round(d[int(.025 * TRIALS)], 2), round(d[int(.975 * TRIALS)], 2)],
                  "p_two_sided": round(2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d))
                                       / TRIALS, 4)}
        print(f"  {m:<16}{fa[m]:>8.2f}{fb[m]:>8.2f}{out[m]['delta']:>+9.2f}  "
              f"[{out[m]['ci'][0]:+.2f}, {out[m]['ci'][1]:+.2f}]  p={out[m]['p_two_sided']:.3f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default="18fecc56")
    args = ap.parse_args()
    arms = {t: arm(f"ae-{t}-{args.revision}", args.revision)
            for t in ("native", "nometa", "contentonly")}
    res = []
    for la, lb in (("native", "nometa"), ("native", "contentonly"),
                   ("nometa", "contentonly")):
        print(f"\n{la} vs {lb}   {'a':>8}{'b':>8}{'delta':>9}")
        res.append(compare(la, lb, arms[la], arms[lb]))
    (ROOT / "results" / "ae_stats.json").write_text(json.dumps(res, indent=1))
    print("\nwritten to results/ae_stats.json")
