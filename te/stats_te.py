#!/usr/bin/env python
"""Paired statistics for the TraceElephant replication.

The reattribution is a claim about a difference (identifiers restore what the published partial arm
lost), and a difference reported as two accuracies with no interval is not a claim a reviewer can
check. Every trace is scored by both arms under the same prompt, scorer and judge, so the comparison
is exactly paired: McNemar on the discordant pairs, plus a bootstrap CI on the accuracy difference.
"""
import json, random, re, statistics as st
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def correct(tag, restrict=None):
    """trace -> 1/0 step correctness, over traces carrying a step-level gold label."""
    def as_int(s):
        m = re.search(r"\d+", str(s))
        return int(m.group()) if m else None

    out = {}
    for r in json.loads((RES / tag / "_rows.json").read_text()):
        gt = as_int(r["gt_step"])
        if gt is None:                       # one trace's gold step label is literally "none"
            continue
        if restrict is not None and r["trace"] not in restrict:
            continue
        out[r["trace"]] = int(as_int(r["pred_step"]) == gt)
    return out


def mcnemar(a, b):
    keys = [k for k in a if k in b]
    n01 = sum(1 for k in keys if a[k] and not b[k])
    n10 = sum(1 for k in keys if b[k] and not a[k])
    n, k = n01 + n10, min(n01, n10)
    p = min(2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n, 1.0) if n else 1.0
    return len(keys), n01, n10, p


def boot(a, b, trials=20000, seed=0):
    keys = [k for k in a if k in b]
    d = [a[k] - b[k] for k in keys]
    rng = random.Random(seed)
    m = sorted(st.mean([d[rng.randrange(len(d))] for _ in range(len(d))]) for _ in range(trials))
    return st.mean(d), m[int(.025 * trials)], m[int(.975 * trials)]


def row(la, lb, a, b):
    n, n01, n10, p = mcnemar(a, b)
    delta, lo, hi = boot(a, b)
    print(f"{la} vs {lb}: n={n}  {100*st.mean(a.values()):.2f} vs {100*st.mean(b.values()):.2f}  "
          f"delta {100*delta:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]  "
          f"discordant {n01}/{n10}  McNemar p={p:.2g}")
    return {"comparison": f"{la} vs {lb}", "n": n, "acc_a": round(100 * st.mean(a.values()), 2),
            "acc_b": round(100 * st.mean(b.values()), 2), "delta": round(100 * delta, 2),
            "ci": [round(100 * lo, 2), round(100 * hi, 2)],
            "discordant_a": n01, "discordant_b": n10, "p_mcnemar": float(f"{p:.3g}")}


if __name__ == "__main__":
    full = set(r["trace"] for r in json.loads((RES / "te-full-sub60" / "_rows.json").read_text()))
    rows = [
        row("outputs+ids", "outputs only", correct("te-outmeta"), correct("te-outonly")),
        row("outputs+ids", "metadata only", correct("te-outmeta"), correct("te-metaonly")),
        row("outputs+ids", "full trace (60)", correct("te-outmeta", full), correct("te-full-sub60")),
    ]
    (RES / "te_stats.json").write_text(json.dumps(rows, indent=1))
    print("\nwritten to results/te_stats.json")
