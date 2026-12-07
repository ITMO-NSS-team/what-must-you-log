#!/usr/bin/env python
"""How much of input.value is content the trace already contains elsewhere?

Hypothesis: input.value is the agent's replayed conversation context. It grows cumulatively and
mostly repeats text already present in earlier spans, so it inflates volume without adding
information a judge does not already have.

Method: normalise text, cut into 15-word shingles, walk spans in trace order maintaining a set of
shingles already seen. Novelty of a field = fraction of its shingles not previously seen.
"""
import json, glob, re, statistics as st
from pathlib import Path
BENCH = Path(__file__).resolve().parent.parent / "trail" / "benchmarking"
K = 15

def walk(s):
    yield s
    for c in s.get("child_spans") or []: yield from walk(c)

def shingles(text, k=K):
    w = re.sub(r"\s+", " ", str(text)).strip().split()
    if len(w) < k: return {" ".join(w)} if w else set()
    return {" ".join(w[i:i+k]) for i in range(len(w)-k+1)}

def analyse(split_dir):
    rows = []
    for f in sorted(glob.glob(str(BENCH / split_dir / "*.json"))):
        t = json.loads(Path(f).read_text())
        seen = set()
        in_tot = in_new = out_tot = out_new = 0
        in_chars = out_chars = 0
        for span in [x for r in t.get("spans", []) for x in walk(r)]:
            a = span.get("span_attributes") or {}
            for key, is_in in (("input.value", True), ("output.value", False)):
                if key not in a: continue
                sh = shingles(a[key])
                if not sh: continue
                new = sh - seen
                if is_in:
                    in_tot += len(sh); in_new += len(new); in_chars += len(str(a[key]))
                else:
                    out_tot += len(sh); out_new += len(new); out_chars += len(str(a[key]))
                seen |= sh
        if in_tot and out_tot:
            rows.append({"in_novelty": in_new/in_tot, "out_novelty": out_new/out_tot,
                         "in_chars": in_chars, "out_chars": out_chars,
                         "in_dup_chars": in_chars*(1-in_new/in_tot)})
    return rows

for split, name in [("data/GAIA", "GAIA"), ("data/SWE Bench", "SWE-Bench")]:
    r = analyse(split)
    print(f"\n=== {name}  (n={len(r)} traces, {K}-word shingles) ===")
    print(f"  input.value  novelty: median {st.median([x['in_novelty'] for x in r]):.3f}"
          f"   mean {st.mean([x['in_novelty'] for x in r]):.3f}")
    print(f"  output.value novelty: median {st.median([x['out_novelty'] for x in r]):.3f}"
          f"   mean {st.mean([x['out_novelty'] for x in r]):.3f}")
    ic = sum(x["in_chars"] for x in r); oc = sum(x["out_chars"] for x in r)
    dup = sum(x["in_dup_chars"] for x in r)
    print(f"  corpus volume: input {ic/4:>12,.0f} tok   output {oc/4:>10,.0f} tok"
          f"   ({100*ic/(ic+oc):.1f}% of content is input)")
    print(f"  duplicated input content: ~{dup/4:,.0f} tok = {100*dup/ic:.1f}% of all input.value"
          f"  ({100*dup/(ic+oc):.1f}% of ALL trace content)")
