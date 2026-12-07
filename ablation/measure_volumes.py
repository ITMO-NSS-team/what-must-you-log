"""Component token volumes, before and after serialize.py's 1500-character clip.

Two denominators are in play and the paper must never mix them. Against the raw artifact, context is
84% of all content. Against what a structured configuration is actually given, it is 40%, because
half of its spans exceed the clip and only 6.4% of its tokens survive. Both numbers are true; only
one answers "how much did the ablation remove". Written after a reviewer found that the paper's
volume shares did not reconcile with Table 2's %raw column: they reconcile once the clip is
stated.

Output is recorded in DATA_PROVENANCE.md.
"""
import glob, json, os, statistics as st
from pathlib import Path
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
BENCH = Path("trail/benchmarking")
TRUNC = 1500

def walk(s, d=0):
    yield s, d
    for c in s.get("child_spans") or []:
        yield from walk(c, d+1)

def txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

full = {}; kept = {}; nspan = 0; raw_tok = 0
lens = {"input.value": [], "output.value": []}
for f in sorted(glob.glob(str(BENCH/"data/GAIA/*.json"))):
    n = os.path.basename(f)
    if not (BENCH/"processed_annotations_gaia"/n).exists():
        continue
    t = json.loads(Path(f).read_text())
    raw_tok += len(enc.encode(json.dumps(t)))
    for root in t.get("spans", []):
        for s, _ in walk(root):
            nspan += 1
            a = s.get("span_attributes") or {}
            def acc(key, val, trunc):
                if not val: return
                v = txt(val)
                full[key] = full.get(key, 0) + len(enc.encode(v))
                kept[key] = kept.get(key, 0) + len(enc.encode(v[:trunc] if trunc and len(v) > trunc else v))
            acc("context (input.value)", a.get("input.value"), TRUNC)
            acc("outputs (output.value)", a.get("output.value"), TRUNC)
            acc("diagnostics (logs+events)", (s.get("logs") or []) + (s.get("events") or []), TRUNC)
            acc("identity", str(s.get("span_id","")) + " " + str(s.get("span_name","")), 0)
            acc("kind", a.get("openinference.span.kind"), 0)
            acc("status", str(s.get("status_code","")) + txt(s.get("status_message") or ""), 200)
            acc("duration", str(s.get("duration","")), 0)
            acc("telemetry", " ".join(str(a[k]) for k in
                ("llm.token_count.prompt","llm.token_count.completion","llm.model_name") if k in a), 0)
            for k in ("input.value","output.value"):
                if a.get(k): lens[k].append(len(txt(a[k])))

tf, tk = sum(full.values()), sum(kept.values())
print(f"117 GAIA traces, {nspan} spans, raw JSON {raw_tok:,} tokens\n")
print(f"{'component':<28}{'untruncated':>13}{'%':>7}{'after 1500ch':>14}{'%':>7}{'%raw':>7}")
for k in sorted(full, key=lambda x: -full[x]):
    print(f"{k:<28}{full[k]:>13,}{100*full[k]/tf:>6.1f}%{kept[k]:>14,}{100*kept[k]/tk:>6.1f}%{100*kept[k]/raw_tok:>6.2f}%")
print(f"{'TOTAL':<28}{tf:>13,}{100:>6.1f}%{tk:>14,}{100:>6.1f}%{100*tk/raw_tok:>6.2f}%")
small = ("kind","status","duration","telemetry")
print("\nkind+status+duration+telemetry, kept:", f"{sum(kept.get(k,0) for k in small):,}")
for k, v in lens.items():
    over = sum(1 for x in v if x > TRUNC)
    print(f"{k}: {len(v)} spans, median {st.median(v):,.0f} chars, "
          f"{over} ({100*over/len(v):.0f}%) exceed {TRUNC}; clip keeps {100*kept[[c for c in kept if k in c][0]]/full[[c for c in full if k in c][0]]:.1f}% of its tokens")
