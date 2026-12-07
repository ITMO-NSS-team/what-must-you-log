"""Configurable serialization of a TRAIL trace into the string handed to TRAIL's get_prompt().

A *config* is a '+'-joined set of component ids. C0 is always included: it carries the span_id,
which is the label space: without it the judge cannot name a location and any accuracy drop
would measure label destruction rather than information loss.

  C0  span_id + span_name          (mandatory)
  C1  openinference.span.kind
  C2  status_code + status_message
  C3  duration
  C4  tree nesting + original order (absent => flattened and order-shuffled, content preserved)
  C5  output.value
  C6  input.value
  C6F foreign input.value: length-matched filler drawn from OTHER traces' input.value, in the
      same slot C6 occupies. This separates two explanations of C6's inertness: that its content
      is redundant, or that any long input makes the judge more conservative. C6F adds the length
      without the content.
  C7  logs / events
  C8  llm.token_count.* + llm.model_name

Example: "C0+C1+C2+C5"
"""
import glob, json, random
from pathlib import Path

ALL = ["C1", "C2", "C3", "C4", "C5", "C6", "C6F", "C7", "C8"]
DEFAULT_TRUNC = 1500


def parse(config: str) -> set:
    parts = {p.strip() for p in config.split("+") if p.strip()}
    parts.add("C0")
    unknown = parts - set(ALL) - {"C0"}
    if unknown:
        raise ValueError(f"unknown components: {sorted(unknown)}")
    return parts


_POOL = None


def _foreign_pool():
    """input.value strings from across the corpus, used as length-matched filler."""
    global _POOL
    if _POOL is None:
        root = Path(__file__).resolve().parent.parent / "trail" / "benchmarking" / "data" / "GAIA"
        pool = []
        for f in sorted(glob.glob(str(root / "*.json"))):
            t = json.loads(Path(f).read_text())
            for r in t.get("spans", []):
                for sp, _ in _walk(r):
                    v = (sp.get("span_attributes") or {}).get("input.value")
                    if isinstance(v, str) and len(v) > 200:
                        pool.append((t.get("trace_id", ""), v))
        _POOL = pool
    return _POOL


def _foreign_text(trace_id, span_id, length, seed):
    """Deterministic filler of the requested length, never from the trace being serialised."""
    pool = [v for tid, v in _foreign_pool() if tid != trace_id]
    if not pool or length <= 0:
        return ""
    rng = random.Random(f"{seed}:{span_id}")
    out = []
    have = 0
    while have < length:
        v = pool[rng.randrange(len(pool))]
        out.append(v)
        have += len(v)
    return "".join(out)[:length]


def _walk(span, depth=0):
    yield span, depth
    for c in span.get("child_spans") or []:
        yield from _walk(c, depth + 1)


def _clip(v, n):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if n <= 0 or len(s) <= n else s[:n] + " ...[truncated]"


def serialize(trace: dict, config: str, trunc: int = DEFAULT_TRUNC, seed: int = 0,
              trunc_ctx: int = None) -> str:
    """trace: the raw trace dict, i.e. {"trace_id": ..., "spans": [...]}

    trunc_ctx overrides the clip for input.value only (0 = keep the whole field). It exists so the
    inertness claim can be tested at full length without changing anything else: the paper's
    structured arms all carry a 1,500-character prefix, and a reviewer correctly noted that makes
    the claim one about the prefix rather than the field."""
    C = parse(config)
    if trunc_ctx is None:
        trunc_ctx = trunc
    flat = [(s, d) for root in trace.get("spans", []) for s, d in _walk(root)]

    if "C4" not in C:                       # structure ablated: flatten + shuffle order
        flat = [(s, 0) for s, _ in flat]
        random.Random(seed).shuffle(flat)

    out = [f'trace_id: {trace.get("trace_id","")}']
    for span, depth in flat:
        a = span.get("span_attributes") or {}
        pad = "  " * depth if "C4" in C else ""
        head = f'{pad}[{span.get("span_id","")}] {span.get("span_name","")}'
        if "C1" in C:
            head += f' ({a.get("openinference.span.kind","")})'
        if "C2" in C:
            head += f' status={span.get("status_code","")}'
            if span.get("status_message"):
                head += f' msg={_clip(span["status_message"], 200)}'
        if "C3" in C:
            head += f' dur={span.get("duration","")}'
        if "C8" in C:
            bits = [f'{k.split(".")[-1]}={a[k]}' for k in
                    ("llm.token_count.prompt", "llm.token_count.completion", "llm.model_name")
                    if k in a]
            if bits:
                head += " " + " ".join(bits)
        out.append(head)
        if "C6" in C and "input.value" in a:
            out.append(f'{pad}  IN: {_clip(a["input.value"], trunc_ctx)}')
        elif "C6F" in C and "input.value" in a:
            # exactly as many characters as C6 would have emitted here, none of them from this trace
            n = len(_clip(a["input.value"], trunc))
            out.append(f'{pad}  IN: {_foreign_text(trace.get("trace_id",""), span.get("span_id",""), n, seed)}')
        if "C5" in C and "output.value" in a:
            out.append(f'{pad}  OUT: {_clip(a["output.value"], trunc)}')
        if "C7" in C:
            for key in ("logs", "events"):
                if span.get(key):
                    out.append(f'{pad}  {key.upper()}: {_clip(span[key], trunc)}')
    return "\n".join(out)


def gt_locations(trace: dict) -> set:
    return {s.get("span_id") for root in trace.get("spans", []) for s, _ in _walk(root)}
