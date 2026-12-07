#!/usr/bin/env python
"""Trace serialisation for the AEGIS arms.

`native` is a byte-exact copy of AEGIS's own `api_model.py:extract_conversation_text`, including
its rendering of `agent_role`, a field that does not exist in the released data, so every step
carries an empty `()`. That is what their published numbers were produced with; do not "fix" it.

Every other arm removes exactly one thing from `native`, so a difference between two arms names a
single cause:

    native       QUERY + "Step N - agent () [phase]:" + content   (their build)
    nometa       QUERY +                                 content   (-- step id, agent name, phase)
    contentonly                                          content   (-- the above, and the QUERY)
    raw          the whole record as JSON, labels stripped         (formatting, at 1.1x the volume)
"""
import json

ARMS = ("native", "nometa", "contentonly", "raw")


def serialize(record, arm):
    if arm == "raw":
        # Everything the judge could conceivably see, minus the answer key. `output` holds the
        # reference faulty_agents and `ground_truth` the injection log: both are labels.
        return json.dumps({k: v for k, v in record.items() if k not in ("output", "ground_truth")},
                          ensure_ascii=False)

    inp = record.get("input", {})
    history = inp.get("conversation_history", [])

    if arm == "native":
        text = f"QUERY:\n{inp.get('query', '')}\n\nCONVERSATION HISTORY:\n"
        for e in history:
            text += (f"Step {e.get('step', '')} - {e.get('agent_name', '')} "
                     f"({e.get('agent_role', '')}) [{e.get('phase', '')}]:\n{e.get('content', '')}\n\n")
        return text.strip()

    # The f-string is deliberate: two steps in the corpus carry `content: null`, and `native`
    # renders those as the literal "None" through its own f-string. Matching that keeps the
    # arms differing by exactly one thing.
    if arm == "nometa":
        text = f"QUERY:\n{inp.get('query', '')}\n\nCONVERSATION HISTORY:\n"
        text += "\n\n".join(f'{e.get("content", "")}' for e in history)
        return text.strip()

    if arm == "contentonly":
        return "\n\n".join(f'{e.get("content", "")}' for e in history).strip()

    raise ValueError(f"unknown arm: {arm}")


def roster(record):
    return sorted(set(s["agent_name"] for s in record["input"]["conversation_history"]))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent / "data" / "aegis_18fecc56.jsonl"
    recs = [json.loads(l, strict=False) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(recs)} records from {path.name}\n")
    for arm in ARMS:
        tot = sum(len(serialize(r, arm)) for r in recs)
        print(f"{arm:<12} {tot/1e6:7.2f}M chars  {tot/len(recs):8.0f} avg  "
              f"{100*tot/sum(len(serialize(r,'raw')) for r in recs):5.1f}% of raw")
    print("\n--- arm diff on record 0, first 3 lines each ---")
    for arm in ARMS:
        head = "\n".join(serialize(recs[0], arm).splitlines()[:3])
        print(f"\n[{arm}]\n{head[:300]}")
