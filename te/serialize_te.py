#!/usr/bin/env python
"""Trace serialisation for the TraceElephant arms.

`full` reproduces TraceElephant's own `content_mode="full"` build: their loader
(`lib/utils.py:_load_task_from_new_format`) wraps each step as
`{"request": step["input"], "response": {"raw_output": step["output"]}}` and their
`_format_chat_history` prefixes `Step {n} - {agent}: `. That is their baseline, and it is why the
corpus costs 58M tokens to judge.

The other arms remove one thing at a time, so a difference between two arms names a single cause:

    full        Step N - agent: {"request": ..., "response": ...}   their baseline
    outmeta     Step N - agent [finish_reason]: <output>           : the model inputs
    outonly                                     <output>           : and the step id / agent name
    metaonly    Step N - agent [finish_reason]:                    : and the output itself
    outmeta_tools  outmeta plus tool_logs                           + tool results

`outmeta` is the TRAIL-minimal configuration (C0 identity + C2 status + C5 output.value) expressed
in TraceElephant's schema. `outonly` is the arm TraceElephant themselves ran and called
"output-only": note their version drops the step id and agent name too, which is the confound
this experiment exists to separate.

Step numbering is positional and identical across arms: `Step {i+1}`, matching both their
`_format_chat_history` and the `step_id` field (gates confirm the two agree for every step).
"""
import json

ARMS = ("full", "outmeta", "outonly", "metaonly", "outmeta_tools")


def _message(step):
    o = step.get("output")
    if not isinstance(o, dict):
        return {}
    ch = o.get("choices") or []
    return ch[0].get("message") or {} if ch and isinstance(ch[0], dict) else {}


def _finish_reason(step):
    o = step.get("output")
    if not isinstance(o, dict):
        return ""
    ch = o.get("choices") or []
    return (ch[0].get("finish_reason") or "") if ch and isinstance(ch[0], dict) else ""


def output_text(step):
    """The agent's own emission: assistant text plus any tool calls it issued."""
    o = step.get("output")
    if not isinstance(o, dict):
        return str(o or "")
    msg = _message(step)
    if not msg:
        return json.dumps(o, ensure_ascii=True)
    parts = []
    if msg.get("content"):
        parts.append(msg["content"])
    if msg.get("tool_calls"):
        parts.append(json.dumps(msg["tool_calls"], ensure_ascii=True))
    return "\n".join(parts)


def _full_content(step):
    # Byte-for-byte the payload their loader hands the prompt builder.
    return json.dumps({"request": step.get("input", {}),
                       "response": {"raw_output": step.get("output", "")}}, ensure_ascii=True)


def serialize(step_records, arm):
    lines = []
    for i, s in enumerate(step_records):
        n = i + 1
        agent = s.get("agent_name", "Unknown Agent")
        if arm == "full":
            lines.append(f"Step {n} - {agent}: {_full_content(s)}")
        elif arm == "outmeta":
            lines.append(f"Step {n} - {agent} [{_finish_reason(s)}]: {output_text(s)}")
        elif arm == "outonly":
            lines.append(output_text(s))
        elif arm == "metaonly":
            lines.append(f"Step {n} - {agent} [{_finish_reason(s)}]: ")
        elif arm == "outmeta_tools":
            tl = s.get("tool_logs")
            tail = f"\nTOOL: {json.dumps(tl, ensure_ascii=True)}" if tl else ""
            lines.append(f"Step {n} - {agent} [{_finish_reason(s)}]: {output_text(s)}{tail}")
        else:
            raise ValueError(f"unknown arm: {arm}")
    return "\n".join(lines)


if __name__ == "__main__":
    import statistics as st
    from pathlib import Path
    DATA = Path(__file__).resolve().parent / "data" / "data"
    dirs = sorted(p.parent for p in DATA.rglob("trace_metadata.json"))
    print(f"{len(dirs)} traces\n")
    totals = {a: 0 for a in ARMS}
    for d in dirs:
        sr = json.loads((d / "step_records.json").read_text(encoding="utf-8"))
        for a in ARMS:
            totals[a] += len(serialize(sr, a))
    for a in ARMS:
        print(f"{a:<15} {totals[a]/1e6:8.2f}M chars  {100*totals[a]/totals['full']:6.2f}% of full")
    sr = json.loads((dirs[0] / "step_records.json").read_text(encoding="utf-8"))
    print(f"\n--- arm diff on {dirs[0].name}, step 1 ---")
    for a in ARMS:
        print(f"\n[{a}] {serialize(sr, a).splitlines()[0][:240]}")
