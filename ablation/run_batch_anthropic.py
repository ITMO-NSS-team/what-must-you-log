#!/usr/bin/env python
"""Run the strong-judge arms on Claude Opus 5.5 through the Message Batches API.

Added 2026-10-28, after Antigravity dropped Gemini 3.1 Pro (High) and left `g31p-raw` at 79/117.
Same faithfulness contract as `run_judge.py`: the prompt is TRAIL's `get_prompt()` and the trace
string comes from `run_judge.build_trace_string`, so only the backbone differs from the g31p rows.
Outputs use the layout `calculate_scores.py` and `pairs.py` expect: one file per trace holding the
model's text, plus `_usage.jsonl`, `_calls.jsonl`, `_responses.jsonl` and `_runs.jsonl`.

  python ablation/run_batch_anthropic.py count   [arms...]   # free token count, prints the cost
  python ablation/run_batch_anthropic.py submit  [arms...]   # one batch per arm, id in _batch.json
  python ablation/run_batch_anthropic.py collect [arms...]   # writes results once a batch has ended

Opus 5.5 takes no temperature and cannot disable thinking. Effort is set to high to match Pro High,
so the rows are sampled, and `opus-minimal-r2` measures this judge's own floor.
"""
import hashlib, json, os, platform, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_judge import BENCH, ROOT, SPLIT_DIR, build_trace_string, get_prompt

import anthropic

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000              # thinking counts against it; Pro's 16k cap was hit by no trace
CONTEXT = 1_000_000
PRICE_IN, PRICE_OUT = 2.0, 10.0  # $/MTok, Batch API (half of $4 / $20)

ARMS = {
    "opus-minimal":    ("C0+C1+C2+C5", None),
    "opus-minimal-r2": ("C0+C1+C2+C5", None),
    "opus-full":       ("C0+C1+C2+C3+C4+C5+C6+C7+C8", None),
    "opus-ctxfull":    ("C0+C1+C2+C5+C6", 0),
}


def requests_for(arm):
    config, trunc_ctx = ARMS[arm]
    for f in sorted((BENCH / SPLIT_DIR["GAIA"]).glob("*.json")):
        yield f, get_prompt(build_trace_string(f, config, trunc_ctx))


def params(prompt):
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}]}


def count(client, arms):
    total = 0.0
    for arm in arms:
        items = list(requests_for(arm))
        n = lambda it: client.messages.count_tokens(
            model=MODEL, messages=[{"role": "user", "content": it[1]}]).input_tokens
        with ThreadPoolExecutor(4) as ex:
            toks = list(ex.map(n, items))
        over = sum(t > CONTEXT - MAX_TOKENS for t in toks)
        fit = sum(t for t in toks if t <= CONTEXT - MAX_TOKENS)
        cost_in = fit / 1e6 * PRICE_IN
        cost_out = (len(toks) - over) * 5000 / 1e6 * PRICE_OUT     # assumption: ~5k out per trace
        total += cost_in + cost_out
        out = ROOT / "results" / arm
        out.mkdir(parents=True, exist_ok=True)
        (out / "_count.json").write_text(json.dumps(
            {f.name: t for (f, _), t in zip(items, toks)}, indent=0))
        print(f"{arm:<17} in={fit/1e6:6.2f}M  max={max(toks)/1e3:.0f}k  over-context={over}  "
              f"~${cost_in:.1f} in + ~${cost_out:.1f} out", flush=True)
    print(f"total ~${total:.0f} (output at an assumed 5k tokens per trace)")


def submit(client, arms):
    for arm in arms:
        out = ROOT / "results" / arm
        out.mkdir(parents=True, exist_ok=True)
        if (out / "_batch.json").exists():
            print(f"{arm}: already submitted ({json.loads((out / '_batch.json').read_text())['id']})")
            continue
        counts = json.loads((out / "_count.json").read_text())
        reqs, cle = [], []
        for f, prompt in requests_for(arm):
            if (out / f.name).exists():
                continue
            if counts[f.name] > CONTEXT - MAX_TOKENS:
                (out / f.name).write_text("Context window exceeded. No output generated.")
                cle.append(f.name)
                continue
            reqs.append({"custom_id": f.stem, "params": params(prompt)})
        b = client.messages.batches.create(requests=reqs)
        sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()[:16]
        rec = {"id": b.id, "arm": arm, "config": ARMS[arm], "model": MODEL, "effort": EFFORT,
               "max_tokens": MAX_TOKENS, "n_requests": len(reqs), "cle_precheck": cle,
               "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "sha256_16": {"trail_run_eval.py": sha(BENCH / "run_eval.py"),
                             "serialize.py": sha(Path(__file__).parent / "serialize.py"),
                             "run_judge.py": sha(Path(__file__).parent / "run_judge.py"),
                             "run_batch_anthropic.py": sha(__file__)},
               "python": platform.python_version(), "anthropic": anthropic.__version__}
        (out / "_batch.json").write_text(json.dumps(rec, indent=1))
        with (out / "_runs.jsonl").open("a") as fh:
            fh.write(json.dumps({"event": "submit", **rec}) + "\n")
        print(f"{arm}: batch {b.id}, {len(reqs)} requests, {len(cle)} over context", flush=True)


def collect(client, arms):
    for arm in arms:
        out = ROOT / "results" / arm
        rec = json.loads((out / "_batch.json").read_text())
        b = client.messages.batches.retrieve(rec["id"])
        if b.processing_status != "ended":
            print(f"{arm}: {b.processing_status} {b.request_counts}")
            continue
        done = errs = 0
        for r in client.messages.batches.results(rec["id"]):
            name = r.custom_id + ".json"
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "file": name, "result": r.result.type}
            if r.result.type == "succeeded":
                m = r.result.message
                text = "".join(c.text for c in m.content if c.type == "text") or "No output produced"
                (out / name).write_text(text)
                u = m.usage
                row.update(status="ok", stop_reason=m.stop_reason, in_=u.input_tokens,
                           out=u.output_tokens, response_id=m.id, response_model=m.model,
                           out_chars=len(text))
                with (out / "_usage.jsonl").open("a") as fh:
                    fh.write(json.dumps({"file": name, "in": u.input_tokens,
                                         "out": u.output_tokens}) + "\n")
                with (out / "_responses.jsonl").open("a") as fh:
                    fh.write(json.dumps({"file": name, "response": m.model_dump()},
                                        default=str) + "\n")
                done += 1
            else:
                row.update(status="error", error=str(getattr(r.result, "error", ""))[:2000])
                errs += 1
            with (out / "_calls.jsonl").open("a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
        with (out / "_runs.jsonl").open("a") as fh:
            fh.write(json.dumps({"event": "collect", "id": rec["id"], "ok": done, "errors": errs,
                                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        print(f"{arm}: {done} ok, {errs} errors", flush=True)


if __name__ == "__main__":
    cmd, arms = sys.argv[1], sys.argv[2:] or list(ARMS)
    client = anthropic.Anthropic(max_retries=5)
    {"count": count, "submit": submit, "collect": collect}[cmd](client, arms)
