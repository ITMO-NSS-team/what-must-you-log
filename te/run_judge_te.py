#!/usr/bin/env python
"""Run the TraceElephant all-at-once judge over the TraceElephant release.

Faithfulness contract, same as the TRAIL harness in ../ablation/run_judge.py:
  * The prompt is TraceElephant's own `_build_all_at_once_prompt`, imported from their
    `lib/utils.py` and never edited, wrapped in the same system message their `all_at_once` uses.
  * Every other field their builder consumes (task_instruction, ground_truth, tests_status,
    agent_system_intro) is passed exactly as their loader passes it.
  * Arms change ONLY the chat_content string; the prompt is byte-identical across arms.

What is deliberately NOT reproduced: their full -> truncate_middle -> summarise fallback chain.
A trace that does not fit is recorded as a context-window failure and scored as a miss, the same
convention the TRAIL runs use. That is why the `full` arm here is a faithful reimplementation of
their prompt rather than a reproduction of their published number.
"""
import argparse, importlib.util, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data" / "data"
TE_UTILS = (ROOT / "external/TraceElephant/code/trace_locate/lib/utils.py")
SYSTEM_MSG = "You are a helpful assistant skilled in analyzing conversations."

_spec = importlib.util.spec_from_file_location("te_utils", TE_UTILS)
_m = importlib.util.module_from_spec(_spec)
sys.modules["te_utils"] = _m
_spec.loader.exec_module(_m)
build_prompt = _m._build_all_at_once_prompt

sys.path.insert(0, str(HERE))
from serialize_te import serialize, ARMS

_lock = threading.Lock()


def load_env(path):
    for line in Path(path).read_text().splitlines():
        line = line.strip().rstrip("\r")
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        # Values in .env may be quoted; the quotes are not part of the value.
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def trace_dirs():
    return sorted((p.parent for p in DATA.rglob("trace_metadata.json")), key=lambda d: d.name)


def stratified(dirs, k, seed=17):
    """k traces, proportionally across the five run directories, deterministic."""
    import random
    by_split = {}
    for d in dirs:
        by_split.setdefault(d.parent.name, []).append(d)
    picked = []
    for split, ds in sorted(by_split.items()):
        n = max(1, round(k * len(ds) / len(dirs)))
        picked += random.Random(seed).sample(sorted(ds, key=lambda p: p.name), min(n, len(ds)))
    return sorted(picked, key=lambda p: p.name)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="outmeta", choices=ARMS)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="stratified subset of N traces")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning", default="low", choices=["high", "medium", "low", "none", "default"])
    ap.add_argument("--max-input-tokens", type=int, default=900_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if (ROOT / ".env").is_file():
        load_env(ROOT / ".env")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))

    tag = args.out or f"te-{args.arm}"
    outdir = ROOT / "results" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    usage_log = outdir / "_usage.jsonl"

    dirs = trace_dirs()
    if args.sample:
        dirs = stratified(dirs, args.sample)
    todo = [d for d in dirs if not (outdir / f"{d.name}.txt").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(dirs)} traces; {len(todo)} to run -> {outdir}", flush=True)

    totals = {"in": 0, "out": 0, "done": 0, "skipped": 0, "failed": 0}

    def work(d):
        md = json.loads((d / "trace_metadata.json").read_text(encoding="utf-8"))
        sr = json.loads((d / "step_records.json").read_text(encoding="utf-8"))
        chat_content = serialize(sr, args.arm)
        prompt = build_prompt(md.get("task_instruction", ""), md.get("ground_truth", ""),
                              chat_content, md.get("tests_status", None),
                              md.get("agent_system_intro", ""))
        if len(prompt) // 4 > args.max_input_tokens:
            (outdir / f"{d.name}.txt").write_text("Context window exceeded. No output generated.")
            with _lock:
                totals["skipped"] += 1
                print(f"  CLE  {d.name} (~{len(prompt)//4:,} tok)", flush=True)
            return
        params = dict(model=args.model, temperature=0.0, max_tokens=4096,
                      messages=[{"role": "system", "content": SYSTEM_MSG},
                                {"role": "user", "content": prompt}])
        if args.reasoning not in ("none", "default"):
            params["extra_body"] = {"reasoning": {"effort": args.reasoning}}
        for attempt in range(4):
            try:
                r = client.chat.completions.create(**params)
                if getattr(r, "choices", None) is None:
                    err = str(getattr(r, "error", "") or "")
                    if "token count exceeds" in err or "context" in err.lower():
                        (outdir / f"{d.name}.txt").write_text("Context window exceeded. No output generated.")
                        with _lock:
                            totals["skipped"] += 1
                            print(f"  CLE  {d.name} (provider)", flush=True)
                        return
                    raise RuntimeError(err[:200] or "empty choices")
                text = r.choices[0].message.content or "No output produced"
                (outdir / f"{d.name}.txt").write_text(text)
                u = r.usage
                with _lock:
                    totals["in"] += u.prompt_tokens; totals["out"] += u.completion_tokens
                    totals["done"] += 1
                    usage_log.open("a").write(json.dumps(
                        {"trace": d.name, "in": u.prompt_tokens, "out": u.completion_tokens}) + "\n")
                    if totals["done"] % 20 == 0 or totals["done"] < 4:
                        print(f"  {totals['done']}/{len(todo)}  in={totals['in']:,} out={totals['out']:,}",
                              flush=True)
                return
            except Exception as e:
                msg = str(e)
                if "context" in msg.lower() and "length" in msg.lower():
                    (outdir / f"{d.name}.txt").write_text("Context window exceeded. No output generated.")
                    with _lock:
                        totals["skipped"] += 1
                        print(f"  CLE  {d.name} (server)", flush=True)
                    return
                if attempt == 3:
                    with _lock:
                        totals["failed"] += 1
                        print(f"  FAIL {d.name}: {msg[:160]}", flush=True)
                    return
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    cost = totals["in"] / 1e6 * 0.30 + totals["out"] / 1e6 * 2.50
    print(f"\ndone={totals['done']} cle={totals['skipped']} failed={totals['failed']} "
          f"in={totals['in']:,} out={totals['out']:,} est_cost=${cost:.3f} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
