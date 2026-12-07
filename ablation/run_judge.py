#!/usr/bin/env python
"""Run a judge over TRAIL traces.

Faithfulness contract:
  * The prompt is TRAIL's own `get_prompt()`, imported from their `run_eval.py`. Never edited.
  * The `raw` config reproduces TRAIL's `process_file` exactly: the whole trace JSON file is
    passed as the trace string.
  * Ablation configs change ONLY the trace string; the prompt is byte-identical across configs.
Outputs one file per trace, named as the trace file, containing the model's raw text: the layout
`calculate_scores.py` expects.
"""
import argparse, importlib.util, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "trail" / "benchmarking"

# --- import TRAIL's get_prompt() verbatim -------------------------------------------------
spec = importlib.util.spec_from_file_location("trail_run_eval", BENCH / "run_eval.py")
_m = importlib.util.module_from_spec(spec)
sys.modules["trail_run_eval"] = _m
spec.loader.exec_module(_m)
get_prompt = _m.get_prompt

SPLIT_DIR = {"GAIA": "data/GAIA", "SWE Bench": "data/SWE Bench"}

def load_env(path):
    for line in Path(path).read_text().splitlines():
        line = line.strip().rstrip("\r")
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

_lock = threading.Lock()

def build_trace_string(path: Path, config: str, trunc_ctx: int = None,
                       trunc: int = None) -> str:
    if config == "raw":
        return path.read_text()                    # TRAIL's exact baseline
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from serialize import serialize
    from serialize import DEFAULT_TRUNC
    return serialize(json.loads(path.read_text()), config,
                     trunc=DEFAULT_TRUNC if trunc is None else trunc, trunc_ctx=trunc_ctx)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="GAIA", choices=list(SPLIT_DIR))
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--config", default="raw")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning", default="high", choices=["high", "medium", "low", "none"])
    # TRAIL's own harness uses 8000. That is enough for gemini at low effort but not for a
    # high-reasoning backbone: 2 of 20 pilot traces hit the cap, and a truncated answer is an
    # unparseable one, which would silently penalise whichever arm makes the judge most verbose.
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--max-input-tokens", type=int, default=900_000,
                    help="skip traces above this; mirrors TRAIL's context-window failure mode")
    ap.add_argument("--sample", type=int, default=0,
                    help="run a fixed random subset of N traces (seeded, so configs align)")
    ap.add_argument("--sample-seed", type=int, default=17)
    ap.add_argument("--trunc", type=int, default=None,
                    help="character clip for every field; 0 keeps them whole. On a configuration "
                         "without input.value this lifts the clip on output.value alone, which is "
                         "how the outputs result is tested at full length.")
    ap.add_argument("--trunc-context", type=int, default=None, dest="trunc_context",
                    help="override the character clip for input.value only; 0 keeps the whole "
                         "field. Everything else stays at serialize.DEFAULT_TRUNC, so an arm run "
                         "with this differs from its counterpart in exactly one quantity.")
    ap.add_argument("--out", default=None)
    # Added for the Antigravity rows (g31p-*, 2026-10-03). Both default off, so earlier runs
    # reproduce byte for byte. --log-detail writes per-call records (finish reason, reasoning
    # tokens, latency, every failed attempt) and the full response; --retry-empty treats an empty
    # completion as a failed attempt instead of writing "No output produced", so a later pass
    # retries it.
    ap.add_argument("--log-detail", action="store_true")
    ap.add_argument("--retry-empty", action="store_true")
    # Egress failures (Google's location gate, proxy down, credential on cooldown) are rejected only
    # after the whole prompt is uploaded, and the 4 retries upload it again each time: 2.8 GB of
    # failed uploads on 3-7 Oct. With N > 0 such errors are not retried, and the pass stops after N
    # in a row, so a metered proxy pays for a few prompts, not the arm. Off by default.
    ap.add_argument("--abort-on-egress", type=int, default=0, metavar="N")
    args = ap.parse_args()

    if (ROOT / ".env").is_file():
        load_env(ROOT / ".env")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))

    tag = args.out or f"{args.model.split('/')[-1]}__{args.config}-{args.split}"
    outdir = ROOT / "results" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    usage_log = outdir / "_usage.jsonl"
    calls_log = outdir / "_calls.jsonl"          # --log-detail: one record per attempt
    resp_log = outdir / "_responses.jsonl"       # --log-detail: full response per success

    def detail(path, rec):
        if args.log_detail:
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **rec}
            with _lock:
                with path.open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    files = sorted((BENCH / SPLIT_DIR[args.split]).glob("*.json"))
    if args.sample:
        import random as _r
        files = sorted(_r.Random(args.sample_seed).sample(files, min(args.sample, len(files))))
    todo = [f for f in files if not (outdir / f.name).exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(files)} traces in {args.split}; {len(todo)} to run -> {outdir}", flush=True)

    totals = {"in": 0, "out": 0, "done": 0, "skipped": 0, "failed": 0}
    if args.log_detail:
        import hashlib, platform
        sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()[:16]
        run_rec = {"event": "start", "argv": sys.argv[1:], "args": vars(args),
                   "base_url": str(client.base_url), "n_files": len(files), "n_todo": len(todo),
                   "sha256_16": {"trail_run_eval.py": sha(BENCH / "run_eval.py"),
                                 "serialize.py": sha(Path(__file__).parent / "serialize.py"),
                                 "run_judge.py": sha(__file__)},
                   "python": platform.python_version()}
        detail(outdir / "_runs.jsonl", run_rec)

    EGRESS = ("User location is not supported", "auth_unavailable", "proxyconnect", "model_cooldown",
              "Connection error", "daily-cloudcode-pa")
    egress = {"streak": 0, "abort": False}

    def work(f: Path):
        if egress["abort"]:
            return
        trace = build_trace_string(f, args.config, args.trunc_context, args.trunc)
        approx = len(trace) // 4
        if approx > args.max_input_tokens:
            (outdir / f.name).write_text("Context window exceeded. No output generated.")
            with _lock:
                totals["skipped"] += 1
                print(f"  CLE  {f.name} (~{approx:,} tok)", flush=True)
            detail(calls_log, {"file": f.name, "status": "cle_precheck", "approx_in": approx})
            return
        params = dict(model=args.model,
                      messages=[{"role": "user", "content": get_prompt(trace)}],
                      max_tokens=args.max_tokens, temperature=0.0)
        if args.reasoning != "none":
            params["extra_body"] = {"reasoning": {"effort": args.reasoning}}
        for attempt in range(4):
            if egress["abort"]:
                return
            t_call = time.time()
            try:
                r = client.chat.completions.create(**params)
                if getattr(r, "choices", None) is None:
                    # provider returned a bare error object (e.g. 400 context overflow)
                    err = str(getattr(r, "error", "") or "")
                    if "token count exceeds" in err or "context" in err.lower():
                        (outdir / f.name).write_text("Context window exceeded. No output generated.")
                        with _lock:
                            totals["skipped"] += 1
                            print(f"  CLE  {f.name} (provider: input exceeds context)", flush=True)
                        detail(calls_log, {"file": f.name, "attempt": attempt, "status": "cle_provider",
                                           "approx_in": approx, "error": err[:2000]})
                        return
                    raise RuntimeError(err[:200] or "empty choices")
                ch = r.choices[0]
                if args.retry_empty and not ch.message.content:
                    raise RuntimeError(f"empty content (finish_reason={ch.finish_reason})")
                text = ch.message.content or "No output produced"
                (outdir / f.name).write_text(text)
                u = r.usage
                ctd = getattr(u, "completion_tokens_details", None)
                detail(calls_log, {"file": f.name, "attempt": attempt, "status": "ok",
                                   "latency_s": round(time.time() - t_call, 2), "approx_in": approx,
                                   "prompt_chars": len(params["messages"][0]["content"]),
                                   "in": u.prompt_tokens, "out": u.completion_tokens,
                                   "reasoning": getattr(ctd, "reasoning_tokens", None) if ctd else None,
                                   "finish_reason": ch.finish_reason,
                                   "native_finish_reason": getattr(ch, "native_finish_reason", None),
                                   "response_model": r.model, "response_id": r.id,
                                   "out_chars": len(text)})
                detail(resp_log, {"file": f.name, "response": r.model_dump()})
                with _lock:
                    egress["streak"] = 0
                with _lock:
                    totals["in"] += u.prompt_tokens; totals["out"] += u.completion_tokens
                    totals["done"] += 1
                    usage_log.open("a").write(json.dumps(
                        {"file": f.name, "in": u.prompt_tokens, "out": u.completion_tokens}) + "\n")
                    print(f"  ok   {f.name}  in={u.prompt_tokens:,} out={u.completion_tokens:,}"
                          f"  [{totals['done']}/{len(todo)}]", flush=True)
                return
            except Exception as e:
                msg = str(e)
                detail(calls_log, {"file": f.name, "attempt": attempt, "status": "error",
                                   "latency_s": round(time.time() - t_call, 2), "approx_in": approx,
                                   "error_type": type(e).__name__, "error": msg[:2000]})
                if "context" in msg.lower() and "length" in msg.lower():
                    (outdir / f.name).write_text("Context window exceeded. No output generated.")
                    with _lock:
                        totals["skipped"] += 1
                        print(f"  CLE  {f.name} (server)", flush=True)
                    return
                if args.abort_on_egress and any(k in msg for k in EGRESS):
                    with _lock:
                        egress["streak"] += 1; totals["failed"] += 1
                        if egress["streak"] >= args.abort_on_egress and not egress["abort"]:
                            egress["abort"] = True
                            print(f"  ABORT pass: {egress['streak']} egress errors in a row: {msg[:120]}", flush=True)
                    return
                if attempt == 3:
                    with _lock:
                        totals["failed"] += 1
                        print(f"  FAIL {f.name}: {msg[:160]}", flush=True)
                    return
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    print(f"\ndone={totals['done']} cle={totals['skipped']} failed={totals['failed']} "
          f"in={totals['in']:,} out={totals['out']:,} elapsed={time.time()-t0:.0f}s", flush=True)
    detail(outdir / "_runs.jsonl", {"event": "end", "totals": totals,
                                    "elapsed_s": round(time.time() - t0, 1)})

if __name__ == "__main__":
    main()
