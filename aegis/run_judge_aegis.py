#!/usr/bin/env python
"""Run the AEGIS judge over the AEGIS evaluation set.

Faithfulness contract, same as the TRAIL harness in ../ablation/run_judge.py:
  * The prompt is AEGIS's own `evaluation/prompt_cot.txt`, read from their repo and never edited.
  * The request is shaped exactly as their `api_model.py:detect_anomalies_sync` shapes it: same
    system message, same temperature 0.0.
  * Arms change ONLY the conversation string; the prompt is byte-identical across arms.

One output file per record, named `{id}_{n}` where n is the 1-based encounter index of that id.
403 of the 600 ids are duplicated (same id, different conversation, different injection), so
keying on the bare id would silently overwrite 197 results. (AEGIS's own `--resume` path keys on
the bare id, which is worth knowing before trusting a resumed run of theirs.)
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AEGIS_REPO = (ROOT / "external/AEGIS")
# api_model.py hardcodes prompt_cot.txt, but that file asks for three prose sections while the
# system message it is sent with demands "valid JSON only", and their own parser does a bare
# json.loads on the reply, which prose defeats. prompt.txt is the one that agrees with both.
# Which of the two produced the published numbers is settled empirically, not assumed.
PROMPTS = {"cot": "prompt_cot.txt", "json": "prompt.txt"}
SYSTEM_MSG = "You are a precise JSON response generator. Always respond with valid JSON only."

sys.path.insert(0, str(HERE))
from serialize_aegis import serialize, ARMS

_lock = threading.Lock()


def load_env(path):
    for line in Path(path).read_text().splitlines():
        line = line.strip().rstrip("\r")
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        # Values in .env may be quoted; the quotes are not part of the value. An unstripped
        # OPENROUTER_BASE_URL yields a URL with literal quotes and every call dies as
        # "Connection error", which reads like a network fault rather than a config one.
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def load_records(path):
    recs = [json.loads(l, strict=False)
            for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, keyed = {}, []
    for r in recs:
        seen[r["id"]] = seen.get(r["id"], 0) + 1
        keyed.append((f'{r["id"]}_{seen[r["id"]]}', r))
    assert len({k for k, _ in keyed}) == len(recs), "output keys collide"
    return keyed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="native", choices=ARMS)
    ap.add_argument("--revision", default="18fecc56", help="AEGIS dataset commit")
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning", default="low", choices=["high", "medium", "low", "none", "default"],
                    help="'default' sends no reasoning field, matching AEGIS's own call verbatim")
    ap.add_argument("--max-input-tokens", type=int, default=900_000)
    ap.add_argument("--prompt", default="cot", choices=list(PROMPTS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if (ROOT / ".env").is_file():
        load_env(ROOT / ".env")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))

    prompt_path = AEGIS_REPO / "evaluation" / PROMPTS[args.prompt]
    prompt_template = prompt_path.read_text(encoding="utf-8")
    tag = args.out or f"aegis-{args.arm}-{args.revision}"
    outdir = ROOT / "results" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    usage_log = outdir / "_usage.jsonl"

    keyed = load_records(HERE / "data" / f"aegis_{args.revision}.jsonl")
    todo = [(k, r) for k, r in keyed if not (outdir / f"{k}.txt").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(keyed)} records; {len(todo)} to run -> {outdir}", flush=True)

    totals = {"in": 0, "out": 0, "done": 0, "skipped": 0, "failed": 0}

    def work(item):
        key, rec = item
        convo = serialize(rec, args.arm)
        if len(convo) // 4 > args.max_input_tokens:
            (outdir / f"{key}.txt").write_text("Context window exceeded. No output generated.")
            with _lock:
                totals["skipped"] += 1
            return
        params = dict(model=args.model, temperature=0.0,
                      messages=[{"role": "system", "content": SYSTEM_MSG},
                                {"role": "user", "content": prompt_template.format(conversation_text=convo)}])
        if args.reasoning not in ("none", "default"):
            params["extra_body"] = {"reasoning": {"effort": args.reasoning}}
        for attempt in range(4):
            try:
                r = client.chat.completions.create(**params)
                if getattr(r, "choices", None) is None:
                    err = str(getattr(r, "error", "") or "")
                    if "token count exceeds" in err or "context" in err.lower():
                        (outdir / f"{key}.txt").write_text("Context window exceeded. No output generated.")
                        with _lock:
                            totals["skipped"] += 1
                        return
                    raise RuntimeError(err[:200] or "empty choices")
                text = r.choices[0].message.content or "No output produced"
                (outdir / f"{key}.txt").write_text(text)
                u = r.usage
                with _lock:
                    totals["in"] += u.prompt_tokens; totals["out"] += u.completion_tokens
                    totals["done"] += 1
                    usage_log.open("a").write(json.dumps(
                        {"key": key, "in": u.prompt_tokens, "out": u.completion_tokens}) + "\n")
                    if totals["done"] % 25 == 0 or totals["done"] < 5:
                        print(f"  {totals['done']}/{len(todo)}  in={totals['in']:,} out={totals['out']:,}",
                              flush=True)
                return
            except Exception as e:
                msg = str(e)
                if "context" in msg.lower() and "length" in msg.lower():
                    (outdir / f"{key}.txt").write_text("Context window exceeded. No output generated.")
                    with _lock:
                        totals["skipped"] += 1
                    return
                if attempt == 3:
                    with _lock:
                        totals["failed"] += 1
                        print(f"  FAIL {key}: {msg[:160]}", flush=True)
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
