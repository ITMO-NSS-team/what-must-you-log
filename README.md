# What Must You Log? Decision-Sufficient Trace Signals for Agent Failure Attribution

Grigorii Barakhsin and Anna Kalyuzhnaya · *Who Verifies the Agents?*, NeurIPS 2026.

Which fields of an agent trace does a judge need to locate a failure? On the 117 GAIA traces in TRAIL, step identifiers, span kind, status and agent outputs used 2.33% of raw tokens. MiniMax-M3 located failures more accurately with those fields than with full structured traces. For Gemini 2.5 Flash, Gemini 3.1 Pro and Claude Opus 5.5, the paired intervals included both gains and losses. [Workshop paper](paper/main.pdf)

## Reproduce the TRAIL results

From the repository root, run these commands with Python 3.10 or later. They read the included scores and use only the standard library.

```bash
python analysis/summarize.py
python analysis/summarize.py --compare cand-C0125-GAIA full-structured-GAIA
python analysis/summarize.py --compare g31p-minimal g31p-ctxfull --mode zero
```

The first command reports location accuracy for parsed outputs and with failures counted as zero, plus joint accuracy and weighted category F1. For Gemini 2.5 Flash, the minimal and full structured configurations score **0.390 and 0.381** on zero-filled location accuracy. The paired comparison uses the 106 traces both configurations parsed and gives **+0.024** (95% bootstrap interval **−0.056 to +0.103**).

Each row of [the score file](data/trail_gaia.csv) represents one trace in one run. The two 21-bit category vectors follow the label order in [the scorer](ablation/score.py). Failed outputs have empty vectors. Category F1 uses parsed outputs, following the paper's scorer. The Pro full-context run has one missing output and one parse failure. The zero-filled analysis includes all 117 traces. [Camera-ready follow-up statistics](results/strong_judges_verified.json)

## TraceElephant and AEGIS

```bash
python te/stats_te.py
```

This recomputes paired step-accuracy differences from the saved step predictions. On 219 traces, restoring identifiers, agent names and status to the same outputs raised step accuracy from 6.85% to 30.14%. The AEGIS results report separate measures for identifying the faulty agent and classifying the error type. [TraceElephant results](results/te_stats.json) · [AEGIS results](results/ae_stats.json)

## Run the evaluation code on source data

The repository includes the field serializers, inference runners and scoring code for all three benchmarks. The offline analyses above use derived records. To run new judgments or score original completions, obtain the source data under the respective benchmark's terms.

| Benchmark | Local paths used by the runners |
| --- | --- |
| [TRAIL](https://huggingface.co/datasets/PatronusAI/TRAIL) | Place the benchmark under `trail/benchmarking/`, including the upstream prompt, scorer, annotations and data. The study used [revision 0ffbed9](https://github.com/quyk67uet/trail-benchmark/tree/0ffbed9db859b4a66250dc783fa4dccf86869595). |
| [TraceElephant](https://github.com/TraceElephant/TraceElephant) | Place its source checkout under `external/TraceElephant/` and extract [its data archive](https://huggingface.co/datasets/TraceElephant/TraceElephant) so trace directories sit below `te/data/data/`. |
| [AEGIS](https://github.com/kfq20/AEGIS) | Place the source checkout under `external/AEGIS/` and the revision-specific evaluation file at `aegis/data/aegis_18fecc56.jsonl`. |

For new TRAIL runs, install the optional dependencies with `python -m pip install -r requirements.txt`. The OpenRouter runner reads `OPENROUTER_API_KEY` from the environment. The separate Claude batch runner uses the Anthropic Python client and `ANTHROPIC_API_KEY`. New judgments incur provider charges. The original trace text and free-form completions are excluded from this release.

With TRAIL installed, export a full-cohort run from its saved completions with `python analysis/export_scores.py --complete-cohort path/to/run > scores.csv`. Omit `--complete-cohort` for deliberately sampled subsets.

The paper reports additional analyses in its appendix. [Corpus sizes](results/corpora.json), [field volumes](results/component_volumes.json), [chance baselines](results/matched_loc_chance.json) and [the context ablation](results/ctx_ladder.json) are available as machine-readable tables. [Camera-ready LaTeX source](paper/main.tex)

[Run settings](results/run_settings.json) map the saved run names to models and field configurations. In the TRAIL data, `cand-C0125-GAIA` is the minimal Flash run, `mm-` denotes MiniMax-M3, `g31p-` denotes Gemini 3.1 Pro and `opus-` denotes Claude Opus 5.5.
