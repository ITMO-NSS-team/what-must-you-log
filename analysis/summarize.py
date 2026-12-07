"""Report TRAIL location accuracy, joint accuracy and weighted category F1."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def load():
    runs = defaultdict(dict)
    with (ROOT / 'data/trail_gaia.csv').open() as stream:
        for row in csv.DictReader(stream):
            runs[row['run']][row['trace_id']] = row
    return runs


def category_f1(rows):
    counts = [[0, 0, 0] for _ in range(21)]
    for row in rows:
        for (gold, pred), bucket in zip(zip(row['gold_categories'], row['predicted_categories']), counts):
            bucket[0] += gold == '1'
            bucket[1] += pred == '1'
            bucket[2] += gold == pred == '1'
    support = sum(gold for gold, _, _ in counts)
    return sum(gold * 2 * hits / (gold + pred) for gold, pred, hits in counts if gold) / support if support else 0.0


def summarize(run):
    rows = list(run.values())
    parsed = [r for r in rows if r['status'] == 'parsed']
    return (len(parsed), len(rows), mean(float(r['location_accuracy']) for r in parsed),
            mean(float(r['location_accuracy']) for r in rows),
            mean(float(r['joint_accuracy']) for r in rows), category_f1(parsed))


def paired(a, b, mode):
    if mode == 'zero' and a.keys() != b.keys():
        raise ValueError('Zero-filled comparisons require the same cohort in both runs.')
    ids = sorted(a.keys() & b.keys())
    if mode == 'parsed':
        ids = [i for i in ids if a[i]['status'] == b[i]['status'] == 'parsed']
    if not ids:
        raise ValueError('No paired traces.')
    diffs = [float(a[i]['location_accuracy']) - float(b[i]['location_accuracy']) for i in ids]
    rng = random.Random(0)
    draws = sorted(sum(diffs[rng.randrange(len(ids))] for _ in ids) / len(ids) for _ in range(20000))
    return len(ids), mean(diffs), draws[500], draws[19500]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', nargs=2, metavar=('RUN_A', 'RUN_B'))
    parser.add_argument('--mode', choices=['parsed', 'zero'], default='parsed')
    args = parser.parse_args()
    runs = load()
    if args.compare:
        for name in args.compare:
            if name not in runs:
                parser.error(f'Unknown run {name}. Run without arguments to list configurations.')
        n, delta, lo, hi = paired(*(runs[name] for name in args.compare), args.mode)
        print(f'{args.compare[0]} minus {args.compare[1]} ({args.mode}, n={n}): {delta:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    else:
        print('Run                     Parsed / total   Loc (parsed)  Loc (zero)  Joint (zero)  Category F1')
        for name, run in runs.items():
            parsed, n, loc, zero, joint, f1 = summarize(run)
            print(f'{name:24s} {parsed:3d} / {n:<3d}       {loc:.3f}        {zero:.3f}       {joint:.3f}         {f1:.3f}')


if __name__ == '__main__':
    main()
