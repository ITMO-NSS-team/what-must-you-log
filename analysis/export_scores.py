"""Export TRAIL GAIA run directories to the CSV format used by summarize.py."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ablation'))
from score import BENCH, score_dir


def vector(values):
    return ''.join(str(int(x)) for x in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    parser.add_argument('--complete-cohort', action='store_true',
                        help='Include missing outputs for runs intended to cover all GAIA traces.')
    args = parser.parse_args()
    expected = {p.name for p in (BENCH / 'processed_annotations_gaia').glob('*.json')}
    if not expected:
        parser.error('No GAIA annotations found under trail/benchmarking.')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['run', 'trace_id', 'status', 'location_accuracy', 'joint_accuracy',
                     'gold_categories', 'predicted_categories'])
    for directory in args.run_dirs:
        if not directory.is_dir():
            parser.error(f'Missing run directory: {directory}')
        rows = score_dir(directory)
        if args.complete_cohort:
            missing = expected - {r['file'] for r in rows}
            for name in sorted(missing):
                writer.writerow([directory.name, Path(name).stem, 'missing', 0, 0, '', ''])
        for row in rows:
            writer.writerow([directory.name, Path(row['file']).stem,
                             'parsed' if row['parsed'] else 'unparsed', row['location_accuracy'],
                             row['joint_accuracy'], vector(row['y_true']), vector(row['y_pred'])])


if __name__ == '__main__':
    main()
