"""Convert JSON/JSONL run observations to a long, provenance-preserving table."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd

COLUMNS = ['run', 'source', 'record', 'step', 'metric', 'value']

def flatten(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f'{prefix}.{key}' if prefix else str(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from flatten(child, f'{prefix}[{i}]')
    else:
        yield prefix, value

def logs_to_table(directory):
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f'Not a run directory: {root}')
    rows = []
    for path in sorted(root.rglob('*')):
        if path.suffix not in {'.json', '.jsonl'} or not path.is_file():
            continue
        try:
            if path.suffix == '.jsonl':
                records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            else:
                data = json.loads(path.read_text())
                records = data if isinstance(data, list) else [data]
        except (ValueError, OSError, UnicodeError) as error:
            raise ValueError(f'{path}: {error}') from error
        for index, record in enumerate(records):
            step = record.get('step') if isinstance(record, dict) else None
            for metric, value in flatten(record):
                if isinstance(value, (int, float)) and not isinstance(value, bool) and metric != 'step':
                    rows.append([str(path.parent.relative_to(root)) or '.', str(path.relative_to(root)), index, step, metric, float(value)])
    result = pd.DataFrame(rows, columns=COLUMNS)
    result['step'] = result['step'].astype('Int64')
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--out', required=True, help='CSV or Parquet output; never point into input logs')
    args = parser.parse_args()
    table = logs_to_table(args.directory)
    output = Path(args.out)
    if output.resolve().is_relative_to(Path(args.directory).resolve()):
        parser.error('--out must be outside the input directory to preserve source logs')
    if output.suffix not in {'.csv', '.parquet'}:
        parser.error('--out must end in .csv or .parquet')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == '.csv':
        table.to_csv(output, index=False)
    else:
        table.to_parquet(output, index=False)
    print(f'rows={len(table)} sources={table.source.nunique()} metrics={table.metric.nunique()}')
    print(f'wrote {output}')

if __name__ == '__main__':
    main()
