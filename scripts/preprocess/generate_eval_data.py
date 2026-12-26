#!/usr/bin/env python3
"""Render a reproducible held-out sample for new CRAFT evaluations."""

import argparse
import json
import random
from pathlib import Path

if __package__:
    from . import generate_grpo_data as grpo
else:
    import generate_grpo_data as grpo

BENCHMARKS = ('hotpotqa', 'musique', '2wiki')


def prepare(dataset, raw_dir, output_dir, versions, count, seed):
    rows = grpo.load_raw_dataset(raw_dir / dataset, split='dev')
    if not 0 < count <= len(rows):
        raise ValueError(f'{dataset}: requested {count} examples from {len(rows)} dev records')
    selected = random.Random(seed).sample(rows, count)
    if len({row['id'] for row in selected}) != count:
        raise ValueError(f'{dataset}: sampled IDs must be unique')

    templates = grpo.load_templates()
    with grpo.staged_outputs(output_dir) as staging:
        for version in versions:
            path = staging / f'{dataset}_{count}_{version}.jsonl'
            with path.open('w', encoding='utf-8') as out:
                for row in selected:
                    record = grpo.apply_template({**row, "dataset": dataset}, templates[version], version)
                    record['prompt'] = record.pop('messages')
                    record['sampling_seed'] = seed
                    record['source_split'] = 'dev'
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
    for version in versions:
        path = output_dir / f'{dataset}_{count}_{version}.jsonl'
        print(f'{dataset} dev, seed {seed}: wrote {count} records to {path}')


def main():
    data_dir = grpo.get_project_root() / 'data'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=data_dir / 'raw')
    parser.add_argument('--output-dir', type=Path, default=data_dir / 'test')
    parser.add_argument('--datasets', nargs='+', choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument('--versions', nargs='+', choices=list(grpo.load_templates()), default=['v1'])
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.raw_dir, args.output_dir, args.versions, args.samples, args.seed)


if __name__ == '__main__':
    main()
