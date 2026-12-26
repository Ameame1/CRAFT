#!/usr/bin/env python3
"""Evaluate a served v1 checkpoint and audit the completed traces."""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rewards.craft_rewards import LOCAL_JUDGE_MODEL


def evaluate(dataset, directory, model, runs, judge_model, judge_url):
    """Use the public answer, offline judge and aggregation entry points."""
    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)

    run('src/craft/run_eval.py', '--dataset', dataset, '--version', 'v1',
        '--model', model, '--runs', runs, '--output-dir', directory)
    for index in range(1, runs + 1):
        target = directory if runs == 1 else directory / f'run_{index:02d}'
        run('scripts/eval/faithfulness_eval.py', '--predictions', target / 'results.jsonl',
            '--template-version', 'v1', '--judge-mode', 'local', '--judge-model', judge_model,
            '--judge-url', judge_url, '--output', target / 'faithfulness.json')
    if runs > 1:
        run('scripts/eval/aggregate_faithfulness.py', directory)


def main(label='rs_craft_7b_v1'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.getenv('MODEL'), help='Exact checkpoint ID served by vLLM')
    parser.add_argument('--datasets', nargs='+', default=['hotpotqa', 'musique', '2wiki'],
                        help='Benchmark names or v1 evaluation JSONL paths')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--judge-model', default=LOCAL_JUDGE_MODEL)
    parser.add_argument('--judge-url', default=os.getenv('LOCAL_JUDGE_URL', 'http://localhost:8000/v1'))
    args = parser.parse_args()
    if not args.model or args.runs < 1:
        parser.error('Supply --model or MODEL and a positive run count')
    names = [Path(dataset).stem for dataset in args.datasets]
    if len(names) != len(set(names)) or any(name in ('', '.', '..') for name in names):
        parser.error('Each dataset must have a distinct filename or benchmark name')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = ROOT / (args.output_dir or f'data/results/{label}_{stamp}')
    output.mkdir(parents=True, exist_ok=False)
    for name, dataset in zip(names, args.datasets, strict=True):
        evaluate(dataset, output / name, args.model, args.runs, args.judge_model, args.judge_url)
    print(f'Completed answer and faithfulness evaluations in {output}')


if __name__ == '__main__':
    main()
