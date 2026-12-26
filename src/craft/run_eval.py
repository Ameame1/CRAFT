#!/usr/bin/env python3
"""Evaluate one dataset using an OpenAI-compatible CRAFT inference server."""

import argparse
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.eval import Evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-name', default='eval')
    parser.add_argument('--dataset', '-d', help='hotpotqa, musique, 2wiki or an evaluation JSONL path')
    parser.add_argument('--version', '-v', '--template_version', '--template-version',
                        dest='template_version', choices=['v1', 'v2', 'v3', 'v4', 'v5'])
    parser.add_argument('--model', '-m', help='Exact model ID served by vLLM')
    parser.add_argument('--cuda-devices', '-c')
    parser.add_argument('--runs', type=int, default=1, help='Inference passes over the same samples')
    parser.add_argument('--output-dir', help='New result directory, relative to project root or absolute')
    args = parser.parse_args()
    if args.cuda_devices is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_devices
    if args.runs < 1:
        parser.error('--runs must be positive')

    evaluator = Evaluator(config_name=args.config_name, project_root=project_root)
    evaluator.run(
        dataset=args.dataset, template_version=args.template_version, model=args.model,
        runs=args.runs, output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()
