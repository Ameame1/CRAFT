#!/usr/bin/env python3
"""Join supplied assistant demonstrations to the same training prompts by ID.

Each demonstration JSONL record must contain id, template_version and assistant.
The assistant field contains the complete tagged response for that prompt.
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.sft_trainer import FORMAT_CHECKERS, validate_record


def records(path, version):
    seen = set()
    with path.open(encoding='utf-8') as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get('id')
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f'{path}:{index} missing or duplicate ID {key!r}')
            if row.get('template_version') != version:
                raise ValueError(f'{path}:{index} expected template {version}')
            seen.add(key)
            yield row


def prepare(prompts, demonstrations, output, version, count):
    if output.resolve() in (prompts.resolve(), demonstrations.resolve()):
        raise ValueError('Use a separate output path')
    responses = {row['id']: row.get('assistant') for row in records(demonstrations, version)}
    if count < 1 or len(responses) != count:
        raise ValueError(f'Expected {count} demonstrations, got {len(responses)}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temp = Path(directory) / output.name
        with temp.open('w', encoding='utf-8') as out:
            for prompt in records(prompts, version):
                key = prompt['id']
                if key not in responses:
                    raise ValueError(f'Missing demonstration for {key}')
                assistant = {'role': 'assistant', 'content': responses.pop(key)}
                row = {'id': key, 'template_version': version,
                       'messages': prompt['messages'] + [assistant]}
                validate_record(row, version, key)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
            if responses:
                raise ValueError(f'Unmatched demonstration for {next(iter(responses))}')
        temp.replace(output)
    print(f'Wrote {count} supervised {version} records to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demonstrations', type=Path, required=True)
    parser.add_argument('--version', choices=list(FORMAT_CHECKERS), default='v1')
    parser.add_argument('--samples', type=int, default=20000)
    parser.add_argument('--prompts', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    train = ROOT / 'data' / 'train'
    suffix = f'{args.samples}_{args.version}_messages.jsonl'
    prepare(args.prompts or train / 'grpo' / f'grpo_{suffix}', args.demonstrations,
            args.output or train / 'sft' / f'sft_{suffix}', args.version, args.samples)


if __name__ == '__main__':
    main()
