"""Bind resumable RS-CRAFT stages to their exact inputs and settings."""

import hashlib
import json


def rows(path):
    seen = set()
    with path.open(encoding='utf-8') as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get('id')
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f'{path}:{index} missing or duplicate ID {key!r}')
            seen.add(key)
            yield row
    if not seen:
        raise ValueError(f'No input rows in {path}')


def fingerprint(row, settings):
    content = json.dumps([row, settings], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def pending(data, output, settings):
    """Resume only complete rows with the same prompt, candidates and model settings."""
    if not output.exists() or not output.stat().st_size:
        return data
    expected = {item['id']: item for item in data}
    seen = set()
    for item in rows(output):
        key = item['id']
        if (key not in expected or item.get('error') or not item.get('candidates') or
                item.get('input_sha256') != fingerprint(expected[key], settings)):
            raise ValueError(f'{output} contains stale or incomplete results for {key}. Choose a new output.')
        seen.add(key)
    return [item for item in data if item['id'] not in seen]
