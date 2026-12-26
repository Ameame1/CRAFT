#!/usr/bin/env python3
"""Score v1 candidates for rejection sampling. Only formatted traces can be selected."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import fmean

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.rscraft.records import fingerprint, pending, rows
from src.rewards.craft_rewards import (
    accuracy_score, clear_judge_call_stats, extract_question_documents_from_messages,
    format_score, get_judge_call_stats, judge_traces, relevance_score,
    set_batch_reward_workers, set_judge_mode, set_judge_model, set_template_version,
)
from src.utils import load_config


def configure_judge(cfg):
    if cfg['judge_mode'] == 'local':
        os.environ['LOCAL_JUDGE_URL'] = cfg['judge_url']
    set_judge_mode(cfg['judge_mode'])
    set_judge_model(cfg['judge_model'])
    set_template_version(cfg['template_version'])
    set_batch_reward_workers(int(cfg['batch_reward_workers']))


def score_batch(batch, template_version):
    """Use component means for selection. Retain binary verdicts for inspection."""
    if template_version != 'v1':
        raise ValueError('RS-CRAFT uses the v1 policy template')
    questions, docs = extract_question_documents_from_messages([r['messages'] for r in batch])
    scored, eligible = [], []
    for row, question, documents in zip(batch, questions, docs, strict=True):
        if (row.get('template_version') != template_version or not row.get('candidates')
                or not row.get('answers') or not question or not documents):
            raise ValueError(f"Invalid v1 candidates for {row.get('id')}")
        record = {**row, 'candidates': []}
        for index, text in enumerate(row['candidates']):
            candidate = {
                'idx': index, 'text': text,
                'R_fmt': format_score(text, template_version),
                'R_ans': accuracy_score(text, row['answers'], template_version),
                'R_gold': relevance_score(text, row['supporting_ids'], template_version),
                'R_faith': None, 'R_total': None, 'judge_breakdown': None,
            }
            record['candidates'].append(candidate)
            if candidate['R_fmt'] == 1:
                eligible.append((candidate, question, documents))
        scored.append(record)

    if eligible:
        judgments = judge_traces(
            completions=[item['text'] for item, _, _ in eligible],
            question=[q for _, q, _ in eligible],
            documents=[d for _, _, d in eligible],
            template_version=template_version, use_cache=False,
        )
        for (item, _, _), verdict in zip(eligible, judgments, strict=True):
            item['R_faith'] = verdict['component_mean']
            item['R_total'] = fmean(item[key] for key in ('R_fmt', 'R_ans', 'R_gold', 'R_faith'))
            item['judge_breakdown'] = {
                **verdict['checks'],
                'overall_consistency': verdict['overall_consistency'],
                'strict_overall_consistency': verdict['strict_overall_consistency'],
            }
            item['judge_raw'] = verdict.get('raw_response', '')
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='rscraft')
    parser.add_argument('--input')
    parser.add_argument('--output')
    parser.add_argument('--batch-rows', type=int, default=64)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.batch_rows < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Use positive batch size and limit')

    cfg = load_config(args.config)
    source = PROJECT_ROOT / (args.input or cfg['candidates_path'])
    output = PROJECT_ROOT / (args.output or cfg['scored_path'])
    output.parent.mkdir(parents=True, exist_ok=True)
    data = list(rows(source))
    if len({r['base_model'] for r in data}) != 1:
        raise ValueError('Expected a single candidate model')
    settings = {k: cfg[k] for k in ('template_version', 'judge_mode', 'judge_model', 'judge_url')}
    todo = pending(data, output, settings)[:args.limit]
    print(f"Judge {cfg['judge_model']} on {len(todo)} pending prompts")
    if not todo:
        return
    configure_judge(cfg)
    stats_path = output.with_suffix('.judge_stats.jsonl')
    shared_log = os.environ.get("JUDGE_STATS_FILE")
    if shared_log and Path(shared_log).resolve() == stats_path.resolve():
        parser.error("Omit JUDGE_STATS_FILE or choose a different telemetry path")

    started = time.monotonic()
    written = 0
    clear_judge_call_stats()
    with output.open('a', encoding='utf-8') as dest, stats_path.open('a', encoding='utf-8') as log:
        for start in range(0, len(todo), args.batch_rows):
            batch = todo[start:start + args.batch_rows]
            scored = score_batch(batch, cfg['template_version'])
            for original, item in zip(batch, scored, strict=True):
                item.update(settings, input_sha256=fingerprint(original, settings))
                dest.write(json.dumps(item, ensure_ascii=False) + '\n')
            dest.flush()
            written += len(scored)
            # Drain the batch once. Each saved line describes one actual judge call.
            for stat in get_judge_call_stats():
                log.write(json.dumps(stat) + '\n')
            log.flush()
            clear_judge_call_stats()
            print(f'Judged {written}/{len(todo)} prompts this session')

    elapsed = time.monotonic() - started
    session = {**settings, 'stage': 'B-score', 'base_model': data[0]['base_model'],
               'input_path': str(source), 'output_path': str(output), 'stats_path': str(stats_path),
               'rows_processed': written, 'wall_clock_s': elapsed}
    with output.with_suffix('.sessions.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(session) + '\n')
    with stats_path.open(encoding='utf-8') as log:
        stats = [json.loads(line) for line in log if line.strip()]
    latencies = sorted(s['latency_s'] for s in stats)
    with output.with_suffix('.sessions.jsonl').open(encoding='utf-8') as log:
        sessions = [json.loads(line) for line in log if line.strip()]
    manifest = {
        **session,
        'rows_processed': sum(s['rows_processed'] for s in sessions),
        'wall_clock_s': sum(s['wall_clock_s'] for s in sessions),
        'completed_sessions': len(sessions), 'judge_calls_total': len(stats),
        'judge_input_tokens_total': sum(s['input_tokens'] for s in stats),
        'judge_output_tokens_total': sum(s['output_tokens'] for s in stats),
        'judge_latency_mean_s': fmean(latencies) if latencies else None,
    }
    manifest['judge_total_tokens_total'] = (
        manifest['judge_input_tokens_total'] + manifest['judge_output_tokens_total'])
    for p in (50, 90, 99):
        manifest[f'judge_latency_p{p}_s'] = latencies[int(len(stats) * p / 100)] if stats else None
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {written} scored prompts to {output}')


if __name__ == '__main__':
    main()
