"""Optional FanOutQA diagnostic on extracted answers only.

Gold is a JSON-stringified dict like {"key1":"val1","key2":"val2",...}.
Prediction is a free-text string. For each value in gold, check if it appears
(after normalization) in the prediction. Score = #matched / #total.

Also computes:
- value_em: 1.0 only if ALL normalized values occur (keys are ignored)
- value_recall: fraction of gold values found in prediction (lenient)
- value_f1: harmonic mean of precision and recall on value-tokens
"""
import argparse
import json
import re
import string
from pathlib import Path


def normalize(s: str) -> str:
    s = s.lower()
    # remove articles
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    # strip punctuation
    exclude = set(string.punctuation + "'`´’")
    s = ''.join(c if c not in exclude else ' ' for c in s)
    s = re.sub(r'_', ' ', s)
    return ' '.join(s.split())


def parse_gold_dict(gt_str):
    """Try to parse as JSON dict. Returns list of value strings, or [gt_str] if not a dict."""
    try:
        d = json.loads(gt_str)
        if isinstance(d, dict):
            # values may be strings, numbers, or lists
            vals = []
            for v in d.values():
                if isinstance(v, list):
                    vals.extend(str(x) for x in v)
                else:
                    vals.append(str(v))
            return vals
    except (json.JSONDecodeError, TypeError):
        pass
    return [gt_str]


def score_one(prediction, gt_str):
    pred_norm = normalize(prediction)
    pred_tokens = set(pred_norm.split())
    gold_values = parse_gold_dict(gt_str)
    n = len(gold_values)
    if n == 0:
        return None
    # value_recall: fraction of values whose normalized form appears as a whole token sequence
    matched = 0
    all_value_tokens = set()
    for v in gold_values:
        vnorm = normalize(v)
        if vnorm and f" {vnorm} " in f" {pred_norm} ":
            matched += 1
        for t in vnorm.split():
            all_value_tokens.add(t)
    value_recall = matched / n
    value_em = 1.0 if matched == n else 0.0
    # token-level f1 over value-content tokens
    common = pred_tokens & all_value_tokens
    p = len(common) / max(1, len(pred_tokens)) if pred_tokens else 0
    r = len(common) / max(1, len(all_value_tokens)) if all_value_tokens else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return {'value_em': value_em, 'value_recall': value_recall, 'value_f1': f1, 'n_gold_values': n, 'n_matched': matched}


def rescore(results_jsonl):
    with open(results_jsonl, encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    n = len(rows)
    if not n:
        raise ValueError('Empty prediction file')
    sums = {'value_em': 0, 'value_recall': 0, 'value_f1': 0}
    for r in rows:
        gt = r.get('ground_truth', [''])
        gt_str = gt[0] if isinstance(gt, list) and gt else (gt if isinstance(gt, str) else '')
        if not isinstance(gt_str, str) or not gt_str.strip():
            raise ValueError("Missing reference values")
        if not isinstance(r.get("prediction"), str):
            raise ValueError("Use a results file with extracted answers")
        s = score_one(r['prediction'] or '', gt_str)
        if s is None:
            raise ValueError("Missing reference values")
        for k in sums:
            sums[k] += s[k]
    return {k: sums[k] / n for k in sums}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+", help="Explicit FanOutQA results.jsonl files")
    for source in parser.parse_args().predictions:
        print(json.dumps({"file": str(source), **rescore(source)}, ensure_ascii=False))
