"""Read-only truncation diagnostic for out-of-distribution experiments.

Report answer EM/F1 separately from a heuristic that searches an unfinished
trace for a reference answer. A mention can occur in a rejected alternative.
Only explicitly truncated traces without a complete answer qualify. The main
evaluation pipeline never uses this diagnostic or writes its values to disk.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import exact_match_score, extract_answer, f1_score, normalize_answer


def lenient_em(full_response, gold_answers):
    """Check for a normalized whole-token sequence in an unfinished trace."""
    trace = f" {normalize_answer(full_response)} "
    return float(any(f" {answer} " in trace for answer in map(normalize_answer, gold_answers) if answer))


def rescore(jsonl_path):
    count = eligible = mentions = 0
    sums = dict(strict_em=0, strict_f1=0, lenient_em=0, lenient_f1=0)
    with open(jsonl_path, encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            response = row["full_response"]
            gold = row["ground_truth"]
            if isinstance(gold, str):
                gold = [gold]
            answer = extract_answer(response)
            em = exact_match_score(answer, gold) if answer else 0.0
            f1 = f1_score(answer, gold) if answer else 0.0
            sums["strict_em"] += em
            sums["strict_f1"] += f1
            truncated = row.get("finish_reason") == "length" or row.get("truncated") is True
            if truncated and not answer:
                eligible += 1
                em = lenient_em(response, gold)
                mentions += int(em)
                reason = re.search(r"<reason>(.*?)(?:</reason>|$)", response, re.DOTALL)
                f1 = f1_score(reason.group(1) if reason else response, gold)
            sums["lenient_em"] += em
            sums["lenient_f1"] += f1
            count += 1
    if not count:
        raise ValueError("Empty predictions file")
    return {**{k: v / count for k, v in sums.items()}, "num_samples": count,
            "truncated_without_answer": eligible, "reference_mentions": mentions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    paths = parser.parse_args().files or sorted((ROOT / "data/results/tf/craft_full").glob("*/results.jsonl"))
    for path in paths:
        print(f"Truncation diagnostic for {path}")
        print(json.dumps(rescore(path), indent=2))
