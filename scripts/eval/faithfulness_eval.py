#!/usr/bin/env python3
"""Evaluate CRAFT faithfulness using the judge's binary verdict (Eqs. 13–14).

The mean of the applicable checks is the training reward (Eq. 12). The
fraction of traces where every check passes is reported separately for
comparison with earlier versions of this script.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rewards.craft_rewards import (
    JUDGE_MODES,
    judge_traces,
    resolve_judge_settings,
    set_batch_reward_workers,
    set_judge_mode,
    set_judge_model,
    set_template_version,
)


def load_predictions(filepath, digest=None) -> List[Dict]:
    """Read JSONL and optionally hash the exact bytes, including line endings."""
    data = []
    with open(filepath, "rb") as f:
        for line in f:
            if digest is not None:
                digest.update(line)
            if line.strip():
                data.append(json.loads(line))
    return data


def evaluate_faithfulness(
    predictions: List[Dict],
    template_version: str = "v1",
    batch_size: int = 32,
) -> Dict:
    """Judge full traces. For custom JSONL, prediction may contain the trace."""
    n = len(predictions)
    if not n or batch_size < 1:
        raise ValueError("Provide at least one prediction and a positive batch size")
    for i, row in enumerate(predictions):
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at prediction {i}")
        if row.get("template_version", template_version) != template_version:
            raise ValueError(f"Template mismatch at prediction {i}")
        for key in ("question", "documents"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Expected non-empty {key} at prediction {i}")
        if not isinstance(row.get("full_response", row.get("prediction")), str):
            raise ValueError(f"Expected full_response or prediction text at prediction {i}")

    scores, verdicts, strict_verdicts, disagreements = [], [], [], []
    for start in range(0, n, batch_size):
        batch = predictions[start:start + batch_size]
        judgments = judge_traces(
            completions=[p.get("full_response", p.get("prediction")) for p in batch],
            question=[p["question"] for p in batch],
            documents=[p["documents"] for p in batch],
            template_version=template_version,
        )
        for index, item in enumerate(judgments, start):
            scores.append(item["component_mean"])
            verdicts.append(item["overall_consistency"])
            strict_verdicts.append(item["strict_overall_consistency"])
            if verdicts[-1] != strict_verdicts[-1]:
                disagreements.append({
                    "index": index,
                    "id": predictions[index].get("id"),
                    "overall_consistency": verdicts[-1],
                    "strict_overall_consistency": strict_verdicts[-1],
                    "checks": item["checks"],
                })
        print(f"Processed {len(verdicts)}/{n} predictions")

    return {
        "template_version": template_version,
        "num_samples": n,
        "pass_rate": sum(verdicts) / n,
        "verdicts": verdicts,
        "strict_pass_rate": sum(strict_verdicts) / n,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "component_mean": sum(scores) / n,
        "average_faithfulness": sum(scores) / n,  # Legacy name for the training mean.
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", "-p", type=Path, required=True,
                        help="JSONL containing question, documents and full_response")
    parser.add_argument("--template-version", "-t", default="v1", choices=("v1", "v2", "v3", "v4"))
    parser.add_argument("--judge-mode", choices=JUDGE_MODES,
                        help="Overrides JUDGE_MODE and cfg/judge.yaml")
    parser.add_argument("--judge-model", "-m", help="Defaults to the configured local model. Required for hosted judges.")
    parser.add_argument("--judge-url", "-u", help="OpenAI-compatible local server URL")
    parser.add_argument("--batch-size", "-b", type=int, help="Defaults to batch_reward_workers in cfg/judge.yaml")
    parser.add_argument("--output", "-o", type=Path, help="Optional JSON summary path")
    args = parser.parse_args()

    if args.output and args.output.resolve() == args.predictions.resolve():
        parser.error("Use a separate output path to preserve the predictions")
    try:
        settings = resolve_judge_settings(args.judge_mode, args.judge_url)
    except ValueError as exc:
        parser.error(str(exc))
    args.judge_mode = settings.mode
    if args.batch_size is None:
        args.batch_size = settings.workers
    if args.judge_mode == "local":
        os.environ["LOCAL_JUDGE_URL"] = settings.local_url
        args.judge_model = args.judge_model or settings.model
    elif not args.judge_model:
        parser.error("Supply --judge-model when using a hosted judge")
    set_judge_mode(args.judge_mode)
    set_judge_model(args.judge_model)
    set_template_version(args.template_version)
    set_batch_reward_workers(args.batch_size)

    print(f"Judge: {args.judge_model} ({args.judge_mode}), template: {args.template_version}")
    digest = hashlib.sha256()
    predictions = load_predictions(args.predictions, digest)
    summary_path = args.predictions.with_name("summary.json")
    if args.predictions.name == "results.jsonl" and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if args.output and args.output.resolve() == summary_path.resolve():
            parser.error("Preserve the answer evaluation summary")
        if (summary.get("predictions_sha256", digest.hexdigest()) != digest.hexdigest()
                or summary.get("num_samples", len(predictions)) != len(predictions)
                or summary.get("template_version", args.template_version) != args.template_version):
            parser.error("Prediction file does not match its answer evaluation summary")
    results = evaluate_faithfulness(predictions, args.template_version, args.batch_size)
    results.update(predictions_sha256=digest.hexdigest(), judge_model=args.judge_model,
                   judge_mode=args.judge_mode, judge_temperature=0.0)

    print(f"Faithfulness (binary overall verdict): {results['pass_rate']:.4f}")
    print(f"All applicable checks passed: {results['strict_pass_rate']:.4f}")
    print(f"Verdict disagreements: {results['disagreement_count']}/{results['num_samples']}")
    print(f"Component mean (training reward): {results['component_mean']:.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
