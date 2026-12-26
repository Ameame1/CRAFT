"""Aggregate completed faithfulness evaluations for one fixed benchmark sample."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_predictions(path, audit, version, count):
    """Bind each audit to the exact responses and compare input records across runs."""
    digest = hashlib.sha256()
    inputs = {}
    with path.open("rb") as src:
        for line in src:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if ("idx" in row and row["idx"] != len(inputs)):
                raise ValueError(f"{path}: unexpected sample order")
            if row["template_version"] != version or row["id"] in inputs:
                raise ValueError(f"{path}: unexpected template or duplicate ID")
            fields = [row[k] for k in ("question", "documents", "ground_truth", "supporting_ids")]
            inputs[row["id"]] = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()
    if len(inputs) != count or digest.hexdigest() != audit["predictions_sha256"]:
        raise ValueError(f"{path}: sample count or prediction digest mismatch")
    return inputs


def verify_verdicts(path, audit, inputs):
    def fraction(value):
        return type(value) in (int, float) and 0 <= value <= 1

    count = len(inputs)
    verdicts = audit["verdicts"]
    diffs = audit["disagreements"]
    if (not isinstance(verdicts, list) or len(verdicts) != count
            or any(not fraction(v) or v not in (0, 1) for v in verdicts)
            or audit["pass_rate"] != sum(verdicts) / count
            or not fraction(audit["strict_pass_rate"]) or not fraction(audit["component_mean"])
            or not isinstance(diffs, list) or audit["disagreement_count"] != len(diffs)):
        raise ValueError(f"{path}: invalid verdict summary")
    ids = list(inputs)
    strict = verdicts.copy()
    seen = set()
    for diff in diffs:
        i = diff["index"]
        if (type(i) is not int or i in seen or not 0 <= i < count
                or diff.get("id", ids[i]) != ids[i]
                or diff.get("overall_consistency", verdicts[i]) != verdicts[i]
                or diff.get("strict_overall_consistency", 1 - verdicts[i]) != 1 - verdicts[i]):
            raise ValueError(f"{path}: inconsistent disagreement")
        strict[i] = 1 - verdicts[i]
        seen.add(i)
    if audit["strict_pass_rate"] != sum(strict) / count:
        raise ValueError(f"{path}: inconsistent strict pass rate")
    if "scores" in audit:
        scores = audit["scores"]
        if (len(scores) != count or not all(map(fraction, scores))
                or not math.isclose(audit["component_mean"], fmean(scores))):
            raise ValueError(f"{path}: inconsistent component mean")


def aggregate(directory):
    base = read_json(directory / "summary.json")
    runs, count = base["num_runs"], base["num_samples"]
    version = base["template_version"]
    if runs < 2 or count < 1 or version not in ("v1", "v2", "v3", "v4"):
        raise ValueError("Expected multiple completed v1–v4 evaluation runs")
    settings = {k: base[k] for k in ("dataset", "model", "template_version", "num_runs",
                                      "num_samples", "temperature", "max_new_tokens", "top_p")}
    for key in ("dataset_sha256", "stop_words"):
        if key in base:
            settings[key] = base[key]
    if "dataset_sha256" in settings:
        dataset = Path(settings["dataset"])
        if not dataset.is_absolute():
            dataset = Path(__file__).resolve().parents[2] / dataset
        digest = hashlib.sha256()
        with dataset.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != settings["dataset_sha256"]:
            raise ValueError(f"{dataset}: dataset digest mismatch")
    rows = []
    for run in range(1, runs + 1):
        path = directory / f"run_{run:02d}"
        summary = read_json(path / "summary.json")
        audit = read_json(path / "faithfulness.json")
        if summary["run_index"] != run or any(summary[k] != v for k, v in settings.items()):
            raise ValueError(f"{path}: inconsistent run settings")
        if audit["template_version"] != version or audit["num_samples"] != count:
            raise ValueError(f"{path}: inconsistent judge inputs")
        if ("predictions_sha256" in summary
                and summary["predictions_sha256"] != audit["predictions_sha256"]):
            raise ValueError(f"{path}: prediction digest disagrees with the answer evaluation")
        inputs = verify_predictions(path / "results.jsonl", audit, version, count)
        judge = (audit["judge_model"], audit["judge_mode"], audit.get("judge_temperature"))
        if (not all(isinstance(x, str) and x.strip() for x in judge[:2])
                or ("judge_temperature" in audit and judge[2] != 0.0)):
            raise ValueError(f"{path}: unexpected judge settings")
        if run == 1:
            expected_inputs, expected_judge = inputs, judge
        if inputs != expected_inputs or judge != expected_judge:
            raise ValueError(f"{path}: different sample or judge")
        verify_verdicts(path, audit, inputs)
        rows.append({"run_index": run, **{k: audit[k] for k in (
            "pass_rate", "strict_pass_rate", "component_mean",
            "disagreement_count", "predictions_sha256")}})
    return {
        **settings, "judge_model": expected_judge[0], "judge_mode": expected_judge[1],
        "judge_temperature": expected_judge[2], "total_traces": count * runs,
        **{k: fmean(row[k] for row in rows)
           for k in ("pass_rate", "strict_pass_rate", "component_mean")},
        "disagreement_count": sum(row["disagreement_count"] for row in rows),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Parent of the run_01, run_02, ... directories")
    args = parser.parse_args()
    result = aggregate(args.directory)
    output = args.directory / "faithfulness.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mean Faithfulness: {result['pass_rate']:.4f} over {result['num_runs']} runs")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
