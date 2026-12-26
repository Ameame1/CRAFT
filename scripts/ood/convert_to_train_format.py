"""Render each evaluation input using the same v1 template as policy training."""

import argparse
import json
from pathlib import Path

if __package__:
    from .v1_data import DATASETS, ROOT, TF_DEFAULTS, render, write_records
else:
    from v1_data import DATASETS, ROOT, TF_DEFAULTS, render, write_records

from src.rewards.craft_rewards import extract_question_documents_from_messages


def convert_record(row):
    # Legacy prompts may include a filled example. Use only the final user block.
    row = dict(row)
    messages = row.pop("prompt", None) or row.pop("messages", None)
    if messages:
        questions, documents = extract_question_documents_from_messages([messages])
        for key, value in (("question", questions[0]), ("documents", documents[0])):
            if not row.get(key):
                row[key] = value
            elif value and row[key].strip() != value.strip():
                raise ValueError(f"Conflicting {key} for {row.get('id')}")
    return render(row)


def convert(in_path, out_path):
    if in_path.resolve() == out_path.resolve():
        raise ValueError("Use separate input and output files")
    with in_path.open(encoding="utf-8") as src:
        write_records((convert_record(json.loads(s)) for s in src if s.strip()), out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=TF_DEFAULTS, choices=DATASETS["tf"])
    parser.add_argument("--samples", type=int, default=1000, help="In-domain sample size")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    for dataset in args.datasets:
        if dataset in DATASETS["ood"]:
            src = args.data_dir / "test_ood" / f"{dataset}_v1.jsonl"
        else:
            src = args.data_dir / "test" / f"{dataset}_{args.samples}_v1.jsonl"
        convert(src, args.data_dir / "test_tf" / f"{dataset}_v1.jsonl")


if __name__ == "__main__":
    main()
