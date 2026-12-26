"""Shared v1 rendering and atomic JSONL writing for auxiliary evaluations."""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.templates import get_template


# FanOutQA requires a separate paired corpus. Keep it opt-in for the TF suite.
TF_DEFAULTS = ("hotpotqa", "musique", "2wiki", "multihoprag")
DATASETS = {"ood": ("multihoprag", "fanoutqa"), "tf": (*TF_DEFAULTS, "fanoutqa")}


def render(row):
    if row.get("template_version", "v1") != "v1":
        raise ValueError("Expected a v1 input")
    for key in ("question", "documents"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing {key} for {row.get('id')}")
    answers = row.get("answers")
    if not isinstance(answers, list) or not answers or not all(
        isinstance(s, str) and s.strip() for s in answers
    ):
        raise ValueError(f"Missing reference answers for {row.get('id')}")
    prompt = get_template("v1").format(query=row["question"], docs=row["documents"])
    return {**row, "template_version": "v1", "prompt": [{"role": "user", "content": prompt}]}


def write_records(rows, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf-8") as temp:
        try:
            for row in rows:
                if row.get("id") in (None, "") or row["id"] in seen:
                    raise ValueError(f"Missing or duplicate example ID: {row.get('id')}")
                seen.add(row["id"])
                temp.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not seen:
                raise ValueError("No records generated")
            temp.close()
            os.replace(temp.name, output)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    print(f"Wrote {len(seen)} records to {output}")
