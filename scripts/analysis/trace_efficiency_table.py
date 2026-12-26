#!/usr/bin/env python3
"""Compare output lengths and observed scores for explicitly supplied evaluation passes."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .report_data import load_run, output_path, score
else:
    from report_data import load_run, output_path, score


def aggregate(run, tokenizer):
    lengths, formats = [], []
    for row in run.rows:
        text = row.get("full_response")
        if not isinstance(text, str):
            raise ValueError(f"{run.path}: missing full_response for {row['id']}")
        lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))
        formats.append(score(row.get("format_score"), "format_score", run.path, binary=True))
    lengths.sort()
    n = len(lengths)
    return {
        "model": run.model, "variant": run.version, "dataset": run.dataset, "n": n,
        "tokens_mean": fmean(lengths),
        "tokens_p50": lengths[math.ceil(n * 0.50) - 1],
        "tokens_p99": lengths[math.ceil(n * 0.99) - 1],
        "EM": 100 * fmean(r["em"] for r in run.rows),
        "F1": 100 * fmean(r["f1"] for r in run.rows),
        "format_pass": 100 * fmean(formats),
        "Faith": None if run.version == "v5" else 100 * fmean(r["faithfulness"] for r in run.rows),
        "judge": run.judge[0] if run.judge else None, "source": str(run.path),
    }


def render_md(rows, tokenizer):
    if not rows:
        raise ValueError("No evaluation data supplied")
    lines = ["# Output length and evaluation scores", "",
             f"Each row describes one evaluation pass. Token counts use `{tokenizer}` on the full "
             "response without added special tokens. Percentiles use nearest ranks. "
             "Faithfulness is the binary judge pass rate and is inapplicable to answer-only v5.", "",
             "| Model | Variant | Dataset | n | Mean tokens | p50 | p99 | EM % | F1 % | Format % | Faith % | Judge | Source |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in rows:
        faith = f"{r['Faith']:.2f}" if r["Faith"] is not None else "—"
        cells = [r["model"], r["variant"], r["dataset"], r["n"], f"{r['tokens_mean']:.1f}",
                 r["tokens_p50"], r["tokens_p99"], f"{r['EM']:.2f}", f"{r['F1']:.2f}",
                 f"{r['format_pass']:.2f}", faith, r["judge"] or "—", r["source"]]
        lines.append("| " + " | ".join(str(c).replace("|", r"\|") for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path, help="Run directories or individual results.jsonl files")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--variant", help="Expected template, required for unversioned historical data")
    parser.add_argument("--out-md", type=Path, default=Path("trace_efficiency.md"))
    parser.add_argument("--out-csv", type=Path, default=Path("trace_efficiency.csv"))
    args = parser.parse_args()
    runs = [load_run(path, version=args.variant, allow_v5=True) for path in args.predictions]
    if len({run.path.resolve() for run in runs}) != len(runs):
        parser.error("Each evaluation pass must be specified once")
    if args.out_md.resolve() == args.out_csv.resolve():
        parser.error("Choose different Markdown and CSV paths")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [aggregate(run, tokenizer) for run in runs]
    md = output_path(args.out_md, runs)
    csv_path = output_path(args.out_csv, runs)
    md.write_text(render_md(rows, args.tokenizer), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[*rows[0], "tokenizer"])
        writer.writeheader()
        writer.writerows(dict(row, tokenizer=args.tokenizer) for row in rows)
    print(f"Wrote {len(rows)} evaluation passes to {md} and {csv_path}")


if __name__ == "__main__":
    main()
