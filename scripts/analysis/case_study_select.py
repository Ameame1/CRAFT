#!/usr/bin/env python3
"""Select illustrative Base/GRPO contrasts using EM and the binary evaluation verdict."""

import argparse
from pathlib import Path

if __package__:
    from .report_data import output_path, paired_runs
else:
    from report_data import output_path, paired_runs


def render_cases(runs, tier="AB", top_k=10):
    if top_k < 1:
        raise ValueError("top-k must be positive")
    first = runs["Base"]
    lines = ["# Selected answer and faithfulness contrasts", "",
             f"Template `{first.version}` · {len(first.rows)} matched samples · Judge `{first.judge[0]}`", "",
             "These examples are selected for the stated outcomes. They do not establish how often "
             "the outcomes occur. Faith is the judge’s binary overall verdict. "
             "Model roles come from the input arguments.", ""]
    indexes = {}
    for label, run in runs.items():
        lines.append(f"- **{label}** · `{run.model}` · `{run.path}`")
        if not all(isinstance(row.get("full_response"), str) for row in run.rows):
            raise ValueError(f"{run.path}: missing full_response")
        indexes[label] = {row["id"]: row for row in run.rows}

    for group in tier:
        base_em = int(group == "A")
        matches = []
        for uid, base in indexes["Base"].items():
            full = indexes["GRPO"][uid]
            if (base["em"] == base_em and base["faithfulness"] == 0
                    and full["em"] == 1 and full["faithfulness"] == 1):
                matches.append(uid)
        lines.extend(["", f"## {group} · Base EM {base_em}, Faith 0 → GRPO EM 1, Faith 1", "",
                      f"Showing {min(len(matches), top_k)} of {len(matches)} matches in Base input order."])
        for uid in matches[:top_k]:
            lines.extend(["", f"### Sample `{uid}`", "", indexes["Base"][uid]["question"]])
            for label, index in indexes.items():
                row = index[uid]
                lines.extend(["", f"**{label}** · EM {row['em']:.0f} · Faith {row['faithfulness']:.0f}",
                              "", "    " + row["full_response"].replace("\n", "\n    ")])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base results.jsonl or run directory")
    parser.add_argument("--grpo-full", type=Path, required=True, help="GRPO results.jsonl or run directory")
    parser.add_argument("--sft", type=Path, help="Optional matched SFT pass")
    parser.add_argument("--grpo-nojudge", type=Path, help="Optional matched ablation pass with offline verdicts")
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4"))
    parser.add_argument("--tier", choices=("A", "B", "AB"), default="AB")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {"Base": args.base, "SFT": args.sft, "GRPO without judge reward": args.grpo_nojudge,
             "GRPO": args.grpo_full}
    runs = paired_runs({label: path for label, path in paths.items() if path}, args.variant)
    report = render_cases(runs, args.tier, args.top_k)
    output_path(args.out, runs.values()).write_text(report, encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
