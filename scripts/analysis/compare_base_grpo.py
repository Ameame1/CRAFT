"""Compare Base and GRPO on one matched pair of evaluated passes."""

import argparse
from pathlib import Path

if __package__:
    from .report_data import output_path, paired_runs
else:
    from report_data import output_path, paired_runs


def plot(runs, output):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    if __package__:
        from .correlation_plot import pearson_annotation
    else:
        from correlation_plot import pearson_annotation

    metrics = {"em": "Exact Match", "f1": "F1", "faithfulness": "Faithfulness"}
    colors = {"Base": "#4878d0", "GRPO": "#ee854a"}
    pairs = [("em", "faithfulness"), ("f1", "faithfulness"), ("em", "f1")]
    first = runs["Base"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    fig.suptitle(f"{Path(first.dataset).name} · {first.version} · {len(first.rows)} matched samples\n"
                 + "   ".join(f"{k} = {r.model}" for k, r in runs.items()), fontsize=11)
    ax = axes[0]
    x = np.arange(len(metrics))
    rng = np.random.default_rng(42)
    for pos, (name, run) in enumerate(runs.items()):
        df = pd.DataFrame(run.rows)[list(metrics)]
        color = colors[name]
        print(f"{name} ({run.model}) from {run.path}\n{df.mean().to_string()}")
        bars = ax.bar(x + pos * .36, df.mean(), .36, yerr=df.sem() if len(df) > 1 else None,
                      label=name, color=color, alpha=.85, capsize=3)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        for chart, (xm, ym) in zip(axes[1:], pairs):
            xx, yy = (df[k].to_numpy(dtype=float) for k in (xm, ym))
            chart.scatter(xx + rng.uniform(-.02, .02, len(df)), yy + rng.uniform(-.02, .02, len(df)),
                          alpha=.3, s=14, color=color)
            if len(df) >= 3 and np.ptp(xx) and np.ptp(yy):
                slope, intercept = np.polyfit(xx, yy, 1)
                xs = np.array([xx.min(), xx.max()])
                chart.plot(xs, slope * xs + intercept, color=color, linestyle="--")
            chart.text(.04, .96 - pos * .08, f"{name} · {pearson_annotation(xx, yy)}",
                       transform=chart.transAxes, fontsize=8, color=color, va="top")
            chart.set(xlabel=metrics[xm], ylabel=metrics[ym], xlim=(-.06, 1.06), ylim=(-.06, 1.3))
    ax.set_xticks(x + .18, list(metrics.values()), fontsize=8)
    ax.set_ylim(0, 1.65 if len(first.rows) > 1 else 1.15)
    ax.set_ylabel("Mean ± SEM" if len(first.rows) > 1 else "Score")
    ax.legend(fontsize=8)
    fig.supxlabel("Points are jittered for visibility. Statistics use the original scores.", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(default_version=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", "-v", choices=(default_version,) if default_version else ("v1", "v2", "v3", "v4"),
                        default=default_version)
    parser.add_argument("--base", required=True, type=Path, help="Base results.jsonl or run directory")
    parser.add_argument("--grpo", required=True, type=Path, help="GRPO results.jsonl or run directory")
    parser.add_argument("--output", "-o", type=Path, default=Path("base_vs_grpo.png"))
    args = parser.parse_args()
    runs = paired_runs({"Base": args.base, "GRPO": args.grpo}, args.version)
    plot(runs, output_path(args.output, runs.values()))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
