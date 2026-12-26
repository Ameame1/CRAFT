"""Plot EM, F1 and binary faithfulness for a single evaluated run."""

import argparse
from pathlib import Path

if __package__:
    from .report_data import load_run, output_path
else:
    from report_data import load_run, output_path


def pearson_annotation(x, y):
    from scipy import stats
    if len(x) < 3 or min(x) == max(x) or min(y) == max(y):
        return "r unavailable"
    r, p = stats.pearsonr(x, y)
    p_str = f"p<0.001" if p < 0.001 else f"p={p:.3f}"
    return f"r={r:.3f}, {p_str}"


def plot_correlations(df, output_path, title_prefix=""):
    import matplotlib.pyplot as plt
    import numpy as np
    rng = np.random.default_rng(42)

    def add_jitter(arr, scale):
        return arr + rng.uniform(-scale, scale, size=len(arr))

    metrics = ["em", "f1", "faithfulness"]
    labels = {"em": "Exact Match", "f1": "F1", "faithfulness": "Faithfulness\n(Overall Consistency)"}
    n = len(metrics)

    fig, axes = plt.subplots(n, n, figsize=(12, 11))
    fig.suptitle(f"{title_prefix}Metric Correlation Matrix", fontsize=14, fontweight="bold", y=1.01)

    cmap = plt.cm.RdYlGn

    for i, row_metric in enumerate(metrics):
        for j, col_metric in enumerate(metrics):
            ax = axes[i][j]

            if i == j:
                # Diagonal: histogram
                vals = df[row_metric]
                if vals.nunique() <= 3:
                    # discrete — bar chart
                    counts = vals.value_counts().sort_index()
                    ax.bar(counts.index.astype(str), counts.values, color="#5b9bd5", edgecolor="white", linewidth=0.5)
                    ax.set_xlabel("")
                    ax.set_ylabel("Count")
                else:
                    ax.hist(vals, bins=20, color="#5b9bd5", edgecolor="white", linewidth=0.5)
                ax.set_title(labels[row_metric], fontsize=9, fontweight="bold")
                ax.tick_params(labelsize=7)

            else:
                x_vals = df[col_metric].values.astype(float)
                y_vals = df[row_metric].values.astype(float)

                # Add jitter for discrete metrics
                x_plot = add_jitter(x_vals, 0.025) if df[col_metric].nunique() <= 5 else x_vals
                y_plot = add_jitter(y_vals, 0.025) if df[row_metric].nunique() <= 5 else y_vals

                ax.scatter(x_plot, y_plot, alpha=0.35, s=18, c=y_vals, cmap=cmap,
                                vmin=0, vmax=1, edgecolors="none")

                # Correlation annotation
                annot = pearson_annotation(x_vals, y_vals)
                ax.text(0.05, 0.93, annot, transform=ax.transAxes,
                        fontsize=7, va="top", color="#333333",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

                # Regression line
                if len(x_vals) >= 3 and np.ptp(x_vals) and np.ptp(y_vals):
                    m, b = np.polyfit(x_vals, y_vals, 1)
                    xr = np.linspace(np.nanmin(x_vals), np.nanmax(x_vals), 100)
                    ax.plot(xr, m * xr + b, color="#e63946", linewidth=1.2, linestyle="--", alpha=0.8)

                ax.tick_params(labelsize=7)

            # Row/column axis labels on edges
            if j == 0:
                ax.set_ylabel(labels[row_metric], fontsize=8)
            if i == n - 1:
                ax.set_xlabel(labels[col_metric], fontsize=8)

    fig.supxlabel("Discrete points are jittered for visibility. Statistics use original scores.", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="Path to results.jsonl or its run directory")
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4"))
    parser.add_argument("--output", "-o", type=Path)
    args = parser.parse_args()
    run = load_run(args.jsonl, version=args.variant)
    out = args.output or run.path.with_name(run.path.stem + "_correlation.png")
    import pandas as pd
    df = pd.DataFrame(run.rows)[["em", "f1", "faithfulness"]]
    print(f"Loaded {len(df)} records from {run.path}")
    print(df.describe().round(3).to_string(na_rep="n/a"))
    if len(df) >= 3:
        print(df.corr(method="pearson").round(3).to_string(na_rep="n/a"))
    title = f"{run.model} · {run.version} · {Path(run.dataset).name} · "
    plot_correlations(df, output_path(out, [run]), title_prefix=title)


if __name__ == "__main__":
    main()
