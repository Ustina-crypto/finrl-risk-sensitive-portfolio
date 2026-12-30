"""Evaluation and comparison utilities for FinRL-Meta strategies.

Provides ``generate_comparison_report`` for comparing multiple strategy
return series side-by-side, and a placeholder for lambda sensitivity
analysis (stage 3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.metrics import METRIC_KEYS, calculate_metrics


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------


def generate_comparison_report(
    strategy_returns: dict[str, pd.DataFrame],
    output_dir: Path,
    figures_dir: Path,
    prefix: str = "baseline",
    trading_days: int = 252,
) -> pd.DataFrame:
    """Compare multiple strategy return series side-by-side.

    Parameters
    ----------
    strategy_returns:
        Mapping from strategy name (e.g. ``"A2C"``, ``"PPO"``) to a DataFrame
        that must contain at least a ``"date"`` column and a ``"daily_return"``
        column (as produced by ``compute_equal_weight_returns``).
    output_dir:
        Directory for metric / comparison files (JSON, CSV, Markdown).
    figures_dir:
        Directory for generated PNG figures.
    prefix:
        Prefix used for all output filenames.
    trading_days:
        Trading days per year for annualization.

    Returns
    -------
    pd.DataFrame
        Rows = metric names, columns = strategy names.
    """
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Align dates across all strategies (intersection)
    # ------------------------------------------------------------------
    date_sets = {}
    for name, df in strategy_returns.items():
        date_sets[name] = set(pd.to_datetime(df["date"]).tolist())

    common_dates = None
    for ds in date_sets.values():
        if common_dates is None:
            common_dates = ds
        else:
            common_dates = common_dates & ds

    if common_dates is None or len(common_dates) == 0:
        raise ValueError("No common dates found across strategies.")

    common_dates = sorted(common_dates)

    # ------------------------------------------------------------------
    # 2. Compute metrics for each strategy on the common date range
    # ------------------------------------------------------------------
    metrics_dict: dict[str, dict[str, float]] = {}
    aligned_wealth: dict[str, np.ndarray] = {}

    for name, df in strategy_returns.items():
        s = df.set_index(pd.to_datetime(df["date"]))
        s_aligned = s.loc[common_dates, "daily_return"].reset_index(drop=True)
        metrics_dict[name] = calculate_metrics(
            s_aligned, trading_days=trading_days, risk_free_rate=0.0
        )
        # Build cumulative wealth series for plotting
        wealth = (1.0 + s_aligned).cumprod().values
        aligned_wealth[name] = wealth

    # Build comparison table
    rows = []
    for key in METRIC_KEYS:
        row = {"metric": key}
        for name in strategy_returns:
            row[name] = metrics_dict[name][key]
        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 3. Save metrics JSON and comparison CSV / Markdown
    # ------------------------------------------------------------------
    metrics_json = {name: metrics_dict[name] for name in strategy_returns}
    with open(output_dir / f"{prefix}_metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2, ensure_ascii=False)

    comparison_df.to_csv(output_dir / f"{prefix}_comparison.csv", index=False)

    md_lines = [
        f"# Comparison Report ({prefix})",
        "",
        f"Trading days: {trading_days}  |  "
        f"Common date range: {common_dates[0].strftime('%Y-%m-%d')} — {common_dates[-1].strftime('%Y-%m-%d')}",
        "",
        "| Metric | " + " | ".join(strategy_returns.keys()) + " |",
        "| --- | " + " | ".join("---" for _ in strategy_returns) + " |",
    ]
    for _, row in comparison_df.iterrows():
        vals = " | ".join(
            f"{row[name]:.6f}" for name in strategy_returns
        )
        md_lines.append(f"| {row['metric']} | {vals} |")

    md_lines.append("")
    with open(output_dir / f"{prefix}_comparison.md", "w") as f:
        f.write("\n".join(md_lines))

    # ------------------------------------------------------------------
    # 4. Cumulative return plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    dates_dt = common_dates
    for name in strategy_returns:
        ax.plot(dates_dt, aligned_wealth[name], label=name, linewidth=1.5)
    ax.set_title(f"Cumulative Wealth — {prefix}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Wealth (1.0 = initial)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(figures_dir / f"{prefix}_cumulative_return.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Drawdown plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, df in strategy_returns.items():
        s = df.set_index(pd.to_datetime(df["date"]))
        s_aligned = s.loc[common_dates, "daily_return"].reset_index(drop=True)
        from experiments.metrics import compute_drawdown_series

        dd = compute_drawdown_series(s_aligned)
        ax.fill_between(
            range(len(dd)), dd.values, 0,
            label=name,
            alpha=0.3,
            step="mid",
        )
    ax.set_title(f"Drawdown — {prefix}")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(figures_dir / f"{prefix}_drawdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return comparison_df


# ---------------------------------------------------------------------------
# Lambda sensitivity placeholder (stage 3)
# ---------------------------------------------------------------------------


def plot_lambda_sensitivity(
    lambda_metrics_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot sensitivity of metrics to a lambda parameter.

    Parameters
    ----------
    lambda_metrics_df:
        DataFrame with columns ``lambda`` (x-axis) and one or more metric
        columns (e.g. ``Sharpe Ratio``, ``Annual Return``).
    output_path:
        Where to save the resulting PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    metric_cols = [c for c in lambda_metrics_df.columns if c != "lambda"]
    for col in metric_cols:
        ax.plot(
            lambda_metrics_df["lambda"],
            lambda_metrics_df[col],
            marker="o",
            label=col,
            linewidth=1.5,
        )
    ax.set_title("Lambda Sensitivity Analysis")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Metric value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FinRL-Meta evaluation tools"
    )
    # Future subcommands can be added here.
    args = parser.parse_args()
    print("evaluate.py — use generate_comparison_report() from code.")
    print("Run `python -m pytest tests/test_metrics.py -v` to verify.")


if __name__ == "__main__":
    main()