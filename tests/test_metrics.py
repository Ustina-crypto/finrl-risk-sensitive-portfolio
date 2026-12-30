"""Tests for experiments.metrics and experiments.evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.metrics import (
    METRIC_KEYS,
    calculate_metrics,
    compute_drawdown_series,
    compute_equal_weight_returns,
)
from experiments.evaluate import generate_comparison_report


# ======================================================================
# Test 1: Constant 1 % daily return for 10 days — analytical solution
# ======================================================================

def test_constant_one_percent_returns() -> None:
    """10 days of constant +1 % daily returns.

    Analytical values (trading_days=252, risk_free_rate=0):
      Total Return = 1.01**10 - 1 ≈ 0.10462
      Annual Return = 1.01**252 - 1 ≈ 11.349... (very large because 252 % daily)
      Annual Volatility = 0.0 (constant returns → zero std)
      Sharpe Ratio = 0.0 (zero std)
      Max Drawdown = 0.0 (monotonic increase)
    """
    returns = pd.Series([0.01] * 10)
    metrics = calculate_metrics(returns, trading_days=252, risk_free_rate=0.0)

    expected_total = 1.01 ** 10 - 1.0
    expected_annual = 1.01 ** 252 - 1.0

    assert metrics["Total Return"] == pytest.approx(expected_total, abs=1e-10), (
        f"Total Return: expected {expected_total}, got {metrics['Total Return']}"
    )
    assert metrics["Annual Return"] == pytest.approx(expected_annual, abs=1e-10), (
        f"Annual Return: expected {expected_annual}, got {metrics['Annual Return']}"
    )
    assert metrics["Annual Volatility"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["Sharpe Ratio"] == 0.0
    assert metrics["Max Drawdown"] == 0.0
    assert set(metrics.keys()) == set(METRIC_KEYS)


# ======================================================================
# Test 2: Drawdown edge cases
# ======================================================================

def test_max_drawdown_up_then_down() -> None:
    """Rise 50 % then fall to 1.2 → Max Drawdown == -0.2.

    Sequence: [0, 0.5, -0.2]
    Wealth:   [1, 1.5, 1.2]
    Peak: 1.5 → trough: 1.2 → drawdown: 1.2/1.5 - 1 = -0.2
    """
    returns = [0.0, 0.5, -0.2]
    metrics = calculate_metrics(returns, trading_days=252, risk_free_rate=0.0)
    assert metrics["Max Drawdown"] == pytest.approx(-0.2, abs=1e-10)


def test_max_drawdown_first_day_down() -> None:
    """First day -10 % → Max Drawdown == -0.1.

    Wealth starts at 1.0, after -10 % it's 0.9 → drawdown = 0.9/1.0 - 1 = -0.1.
    """
    returns = [-0.1]
    metrics = calculate_metrics(returns, trading_days=252, risk_free_rate=0.0)
    assert metrics["Max Drawdown"] == pytest.approx(-0.1, abs=1e-10)


def test_zero_volatility_sharpe_zero() -> None:
    """Zero-volatility sequence → Sharpe Ratio == 0.0."""
    returns = [0.001] * 5
    metrics = calculate_metrics(returns, trading_days=252, risk_free_rate=0.0)
    assert metrics["Sharpe Ratio"] == 0.0


# ======================================================================
# Test 3: compute_equal_weight_returns — 3 stocks, 5 days
# ======================================================================

def test_equal_weight_returns_precision() -> None:
    """3 stocks, 5 days — synthetic prices.

    Day 1: prices [100, 50, 200]  → daily_return = 0.0 (first day)
    Day 2: prices [102, 51, 204]  → returns per stock: [0.02, 0.02, 0.02] → mean = 0.02
    Day 3: prices [105, 52, 210]  → returns: [0.02941176..., 0.01960784..., 0.02941176...]
    Day 4: prices [103, 53, 207]  → returns: [-0.01904761..., 0.01923076..., -0.01428571...]
    Day 5: prices [106, 54, 212]  → returns: [0.02912621..., 0.01886792..., 0.02415458...]
    """
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    tics = ["A", "B", "C"]
    prices = {
        "2024-01-01": [100.0, 50.0, 200.0],
        "2024-01-02": [102.0, 51.0, 204.0],
        "2024-01-03": [105.0, 52.0, 210.0],
        "2024-01-04": [103.0, 53.0, 207.0],
        "2024-01-05": [106.0, 54.0, 212.0],
    }

    rows = []
    for d in dates:
        for j, t in enumerate(tics):
            rows.append({"date": d, "tic": t, "close": prices[d][j]})
    df = pd.DataFrame(rows)

    result = compute_equal_weight_returns(df, date_col="date")

    # Check shape
    assert list(result.columns) == ["date", "daily_return"]
    assert len(result) == 5

    # First day must be 0.0
    assert result.loc[0, "daily_return"] == 0.0

    # Compute expected values
    price_matrix = np.array([prices[d] for d in dates])  # (5, 3)
    daily_rets = price_matrix[1:] / price_matrix[:-1] - 1.0  # (4, 3)
    expected_means = daily_rets.mean(axis=1)  # (4,)

    for i in range(1, 5):
        assert result.loc[i, "daily_return"] == pytest.approx(expected_means[i - 1], abs=1e-10), (
            f"Day {i}: expected {expected_means[i - 1]}, got {result.loc[i, 'daily_return']}"
        )

    # Verify date order
    assert result["date"].tolist() == dates


# ======================================================================
# Test 4: generate_comparison_report produces all expected files
# ======================================================================

def test_generate_comparison_report(tmp_path: Path) -> None:
    """Verify that generate_comparison_report creates all expected files."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D").strftime("%Y-%m-%d").tolist()

    # Strategy A: constant +0.5 %
    df_a = pd.DataFrame({"date": dates, "daily_return": [0.0] + [0.005] * 9})
    # Strategy B: constant +1.0 %
    df_b = pd.DataFrame({"date": dates, "daily_return": [0.0] + [0.01] * 9})
    # Strategy C: random walk
    np.random.seed(42)
    r_c = np.random.normal(0.001, 0.01, 10)
    r_c[0] = 0.0
    df_c = pd.DataFrame({"date": dates, "daily_return": r_c})

    strategy_returns = {
        "StrategyA": df_a,
        "StrategyB": df_b,
        "StrategyC": df_c,
    }

    output_dir = tmp_path / "output"
    figures_dir = tmp_path / "figures"

    result_df = generate_comparison_report(
        strategy_returns,
        output_dir=output_dir,
        figures_dir=figures_dir,
        prefix="test_baseline",
        trading_days=252,
    )

    # Check returned DataFrame shape
    assert list(result_df.columns) == ["metric"] + list(strategy_returns.keys())
    assert len(result_df) == len(METRIC_KEYS)

    # Check JSON
    json_path = output_dir / "test_baseline_metrics.json"
    assert json_path.exists()
    with open(json_path) as f:
        data = json.load(f)
    assert set(data.keys()) == {"StrategyA", "StrategyB", "StrategyC"}
    for name in data:
        assert set(data[name].keys()) == set(METRIC_KEYS)

    # Check CSV
    csv_path = output_dir / "test_baseline_comparison.csv"
    assert csv_path.exists()
    csv_df = pd.read_csv(csv_path)
    assert list(csv_df.columns) == ["metric"] + list(strategy_returns.keys())

    # Check Markdown
    md_path = output_dir / "test_baseline_comparison.md"
    assert md_path.exists()
    content = md_path.read_text()
    assert "Comparison Report" in content
    assert "StrategyA" in content
    assert "StrategyB" in content
    assert "StrategyC" in content

    # Check PNGs
    cum_png = figures_dir / "test_baseline_cumulative_return.png"
    dd_png = figures_dir / "test_baseline_drawdown.png"
    assert cum_png.exists()
    assert dd_png.exists()
    assert cum_png.stat().st_size > 0
    assert dd_png.stat().st_size > 0


# ======================================================================
# Additional edge-case tests
# ======================================================================

def test_empty_returns() -> None:
    """Empty input → all zeros."""
    metrics = calculate_metrics(pd.Series([], dtype=float))
    for k in METRIC_KEYS:
        assert metrics[k] == 0.0, f"{k} should be 0.0 for empty input"


def test_single_return() -> None:
    """Single return → annual volatility and sharpe are 0.0."""
    metrics = calculate_metrics([0.01], trading_days=252)
    assert metrics["Annual Volatility"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["Sharpe Ratio"] == 0.0
    assert metrics["Total Return"] == pytest.approx(0.01, abs=1e-12)


def test_nan_dropped() -> None:
    """NaN values are silently dropped."""
    returns = pd.Series([0.01, np.nan, 0.02, np.nan, -0.01])
    metrics = calculate_metrics(returns)
    # Should behave as if [0.01, 0.02, -0.01]
    expected = calculate_metrics([0.01, 0.02, -0.01])
    for k in METRIC_KEYS:
        assert metrics[k] == pytest.approx(expected[k], abs=1e-10)


def test_negative_terminal_wealth() -> None:
    """Terminal wealth <= 0 → annual_return = -1.0."""
    returns = [-2.0]  # wealth = -1.0
    metrics = calculate_metrics(returns, trading_days=252)
    assert metrics["Annual Return"] == -1.0