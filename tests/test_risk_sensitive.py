"""Tests for stage 3 risk-sensitive reward experiments."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.risk_sensitive import (
    _aggregate_seeds,
    _daily_turnover,
    _diagnose,
    _ex_ante_annual_vol,
    _select_best_lambda,
    METRIC_KEYS,
    DIAG_KEYS,
)


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def sample_results():
    """Simulate 2 seeds of 2 experiments for aggregation tests."""
    return [
        {
            "exp_id": "exp2_log_return",
            "display": "Log-return A2C (λ=0)",
            "seed": 42,
            "reward_mode": "risk_sensitive",
            "risk_lambda": 0.0,
            "test_metrics": {k: 0.1 for k in METRIC_KEYS},
            "val_metrics": {k: 0.15 for k in METRIC_KEYS},
            "test_diagnostics": {k: 0.05 for k in DIAG_KEYS},
            "val_diagnostics": {k: 0.06 for k in DIAG_KEYS},
        },
        {
            "exp_id": "exp2_log_return",
            "display": "Log-return A2C (λ=0)",
            "seed": 123,
            "reward_mode": "risk_sensitive",
            "risk_lambda": 0.0,
            "test_metrics": {k: 0.12 for k in METRIC_KEYS},
            "val_metrics": {k: 0.17 for k in METRIC_KEYS},
            "test_diagnostics": {k: 0.06 for k in DIAG_KEYS},
            "val_diagnostics": {k: 0.07 for k in DIAG_KEYS},
        },
        {
            "exp_id": "exp3_risk_0.001",
            "display": "Risk A2C (λ=0.001)",
            "seed": 42,
            "reward_mode": "risk_sensitive",
            "risk_lambda": 0.001,
            "test_metrics": {k: 0.08 for k in METRIC_KEYS},
            "val_metrics": {k: 0.18 for k in METRIC_KEYS},
            "test_diagnostics": {k: 0.04 for k in DIAG_KEYS},
            "val_diagnostics": {k: 0.05 for k in DIAG_KEYS},
        },
        {
            "exp_id": "exp3_risk_0.001",
            "display": "Risk A2C (λ=0.001)",
            "seed": 123,
            "reward_mode": "risk_sensitive",
            "risk_lambda": 0.001,
            "test_metrics": {k: 0.09 for k in METRIC_KEYS},
            "val_metrics": {k: 0.19 for k in METRIC_KEYS},
            "test_diagnostics": {k: 0.045 for k in DIAG_KEYS},
            "val_diagnostics": {k: 0.055 for k in DIAG_KEYS},
        },
    ]


@pytest.fixture
def sample_actions_df():
    """Small actions DataFrame for diagnostics tests."""
    dates = ["2018-01-02", "2018-01-03", "2018-01-04"]
    return pd.DataFrame(
        {
            "A": [0.6, 0.55, 0.5],
            "B": [0.4, 0.45, 0.5],
        },
        index=pd.Index(pd.to_datetime(dates), name="date"),
    )


@pytest.fixture
def sample_env_df():
    """Small env DataFrame matching sample_actions_df."""
    rows = []
    for d in ["2018-01-02", "2018-01-03", "2018-01-04"]:
        for i, tic in enumerate(["A", "B"]):
            cov = np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float64)
            rows.append({
                "date": d,
                "tic": tic,
                "close": 100.0 + i,
                "cov_list": cov,
            })
    return pd.DataFrame(rows)


# ── Aggregation tests ─────────────────────────────────────────────────────


class TestAggregation:
    def test_mean_std_calculation(self, sample_results):
        agg = _aggregate_seeds(sample_results, "exp2_log_return")
        assert agg is not None
        assert agg["exp_id"] == "exp2_log_return"
        for key in METRIC_KEYS:
            assert agg["test"][key]["mean"] == pytest.approx(0.11)
            assert agg["test"][key]["std"] == pytest.approx(0.0141421356, abs=1e-8)
        for key in DIAG_KEYS:
            assert agg["test"][key]["mean"] == pytest.approx(0.055)
            assert agg["test"][key]["std"] == pytest.approx(0.0070710678, abs=1e-8)

    def test_aggregation_all_experiments(self, sample_results):
        agg = _aggregate_seeds(sample_results, "exp3_risk_0.001")
        assert agg is not None
        assert agg["risk_lambda"] == 0.001
        assert agg["test"]["Sharpe Ratio"]["mean"] == pytest.approx(0.085)
        assert agg["val"]["Sharpe Ratio"]["mean"] == pytest.approx(0.185)

    def test_no_results_returns_none(self, sample_results):
        agg = _aggregate_seeds(sample_results, "nonexistent")
        assert agg is None


# ── Selection tests ───────────────────────────────────────────────────────


class TestSelection:
    def test_selects_highest_val_sharpe(self, sample_results):
        # Build aggregated from sample_results
        agg_exp2 = _aggregate_seeds(sample_results, "exp2_log_return")
        agg_exp3 = _aggregate_seeds(sample_results, "exp3_risk_0.001")
        aggregated = [agg_exp2, agg_exp3]
        best = _select_best_lambda(aggregated)
        assert best is not None
        # exp3 has higher val Sharpe (0.185 vs 0.16)
        assert best["selected_exp_id"] == "exp3_risk_0.001"
        assert best["selected_lambda"] == 0.001

    def test_excludes_original_and_equal_weight(self, sample_results):
        # Add exp1 and exp2, verify only exp2 is considered
        agg_exp1 = _aggregate_seeds(sample_results, "exp1_original")
        agg_exp2 = _aggregate_seeds(sample_results, "exp2_log_return")
        aggregated = [agg_exp1, agg_exp2]
        best = _select_best_lambda(aggregated)
        # Only exp2 is a candidate (exp1 excluded)
        assert best is not None
        assert best["selected_exp_id"] == "exp2_log_return"

    def test_empty_candidates_returns_none(self):
        assert _select_best_lambda([]) is None


# ── Diagnostics tests ─────────────────────────────────────────────────────


class TestDiagnostics:
    def test_ex_ante_annual_vol(self):
        weights = np.array([0.6, 0.4])
        cov = np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float64)
        expected_var = weights @ cov @ weights
        expected_vol = np.sqrt(expected_var * 252.0)
        result = _ex_ante_annual_vol(weights, cov)
        assert result == pytest.approx(float(expected_vol), abs=1e-10)

    def test_ex_ante_vol_zero_cov(self):
        weights = np.array([0.5, 0.5])
        cov = np.zeros((2, 2))
        assert _ex_ante_annual_vol(weights, cov) == pytest.approx(0.0)

    def test_daily_turnover(self):
        w1 = np.array([0.6, 0.4])
        w2 = np.array([0.5, 0.5])
        expected = 0.5 * (abs(0.5 - 0.6) + abs(0.5 - 0.4))
        assert _daily_turnover(w2, w1) == pytest.approx(expected)

    def test_daily_turnover_identical(self):
        w = np.array([0.6, 0.4])
        assert _daily_turnover(w, w) == pytest.approx(0.0)

    def test_diagnose_function(self, sample_actions_df, sample_env_df):
        result = _diagnose(sample_actions_df, sample_env_df)
        assert "Mean Ex-ante Ann. Vol" in result
        assert "Mean Daily Turnover" in result
        assert result["Mean Ex-ante Ann. Vol"] > 0
        assert result["Mean Daily Turnover"] >= 0

    def test_diagnose_turnover_first_day_zero(self, sample_actions_df, sample_env_df):
        result = _diagnose(sample_actions_df, sample_env_df)
        # 3 days, turnover[0]=0, turnover[1]>0, turnover[2]>0
        assert result["Mean Daily Turnover"] > 0


# ── End-to-end CLI test ───────────────────────────────────────────────────


class TestCLIEndToEnd:
    """Run risk_sensitive.py with minimal settings and verify outputs."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp = tmp_path
        self.output_dir = self.tmp / "results"
        self.figures_dir = self.tmp / "figures"
        self.models_dir = self.tmp / "models"
        self.output_dir.mkdir()
        self.figures_dir.mkdir()
        self.models_dir.mkdir()

    def test_cli_minimal_run(self):
        """Run with tiny timesteps, 1 seed, 1 lambda, verify all outputs."""
        cmd = [
            sys.executable, "-u",
            str(ROOT / "experiments" / "risk_sensitive.py"),
            "--timesteps", "20",
            "--seeds", "42",
            "--lambdas", "0.0,0.001",
            "--workers", "1",
            "--output-dir", str(self.output_dir),
            "--figures-dir", str(self.figures_dir),
            "--models-dir", str(self.models_dir),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
        assert result.returncode == 0, f"CLI failed: {result.stderr}"

        # Check JSON summary
        json_path = self.output_dir / "stage3_summary.json"
        assert json_path.exists(), f"Missing {json_path}"
        with open(json_path) as f:
            summary = json.load(f)
        assert "config" in summary
        assert "experiments" in summary
        assert len(summary["experiments"]) > 0

        # Check CSV summaries
        for csv_name in ["stage3_test_summary.csv", "stage3_val_summary.csv"]:
            csv_path = self.output_dir / csv_name
            assert csv_path.exists(), f"Missing {csv_path}"
            df = pd.read_csv(csv_path)
            assert len(df) > 0

        # Check Markdown
        md_path = self.output_dir / "stage3_comparison.md"
        assert md_path.exists(), f"Missing {md_path}"
        md_content = md_path.read_text()
        assert "Stage 3" in md_content
        assert "Test Set" in md_content

        # Check figures (non-empty PNGs)
        for fig_name in [
            "stage3_cumulative_return.png",
            "stage3_drawdown.png",
            "stage3_lambda_sensitivity.png",
        ]:
            fig_path = self.figures_dir / fig_name
            assert fig_path.exists(), f"Missing {fig_path}"
            assert fig_path.stat().st_size > 1000, f"{fig_name} too small"

        # Check per-seed outputs
        for exp_id in ["exp1_original", "exp2_log_return", "exp3_risk_0.001"]:
            seed_dir = self.output_dir / exp_id / "seed_42"
            assert (seed_dir / "daily_return.csv").exists()
            assert (seed_dir / "actions.csv").exists()
            assert (seed_dir / "val_daily_return.csv").exists()
            assert (seed_dir / "val_actions.csv").exists()
            assert (seed_dir / "metrics.json").exists()

            # Verify weight constraints (skip index column if present)
            actions = pd.read_csv(seed_dir / "actions.csv", index_col=0)
            weight_vals = actions.values.astype(np.float64)
            assert (weight_vals >= 0).all(), f"Weights negative in {exp_id}"
            sums = weight_vals.sum(axis=1)
            assert np.allclose(sums, 1.0, atol=1e-6), f"Weights not summing to 1 in {exp_id}"

            # Check model file
            model_path = self.models_dir / f"{exp_id}_seed42.zip"
            assert model_path.exists(), f"Missing model {model_path}"
            assert model_path.stat().st_size > 1000

    def test_cli_with_selection(self):
        """Verify validation selection logic works end-to-end."""
        cmd = [
            sys.executable, "-u",
            str(ROOT / "experiments" / "risk_sensitive.py"),
            "--timesteps", "20",
            "--seeds", "42,123",
            "--lambdas", "0.0,0.001,0.003",
            "--workers", "2",
            "--output-dir", str(self.output_dir),
            "--figures-dir", str(self.figures_dir),
            "--models-dir", str(self.models_dir),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
        assert result.returncode == 0, f"CLI failed: {result.stderr}"

        json_path = self.output_dir / "stage3_summary.json"
        with open(json_path) as f:
            summary = json.load(f)
        assert "selected_on_validation" in summary
        sel = summary["selected_on_validation"]
        assert sel is not None
        assert "selected_exp_id" in sel
        assert "selected_lambda" in sel
        assert sel["selected_lambda"] in [0.0, 0.001, 0.003]
        assert sel["val_sharpe_mean"] > -10

        # Verify all 4 experiments (3 RL + EW) are present
        exp_ids = [e["exp_id"] for e in summary["experiments"]]
        assert "equal_weight" in exp_ids
        assert "exp1_original" in exp_ids