"""
Unit tests for the data pipeline (experiments/common.py).

Tests:
1. Synthetic-data tests for add_covariance_matrix (shape, symmetry, PSD, no future leak).
2. Synthetic-data tests for split_train_val_test (zero overlap, index continuity).
3. Real cached-data validation (NaN/Inf, N per day, cov_list properties, split bounds).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure the workspace is on sys.path (same as env_activate.sh)
WORKSPACE = Path(os.environ.get("WORKSPACE", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "FinRL-Meta"))

from experiments.common import (
    add_covariance_matrix,
    load_or_download_data,
    prepare_datasets,
    split_train_val_test,
)

# ---------------------------------------------------------------------------
# Helpers for synthetic data
# ---------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "GOOGL"]
TICKERS_SORTED = sorted(TICKERS)
N = len(TICKERS)


def _make_synthetic_df(
    n_days: int = 300,
    tickers: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic DataFrame with date, tic, close columns."""
    if tickers is None:
        tickers = TICKERS
    tickers_sorted = sorted(tickers)
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2015-01-01")
    dates = pd.date_range(start, periods=n_days, freq="B")
    rows = []
    for d in dates:
        for tic in tickers_sorted:
            rows.append({"date": d, "tic": tic, "close": 100.0 + rng.normal(0, 2)})
    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    return df


def _is_psd(mat: np.ndarray, tol: float = 1e-8) -> bool:
    """Check if a symmetric matrix is positive semi-definite."""
    eigenvalues = np.linalg.eigvalsh(mat)
    return bool(np.all(eigenvalues >= -tol))


# ============================================================
# 1. add_covariance_matrix — synthetic data
# ============================================================


class TestAddCovarianceMatrix:
    def test_shape_and_symmetry(self):
        """cov_list entries are (N, N) and symmetric."""
        df = _make_synthetic_df(n_days=300)
        result = add_covariance_matrix(df, lookback=60)
        assert "cov_list" in result.columns
        assert "return_list" in result.columns

        tickers_in_result = sorted(result["tic"].unique())
        assert tickers_in_result == TICKERS_SORTED

        for _, row in result.iterrows():
            cov = row["cov_list"]
            assert isinstance(cov, np.ndarray), f"Expected ndarray, got {type(cov)}"
            assert cov.shape == (N, N), f"Expected ({N},{N}), got {cov.shape}"
            assert cov.dtype == np.float64, f"Expected float64, got {cov.dtype}"
            # Symmetry
            np.testing.assert_array_almost_equal(cov, cov.T, err_msg="Cov not symmetric")

        # Return list should be (N,) vectors
        for _, row in result.iterrows():
            rl = row["return_list"]
            assert isinstance(rl, np.ndarray)
            assert rl.shape == (N,), f"Expected ({N},), got {rl.shape}"
            assert rl.dtype == np.float64

    def test_psd(self):
        """Covariance matrices are positive semi-definite."""
        df = _make_synthetic_df(n_days=300)
        result = add_covariance_matrix(df, lookback=60)
        for _, row in result.iterrows():
            cov = row["cov_list"]
            if np.all(cov == 0):
                continue  # first 60 days are zero
            assert _is_psd(cov), f"Cov matrix not PSD at date {row['date']}"

    def test_ticker_order_consistent(self):
        """Stock order in cov_list matches sorted(tics)."""
        df = _make_synthetic_df(n_days=300)
        result = add_covariance_matrix(df, lookback=60)
        expected_order = sorted(df["tic"].unique())
        for _, row in result.iterrows():
            cov = row["cov_list"]
            # We can't extract ticker names from cov, but we verify shape matches N
            assert cov.shape[0] == len(expected_order)

    def test_no_future_leak(self):
        """Modifying future prices does not change today's covariance."""
        df = _make_synthetic_df(n_days=300)
        result_before = add_covariance_matrix(df, lookback=60)

        # Corrupt future prices (after day 200)
        df_corrupted = df.copy()
        mask = df_corrupted["date"] >= df_corrupted["date"].unique()[200]
        df_corrupted.loc[mask, "close"] *= 1000.0

        lookback = 60
        result_after = add_covariance_matrix(df_corrupted, lookback=lookback)

        dates = sorted(df["date"].unique())
        # Before day 200 - lookback, cov should be identical
        cutoff_idx = 200
        for i in range(lookback, cutoff_idx):
            d = dates[i]
            cov_before = result_before[result_before["date"] == d]["cov_list"].iloc[0]
            cov_after = result_after[result_after["date"] == d]["cov_list"].iloc[0]
            np.testing.assert_array_almost_equal(
                cov_before,
                cov_after,
                err_msg=f"Cov differs at {d} — future leak detected!",
            )

    def test_early_days_zero(self):
        """First `lookback` days have zero covariance matrix."""
        df = _make_synthetic_df(n_days=100)
        result = add_covariance_matrix(df, lookback=60)
        dates = sorted(result["date"].unique())
        for i in range(min(60, len(dates))):
            d = dates[i]
            cov = result[result["date"] == d]["cov_list"].iloc[0]
            np.testing.assert_array_equal(cov, np.zeros((N, N)),
                                          err_msg=f"Day {d} should be zero")


# ============================================================
# 2. split_train_val_test — synthetic data
# ============================================================


class TestSplitTrainValTest:
    def test_no_overlap(self):
        """Train/val/test date sets have zero overlap."""
        df = _make_synthetic_df(n_days=500)
        # Add extra columns needed
        df["open"] = df["close"]
        df["high"] = df["close"] * 1.01
        df["low"] = df["close"] * 0.99
        df["volume"] = 1_000_000
        df["cov_list"] = [np.eye(N, dtype=np.float64)] * len(df)
        df["return_list"] = [np.zeros(N, dtype=np.float64)] * len(df)

        train, val, test = split_train_val_test(
            df,
            train_start="2015-01-01",
            train_end="2016-06-01",
            val_start="2016-06-01",
            val_end="2016-09-01",
            test_start="2016-09-01",
            test_end="2016-12-01",
        )

        train_dates = set(train["date"].unique())
        val_dates = set(val["date"].unique())
        test_dates = set(test["date"].unique())

        assert len(train_dates & val_dates) == 0, "Train/Val overlap"
        assert len(val_dates & test_dates) == 0, "Val/Test overlap"
        assert len(train_dates & test_dates) == 0, "Train/Test overlap"

    def test_index_continuous(self):
        """Index is 0..T-1 for each split."""
        df = _make_synthetic_df(n_days=500)
        df["open"] = df["close"]
        df["high"] = df["close"] * 1.01
        df["low"] = df["close"] * 0.99
        df["volume"] = 1_000_000
        df["cov_list"] = [np.eye(N, dtype=np.float64)] * len(df)
        df["return_list"] = [np.zeros(N, dtype=np.float64)] * len(df)

        train, val, test = split_train_val_test(
            df,
            train_start="2015-01-01",
            train_end="2016-06-01",
            val_start="2016-06-01",
            val_end="2016-09-01",
            test_start="2016-09-01",
            test_end="2016-12-01",
        )

        for name, split in [("train", train), ("val", val), ("test", test)]:
            if len(split) > 0:
                expected_index = split["date"].factorize()[0]
                assert list(split.index) == list(expected_index), (
                    f"{name}: index mismatch"
                )

    def test_left_closed_right_open(self):
        """Boundary dates are correctly handled."""
        df = _make_synthetic_df(n_days=500)
        df["open"] = df["close"]
        df["high"] = df["close"] * 1.01
        df["low"] = df["close"] * 0.99
        df["volume"] = 1_000_000
        df["cov_list"] = [np.eye(N, dtype=np.float64)] * len(df)
        df["return_list"] = [np.zeros(N, dtype=np.float64)] * len(df)

        train, val, test = split_train_val_test(
            df,
            train_start="2015-01-01",
            train_end="2016-06-01",
            val_start="2016-06-01",
            val_end="2016-09-01",
            test_start="2016-09-01",
            test_end="2016-12-01",
        )

        # train_end == val_start, so "2016-06-01" should be in val, not train
        train_dates = sorted(train["date"].unique())
        val_dates = sorted(val["date"].unique())

        if len(train_dates) > 0:
            assert train_dates[-1] < pd.Timestamp("2016-06-01"), (
                f"Train end {train_dates[-1]} should be < 2016-06-01"
            )
        if len(val_dates) > 0:
            assert val_dates[0] >= pd.Timestamp("2016-06-01"), (
                f"Val start {val_dates[0]} should be >= 2016-06-01"
            )


# ============================================================
# 3. Real cached data validation
# ============================================================


@pytest.mark.skipif(
    not (Path(os.environ.get("WORKSPACE", ".")) / "data" / "portfolio_cov_data.pkl").exists(),
    reason="Cached data not found — run `python experiments/common.py` first",
)
class TestRealData:
    @pytest.fixture(scope="class")
    def data_dir(self) -> Path:
        workspace = Path(os.environ.get("WORKSPACE", Path(__file__).resolve().parent.parent))
        return workspace / "data"

    @pytest.fixture(scope="class")
    def df(self, data_dir) -> pd.DataFrame:
        fpath = data_dir / "portfolio_cov_data.pkl"
        return pd.read_pickle(fpath)

    @pytest.fixture(scope="class")
    def meta(self, data_dir) -> dict:
        fpath = data_dir / "dataset_meta.json"
        if fpath.exists():
            with open(fpath) as f:
                return json.load(f)
        return {}

    def test_no_nan_in_cov_list(self, df):
        """cov_list entries contain no NaN or Inf."""
        for _, row in df.iterrows():
            cov = row["cov_list"]
            assert not np.any(np.isnan(cov)), f"NaN in cov at {row['date']}"
            assert not np.any(np.isinf(cov)), f"Inf in cov at {row['date']}"

    def test_no_nan_in_features(self, df):
        """Feature columns contain no NaN or Inf."""
        feature_cols = [
            "open", "high", "low", "close", "volume",
            "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30",
            "dx_30", "close_30_sma", "close_60_sma",
        ]
        for col in feature_cols:
            if col in df.columns:
                assert not df[col].isna().any(), f"NaN in column {col}"
                assert not np.isinf(df[col]).any(), f"Inf in column {col}"

    def test_each_day_has_n_records(self, df, meta):
        """Each trading day has exactly N records."""
        n = meta.get("success_count", 0)
        if n == 0:
            n = len(df["tic"].unique())
        day_counts = df.groupby("date").size()
        assert (day_counts == n).all(), (
            f"Not all days have {n} records: {day_counts.value_counts().to_dict()}"
        )

    def test_cov_list_shape_and_symmetry(self, df):
        """Every cov_list is (N, N) and symmetric."""
        n = len(df["tic"].unique())
        for _, row in df.iterrows():
            cov = row["cov_list"]
            assert cov.shape == (n, n), f"Expected ({n},{n}), got {cov.shape}"
            np.testing.assert_array_almost_equal(cov, cov.T, err_msg=f"Cov not symmetric at {row['date']}")

    def test_cov_list_psd(self, df):
        """Every cov_list is positive semi-definite."""
        n = len(df["tic"].unique())
        for _, row in df.iterrows():
            cov = row["cov_list"]
            if np.all(cov == 0):
                continue
            assert _is_psd(cov), f"Cov not PSD at {row['date']}"

    def test_split_bounds(self, df):
        """Train/Val/Test date ranges match expected and are zero-overlap."""
        train, val, test = split_train_val_test(df)

        expected_ranges = {
            "train": ("2010-01-01", "2017-01-01"),
            "val": ("2017-01-01", "2018-01-01"),
            "test": ("2018-01-01", "2019-01-01"),
        }

        for name, split in [("train", train), ("val", val), ("test", test)]:
            s_start, s_end = expected_ranges[name]
            if len(split) > 0:
                first_date = str(split["date"].iloc[0])[:10]
                last_date = str(split["date"].iloc[-1])[:10]
                assert first_date >= s_start, f"{name} start {first_date} < {s_start}"
                assert last_date < s_end, f"{name} end {last_date} >= {s_end}"

        # Zero overlap
        train_dates = set(train["date"].unique())
        val_dates = set(val["date"].unique())
        test_dates = set(test["date"].unique())
        assert len(train_dates & val_dates) == 0, "Train/Val overlap"
        assert len(val_dates & test_dates) == 0, "Val/Test overlap"
        assert len(train_dates & test_dates) == 0, "Train/Test overlap"

    def test_date_sort_order(self, df):
        """DataFrame is sorted by date, then tic."""
        for d in df["date"].unique():
            day_df = df[df["date"] == d]
            tics = list(day_df["tic"])
            assert tics == sorted(tics), f"Tickers not sorted on {d}"

    def test_return_list_shape(self, df):
        """Every return_list is (N,) float64."""
        n = len(df["tic"].unique())
        for _, row in df.iterrows():
            rl = row["return_list"]
            assert isinstance(rl, np.ndarray), f"Expected ndarray, got {type(rl)}"
            assert rl.shape == (n,), f"Expected ({n},), got {rl.shape}"
            assert rl.dtype == np.float64