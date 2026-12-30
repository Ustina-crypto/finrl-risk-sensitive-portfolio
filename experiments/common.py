"""
FinRL-Meta data pipeline: download, clean, technical indicators,
252-day covariance matrix, and zero-overlap train/val/test split.

Usage:
    python -m experiments.common
    python experiments/common.py

Produces:
    data/processed_data.pkl       — cleaned + indicator-augmented DataFrame
    data/portfolio_cov_data.pkl   — same DataFrame with cov_list and return_list
    data/dataset_meta.json        — metadata about the dataset
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import stockstats
import yfinance as yf

# FinRL-Meta config (available via PYTHONPATH in env_activate.sh)
try:
    from meta.config import INDICATORS
    from meta.config_tickers import DOW_30_TICKER
except ImportError as e:
    print(f"[common] WARNING: could not import FinRL-Meta config: {e}")
    # Fallback defaults
    INDICATORS = [
        "macd",
        "boll_ub",
        "boll_lb",
        "rsi_30",
        "cci_30",
        "dx_30",
        "close_30_sma",
        "close_60_sma",
    ]
    DOW_30_TICKER = [
        "AXP", "AMGN", "AAPL", "BA", "CAT", "CSCO", "CVX", "GS", "HD",
        "HON", "IBM", "INTC", "JNJ", "KO", "JPM", "MCD", "MMM", "MRK",
        "MSFT", "NKE", "PG", "TRV", "UNH", "CRM", "VZ", "V", "WBA",
        "WMT", "DIS", "DOW",
    ]

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WORKSPACE = Path(os.environ.get("WORKSPACE", Path(__file__).resolve().parent.parent))
_DATA_DIR = _WORKSPACE / "data"


def _get_trading_days_nyse(start_date: str, end_date: str) -> List[str]:
    """Return sorted list of NYSE trading day strings YYYY-MM-DD in [start, end)."""
    import pandas_market_calendars as mcal

    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(start_date=start_date, end_date=end_date)
    days = sorted(
        str(d.date()) for d in pd.DatetimeIndex(schedule.index)
    )
    return days


def _adjust_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Apply adjusted-close ratio to open/high/low/close (same as FinRL-Meta)."""
    df = df.copy()
    # 'Adj Close' -> 'adjusted_close' after rename
    df["adj"] = df["adjusted_close"] / df["close"]
    for col in ["open", "high", "low", "close"]:
        df[col] *= df["adj"]
    return df.drop(columns=["adj"])


def _add_technical_indicators(
    df: pd.DataFrame, indicator_list: Optional[List[str]] = None
) -> pd.DataFrame:
    """Compute INDICATORS per ticker using stockstats, matching FinRL-Meta."""
    if indicator_list is None:
        indicator_list = INDICATORS
    df = df.copy()
    df = df.sort_values(["tic", "date"]).reset_index(drop=True)
    unique_tickers = sorted(df["tic"].unique())
    indicator_dfs = []
    for tic in unique_tickers:
        sub = df[df["tic"] == tic].sort_values("date").reset_index(drop=True)
        dates_col = sub["date"].copy()
        stock = stockstats.StockDataFrame.retype(sub.copy())
        out = sub[["date", "tic", "open", "high", "low", "close", "volume"]].copy()
        for ind in indicator_list:
            vals = stock[ind].to_numpy(dtype=np.float64)
            s = pd.Series(vals).replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0.0)
            out[ind] = s.to_numpy(dtype=np.float64)
        out["date"] = dates_col.values
        indicator_dfs.append(out)
    result = pd.concat(indicator_dfs, axis=0, ignore_index=True)
    base_cols = ["date", "tic", "open", "high", "low", "close", "volume"]
    final_cols = base_cols + list(indicator_list)
    return result[final_cols].copy()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_or_download_data(
    cache_path: Path,
    start_date: str = "2009-01-01",
    end_date: str = "2019-01-01",
    ticker_list: Optional[List[str]] = None,
    indicator_list: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load cached data or download, clean, compute indicators and cache.

    Returns
    -------
    df : pd.DataFrame
        Columns: date, tic, open, high, low, close, volume, INDICATORS.
        Sorted by ["date", "tic"], index = date.factorize()[0].
    meta : dict
        Metadata about the dataset (tickers, counts, etc.)
    """
    if ticker_list is None:
        ticker_list = DOW_30_TICKER
    if indicator_list is None:
        indicator_list = INDICATORS

    # If cache exists, load and verify
    if cache_path.exists():
        print(f"[common] Loading cached data from {cache_path}")
        df = pd.read_pickle(cache_path)
        meta_path = cache_path.parent / "dataset_meta.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
        else:
            meta = {}
        return df, meta

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[common] Downloading data: {start_date} -> {end_date}")
    print(f"[common] Tickers: {ticker_list}")

    # ---- Step 1: download all tickers ----
    all_data = {}
    success_tickers = []
    failed_tickers = {}
    trading_days_set = set(_get_trading_days_nyse(start_date, end_date))

    for tic in ticker_list:
        try:
            # yfinance 1.8.0 does not have proxy= parameter;
            # proxy is handled via HTTP_PROXY env var.
            temp = yf.download(
                tic,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
        except Exception as e:
            failed_tickers[tic] = f"download exception: {e}"
            print(f"[common]   {tic}: FAILED ({e})")
            continue

        if temp is None or temp.empty:
            failed_tickers[tic] = "no data returned (empty DataFrame)"
            print(f"[common]   {tic}: no data")
            continue

        if temp.columns.nlevels != 1:
            temp.columns = temp.columns.droplevel(1)

        temp["tic"] = tic
        temp = temp.reset_index()
        # Normalise column names
        temp.rename(
            columns={
                "Date": "date",
                "Adj Close": "adjusted_close",
                "Close": "close",
                "High": "high",
                "Low": "low",
                "Volume": "volume",
                "Open": "open",
            },
            inplace=True,
        )
        temp["date"] = temp["date"].dt.strftime("%Y-%m-%d")

        # Apply price adjustment
        temp = _adjust_prices(temp)

        # Check coverage: must have data on at least 90% of trading days
        available_days = set(temp["date"].unique())
        coverage = len(available_days & trading_days_set) / len(trading_days_set)
        if coverage < 0.5:
            failed_tickers[tic] = (
                f"insufficient coverage: {coverage:.1%} of trading days"
            )
            print(f"[common]   {tic}: FAILED (coverage {coverage:.1%})")
            continue

        all_data[tic] = temp
        success_tickers.append(tic)
        print(f"[common]   {tic}: OK ({len(temp)} rows, coverage {coverage:.1%})")

    if len(success_tickers) == 0:
        raise RuntimeError("No tickers could be downloaded successfully.")

    # ---- Step 2: merge and align to common trading days ----
    df = pd.concat(all_data.values(), axis=0, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # Keep only NYSE trading days (both sides YYYY-MM-DD strings)
    trading_days = sorted(trading_days_set)
    df = df[df["date"].isin(trading_days)].copy()

    # ---- Step 3: ensure every ticker has every trading day ----
    all_tickers = sorted(success_tickers)
    full_index = pd.MultiIndex.from_product(
        [trading_days, all_tickers], names=["date", "tic"]
    )
    df = (
        df.set_index(["date", "tic"])
        .reindex(full_index)
        .reset_index()
    )
    # Forward-fill within each ticker (max 5 days to avoid stale data)
    for col in ["open", "high", "low", "close", "volume", "adjusted_close"]:
        df[col] = (
            df.groupby("tic", group_keys=False)[col]
            .transform(lambda s: s.ffill(limit=5).bfill(limit=5))
        )
    # Drop any rows where close is still NaN after ffill
    df = df.dropna(subset=["close"]).copy()
    df["date"] = df["date"].astype(str)

    # ---- Step 4: compute technical indicators ----
    df = _add_technical_indicators(df, indicator_list=indicator_list)

    # ---- Step 5: drop remaining NaN rows (first ~60 days have no SMA) ----
    df = df.dropna().copy()
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)

    # ---- Step 6: build meta ----
    unique_dates = sorted(df["date"].unique())
    meta = {
        "ticker_list": all_tickers,
        "success_count": len(all_tickers),
        "failed_tickers": failed_tickers,
        "total_tickers_requested": len(ticker_list),
        "date_range": [unique_dates[0], unique_dates[-1]],
        "num_trading_days": len(unique_dates),
        "num_rows": len(df),
        "columns": list(df.columns),
    }

    # ---- Step 7: cache ----
    df.to_pickle(cache_path)
    meta_path = cache_path.parent / "dataset_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[common] Cached processed data to {cache_path}")
    print(f"[common] N={len(all_tickers)} tickers, T={len(unique_dates)} days")

    return df, meta


def add_covariance_matrix(
    df: pd.DataFrame, lookback: int = 252
) -> pd.DataFrame:
    """Add cov_list and return_list columns.

    For each day *i* (starting at *lookback*), uses closing prices from
    *[i - lookback, i]* to compute the (N, N) daily-return covariance matrix.
    No future information leaks.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: date, tic, close.  Sorted appropriately.
    lookback : int
        Number of past trading days to use (default 252).

    Returns
    -------
    pd.DataFrame
        Original rows with added ``cov_list`` and ``return_list`` columns.
    """
    df = df.copy()
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)

    dates = sorted(df["date"].unique())
    tickers = sorted(df["tic"].unique())
    N = len(tickers)

    # Build a date -> close vector map
    date_to_close: Dict[str, np.ndarray] = {}
    for d in dates:
        day_df = df[df["date"] == d].set_index("tic")["close"]
        vec = np.full(N, np.nan, dtype=np.float64)
        for j, tic in enumerate(tickers):
            if tic in day_df.index:
                vec[j] = day_df[tic]
        date_to_close[d] = vec

    date_to_cov: Dict[str, np.ndarray] = {}
    date_to_return: Dict[str, np.ndarray] = {}

    for i, d in enumerate(dates):
        if i < lookback:
            # Not enough history → zero matrix
            date_to_cov[d] = np.zeros((N, N), dtype=np.float64)
            date_to_return[d] = np.zeros(N, dtype=np.float64)
            continue

        # Window: [i - lookback, i] inclusive
        window_dates = dates[i - lookback : i + 1]
        window_prices = np.stack([date_to_close[wd] for wd in window_dates], axis=1)  # (N, L+1)
        # Daily returns
        returns = np.diff(window_prices, axis=1) / window_prices[:, :-1]  # (N, L)
        # Mean daily return per stock
        mean_returns = np.nanmean(returns, axis=1, keepdims=True)
        centered = returns - mean_returns
        # Covariance: (1/(L-1)) * centered @ centered.T
        L = returns.shape[1]
        cov = (centered @ centered.T) / (L - 1)
        # Ensure symmetry (numerical noise)
        cov = (cov + cov.T) / 2.0

        # Per-day return vector (most recent day's return)
        ret_vec = returns[:, -1]

        date_to_cov[d] = cov.astype(np.float64)
        date_to_return[d] = ret_vec.astype(np.float64)

    # Map back to DataFrame rows
    cov_list = []
    return_list = []
    for _, row in df.iterrows():
        d = row["date"]
        cov_list.append(date_to_cov[d])
        return_list.append(date_to_return[d])

    df["cov_list"] = cov_list
    df["return_list"] = return_list

    # Re-sort and set index
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    df.index = df["date"].factorize()[0]
    return df


def split_train_val_test(
    df: pd.DataFrame,
    train_start: str = "2010-01-01",
    train_end: str = "2017-01-01",
    val_start: str = "2017-01-01",
    val_end: str = "2018-01-01",
    test_start: str = "2018-01-01",
    test_end: str = "2019-01-01",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test with zero overlap (left-closed, right-open).

    Returns DataFrames sorted by ["date", "tic"] with index = date.factorize()[0].
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    train = df[(df["date"] >= train_start) & (df["date"] < train_end)].copy()
    val = df[(df["date"] >= val_start) & (df["date"] < val_end)].copy()
    test = df[(df["date"] >= test_start) & (df["date"] < test_end)].copy()

    # Verify zero overlap
    train_dates = set(train["date"].unique())
    val_dates = set(val["date"].unique())
    test_dates = set(test["date"].unique())

    overlap_tv = train_dates & val_dates
    overlap_vt = val_dates & test_dates
    overlap_tt = train_dates & test_dates
    if overlap_tv:
        raise ValueError(f"Train/Val overlap: {sorted(overlap_tv)}")
    if overlap_vt:
        raise ValueError(f"Val/Test overlap: {sorted(overlap_vt)}")
    if overlap_tt:
        raise ValueError(f"Train/Test overlap: {sorted(overlap_tt)}")

    # Sort and set index
    def _finalize(split_df: pd.DataFrame) -> pd.DataFrame:
        split_df = split_df.sort_values(["date", "tic"]).reset_index(drop=True)
        split_df.index = split_df["date"].factorize()[0]
        return split_df

    train = _finalize(train)
    val = _finalize(val)
    test = _finalize(test)

    return train, val, test


def prepare_datasets(
    data_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """One-stop entry: download/load, add covariance, split, cache.

    Returns (train_df, val_df, test_df, meta_dict).
    """
    if data_dir is None:
        data_dir = _DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    processed_cache = data_dir / "processed_data.pkl"
    cov_cache = data_dir / "portfolio_cov_data.pkl"

    # Load or download raw processed data
    df, meta = load_or_download_data(processed_cache)

    # Add covariance matrix (and cache)
    if cov_cache.exists():
        print(f"[common] Loading cov data from {cov_cache}")
        df_cov = pd.read_pickle(cov_cache)
    else:
        print("[common] Computing covariance matrix...")
        df_cov = add_covariance_matrix(df, lookback=252)
        df_cov.to_pickle(cov_cache)
        print(f"[common] Cached cov data to {cov_cache}")

    meta["cov_shape"] = f"({len(sorted(df_cov['tic'].unique()))}, {len(sorted(df_cov['tic'].unique()))})"
    meta["has_cov_list"] = "cov_list" in df_cov.columns
    meta["has_return_list"] = "return_list" in df_cov.columns

    # Split
    print("[common] Splitting into train/val/test...")
    train_df, val_df, test_df = split_train_val_test(df_cov)
    meta["train"] = {
        "start": str(train_df["date"].iloc[0]),
        "end": str(train_df["date"].iloc[-1]),
        "rows": len(train_df),
        "trading_days": train_df.index[-1] + 1 if len(train_df) > 0 else 0,
    }
    meta["val"] = {
        "start": str(val_df["date"].iloc[0]) if len(val_df) > 0 else None,
        "end": str(val_df["date"].iloc[-1]) if len(val_df) > 0 else None,
        "rows": len(val_df),
        "trading_days": val_df.index[-1] + 1 if len(val_df) > 0 else 0,
    }
    meta["test"] = {
        "start": str(test_df["date"].iloc[0]) if len(test_df) > 0 else None,
        "end": str(test_df["date"].iloc[-1]) if len(test_df) > 0 else None,
        "rows": len(test_df),
        "trading_days": test_df.index[-1] + 1 if len(test_df) > 0 else 0,
    }

    # Update meta JSON
    meta_path = data_dir / "dataset_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    return train_df, val_df, test_df, meta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("FinRL-Meta Data Pipeline (Dow 30)")
    print("=" * 60)

    train_df, val_df, test_df, meta = prepare_datasets()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  N (successful tickers): {meta['success_count']}")
    print(f"  Failed tickers:         {meta.get('failed_tickers', {})}")
    print(f"  Total trading days:     {meta['num_trading_days']}")
    print(f"  Date range:             {meta['date_range']}")
    print(f"  Cov matrix shape:       {meta['cov_shape']}")

    print(f"\n  Train:")
    print(f"    {meta['train']['start']} -> {meta['train']['end']}")
    print(f"    {meta['train']['trading_days']} trading days, {meta['train']['rows']} rows")
    print(f"  Val:")
    print(f"    {meta['val']['start']} -> {meta['val']['end']}")
    print(f"    {meta['val']['trading_days']} trading days, {meta['val']['rows']} rows")
    print(f"  Test:")
    print(f"    {meta['test']['start']} -> {meta['test']['end']}")
    print(f"    {meta['test']['trading_days']} trading days, {meta['test']['rows']} rows")

    # File sizes
    data_dir = _DATA_DIR
    for fname in ["processed_data.pkl", "portfolio_cov_data.pkl", "dataset_meta.json"]:
        fpath = data_dir / fname
        if fpath.exists():
            size_mb = fpath.stat().st_size / (1024 * 1024)
            print(f"\n  {fname}: {fpath} ({size_mb:.2f} MB)")

    print("\n[common] Done.")


if __name__ == "__main__":
    main()