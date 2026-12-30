"""Unified financial evaluation metrics for the FinRL-Meta workspace.

All metrics operate on daily portfolio return series (e.g. 0.003, -0.002).
A day-1 placeholder return of 0.0 (as emitted by StockPortfolioEnv's
``portfolio_return_memory = [0, r_1, ..., r_{T-1}]``) is kept in the series:
it is included in length-based annualization but contributes nothing to
compounding, so it matches StockPortfolioEnv.save_asset_memory() exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_KEYS = (
    "Total Return",
    "Annual Return",
    "Annual Volatility",
    "Sharpe Ratio",
    "Max Drawdown",
)


def _to_series(returns) -> pd.Series:
    """Normalise *returns* to a 0-indexed ``pd.Series``."""
    if isinstance(returns, pd.Series):
        return returns.reset_index(drop=True)
    return pd.Series(list(returns))


def calculate_metrics(
    returns,
    trading_days: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Compute the five standard evaluation metrics from daily returns.

    Parameters
    ----------
    returns:
        Daily portfolio returns as ``pd.Series``, ``np.ndarray`` or ``list``.
        NaN values are dropped before computation.
    trading_days:
        Number of trading days per year used for annualization.
    risk_free_rate:
        Annual risk-free rate used for the Sharpe ratio.

    Returns
    -------
    dict with keys exactly: ``Total Return``, ``Annual Return``,
    ``Annual Volatility``, ``Sharpe Ratio``, ``Max Drawdown``.
    """
    s = _to_series(returns)
    s = s.dropna().astype(float).reset_index(drop=True)
    n = len(s)
    if n == 0:
        return {k: 0.0 for k in METRIC_KEYS}

    wealth = (1.0 + s).cumprod()

    # Total Return
    total_return = float(wealth.iloc[-1] - 1.0)

    # Annual Return: geometric annualization.
    # Guard against non-positive terminal wealth (undefined fractional power).
    if wealth.iloc[-1] > 0:
        annual_return = float(wealth.iloc[-1] ** (trading_days / n) - 1.0)
    else:
        annual_return = -1.0

    # Annual Volatility: sample std (ddof=1) of daily returns.
    if n >= 2:
        annual_volatility = float(s.std(ddof=1) * np.sqrt(trading_days))
    else:
        annual_volatility = 0.0

    # Sharpe Ratio on excess daily returns.
    if n >= 2:
        excess = s - risk_free_rate / trading_days
        std = excess.std(ddof=1)
        if std is not None and std > 1e-12:
            sharpe = float(np.sqrt(trading_days) * excess.mean() / std)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    # Max Drawdown
    max_drawdown = float(compute_drawdown_series(s).min())

    return {
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Annual Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
    }


def compute_drawdown_series(returns) -> pd.Series:
    """Daily drawdown series relative to the running max including the
    initial wealth of 1.0, index-aligned with ``returns``.

    A drop on the very first day counts as drawdown relative to 1.0.
    """
    s = _to_series(returns).dropna().astype(float).reset_index(drop=True)
    wealth = (1.0 + s).cumprod()
    wealth_with_init = pd.concat(
        [pd.Series([1.0]), wealth.reset_index(drop=True)]
    ).reset_index(drop=True)
    drawdown = wealth_with_init / wealth_with_init.cummax() - 1.0
    # Return only the drawdown values for the trading days (drop the initial 1.0)
    return drawdown.iloc[1:].reset_index(drop=True)


def compute_equal_weight_returns(
    df_split: pd.DataFrame,
    date_col: str = "date",
) -> pd.DataFrame:
    """Compute daily equal-weighted portfolio returns from a split DataFrame.

    Parameters
    ----------
    df_split:
        DataFrame with columns ``date_col`` (either ``"date"`` or ``"time"``),
        ``"tic"`` and ``"close"``.  The date column is automatically renamed
        to ``"date"`` if it is ``"time"``.
    date_col:
        Name of the date column (``"date"`` or ``"time"``).

    Returns
    -------
    pd.DataFrame
        Columns ``["date", "daily_return"]`` sorted by date ascending.
        The first row has ``daily_return = 0.0``; subsequent rows are the
        equal-weighted mean of daily returns across all tickers.
    """
    df = df_split.copy()

    # Normalise date column
    if date_col == "time":
        df = df.rename(columns={"time": "date"})
    elif date_col != "date":
        df = df.rename(columns={date_col: "date"})

    # Sort and build a date x tic pivot of close prices
    df = df.sort_values(["date", "tic"]).reset_index(drop=True)
    prices = df.pivot_table(index="date", columns="tic", values="close", aggfunc="first")

    # Sort index ascending
    prices = prices.sort_index()

    # Daily returns: pct_change, then equal-weight mean across tickers
    daily_rets = prices.pct_change().iloc[1:].mean(axis=1)

    # Build result: first day is 0.0
    result_dates = prices.index.tolist()
    result = pd.DataFrame({"date": result_dates, "daily_return": 0.0})
    result.loc[1:, "daily_return"] = daily_rets.values
    result = result.reset_index(drop=True)

    return result