"""Gymnasium portfolio environment preserving FinRL's asset-value reward.

Covariance axes must follow sorted ticker order, as in common.py. Action
memory records the weights earning each row's return; the initial row is
uniform with zero return. Baseline transaction costs are deliberately off.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv


class PortfolioAllocationEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, df: pd.DataFrame, stock_dim: int, hmax: int = 100,
                 initial_amount: float = 1_000_000.0,
                 transaction_cost_pct: float = 0.001, reward_scaling: float = 1e-4,
                 state_space: int | None = None, action_space: int | None = None,
                 tech_indicator_list: list[str] | None = None, lookback: int = 252,
                 reward_mode: str = 'original', risk_lambda: float = 0.0,
                 risk_reward_scale: float = 1000.0, apply_transaction_cost: bool = False,
                 date_col: str | None = None):
        super().__init__()
        if reward_mode not in ('original', 'risk_sensitive'):
            raise ValueError('Unknown reward_mode')
        if stock_dim < 1 or state_space not in (None, stock_dim) or action_space not in (None, stock_dim):
            raise ValueError('Space dimensions must match stock_dim')
        self.stock_dim = stock_dim
        self.hmax, self.initial_amount = hmax, float(initial_amount)
        self.transaction_cost_pct, self.reward_scaling = transaction_cost_pct, reward_scaling
        self.state_space, self.lookback = stock_dim, lookback
        self.tech_indicator_list = list(tech_indicator_list or [])
        self.reward_mode, self.risk_lambda = reward_mode, risk_lambda
        self.risk_reward_scale = risk_reward_scale
        self.apply_transaction_cost = apply_transaction_cost
        self.date_col = date_col or ('date' if 'date' in df else 'time')
        data = df.copy()
        data[self.date_col] = pd.to_datetime(data[self.date_col])
        data = data.sort_values([self.date_col, 'tic']).reset_index(drop=True)
        self.tickers = sorted(data.tic.unique())
        self.sorted_dates = sorted(data[self.date_col].unique())
        if len(self.tickers) != stock_dim or len(self.sorted_dates) < 2:
            raise ValueError('Need matching stock_dim and at least two dates')
        closes, covs, techs = [], [], []
        for _, group in data.groupby(self.date_col, sort=True):
            if group.tic.tolist() != self.tickers:
                raise ValueError('Every date must contain each ticker exactly once')
            cov = np.asarray(group.cov_list.iloc[0], dtype=np.float64)
            if cov.shape != (stock_dim, stock_dim):
                raise ValueError('Invalid covariance shape')
            closes.append(group.close.to_numpy(dtype=np.float64))
            covs.append(cov)
            techs.append(group[self.tech_indicator_list].to_numpy(dtype=np.float64).T)
        self.close_matrix = np.stack(closes)
        self.cov_matrices = np.stack(covs)
        self.tech_matrices = np.stack(techs)
        if (self.close_matrix <= 0).any() or any(
            not np.isfinite(a).all() for a in (self.close_matrix, self.cov_matrices, self.tech_matrices)
        ):
            raise ValueError('Prices must be positive and all observations finite')
        self.action_space = gym.spaces.Box(0., 1., shape=(stock_dim,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(stock_dim + len(self.tech_indicator_list), stock_dim), dtype=np.float32)
        self.reset()

    def _observation(self):
        return np.concatenate((self.cov_matrices[self.time_index],
                               self.tech_matrices[self.time_index]), axis=0).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.time_index = 0
        self.portfolio_value = self.initial_amount
        self.reward = 0.0
        self.date_memory = [self.sorted_dates[0]]
        self.portfolio_return_memory = [0.0]
        self.asset_memory = [self.initial_amount]
        self.actions_memory = [np.full(self.stock_dim, 1.0 / self.stock_dim)]
        return self._observation(), {}

    def step(self, actions):
        if self.time_index >= len(self.sorted_dates) - 1:
            raise RuntimeError('Episode ended; call reset before step')
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.stock_dim,) or not np.isfinite(actions).all():
            raise ValueError('Actions must be a finite stock_dim vector')
        with np.errstate(over='ignore'):
            total = actions.sum()
        if (actions >= 0).all() and np.isclose(total, 1., atol=1e-6, rtol=0.):
            weights = actions / total
        else:
            with np.errstate(over='ignore', under='ignore'):
                weights = np.exp(actions - actions.max())
            weights /= weights.sum()
        t = self.time_index
        portfolio_return = float(np.sum((self.close_matrix[t + 1] / self.close_matrix[t] - 1.) * weights))
        if self.apply_transaction_cost:
            portfolio_return -= float(.5 * np.abs(weights - self.actions_memory[-1]).sum() * self.transaction_cost_pct)
        self.portfolio_value *= 1. + portfolio_return
        if self.reward_mode == 'original':
            self.reward = float(self.portfolio_value)
        else:
            var = max(float(weights @ self.cov_matrices[t] @ weights), 0.)
            ann_vol = float(np.sqrt(var * 252.))
            log_ret = float(np.log(max(1. + portfolio_return, 1e-8)))
            self.reward = float(self.risk_reward_scale * (log_ret - self.risk_lambda * ann_vol))
        self.time_index += 1
        self.date_memory.append(self.sorted_dates[self.time_index])
        self.portfolio_return_memory.append(portfolio_return)
        self.asset_memory.append(self.portfolio_value)
        self.actions_memory.append(weights.copy())
        terminated = self.time_index == len(self.sorted_dates) - 1
        return self._observation(), self.reward, terminated, False, {}

    def save_asset_memory(self) -> pd.DataFrame:
        return pd.DataFrame({'date': self.date_memory, 'daily_return': self.portfolio_return_memory,
                             'portfolio_value': self.asset_memory})

    def save_action_memory(self) -> pd.DataFrame:
        return pd.DataFrame(self.actions_memory, columns=self.tickers,
                            index=pd.Index(self.date_memory, name='date'))

    def get_sb_env(self):
        """Return (vector environment, initial observation), matching FinRL."""
        env = DummyVecEnv([lambda: self])
        return env, env.reset()


def evaluate_policy_on_env(model, env: PortfolioAllocationEnv,
                           deterministic: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate directly so terminal memories survive SB3 auto-reset."""
    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return env.save_asset_memory(), env.save_action_memory()
