"""Behavioral checks for portfolio transitions and complete SB3 evaluation."""
import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
from experiments.env_wrapper import PortfolioAllocationEnv, evaluate_policy_on_env
from experiments.metrics import compute_equal_weight_returns


@pytest.fixture
def frame():
    rows = []
    for t, prices in enumerate([(100, 100), (110, 90), (121, 99), (120, 100)]):
        for i, tic in enumerate(['A', 'B']):
            rows.append(dict(date=pd.Timestamp('2020-01-01') + pd.Timedelta(days=t),
                             tic=tic, close=prices[i], signal=t + i,
                             cov_list=np.diag([0.0001, 0.0004]) * (t + 1)))
    return pd.DataFrame(rows).sample(frac=1, random_state=42)


def make_env(frame, **kwargs):
    return PortfolioAllocationEnv(frame, 2, tech_indicator_list=['signal'], **kwargs)


def test_gymnasium_contract(frame):
    env = make_env(frame)
    check_env(env, warn=True)
    obs, info = env.reset(seed=42)
    assert obs.shape == (3, 2) and obs.dtype == np.float32
    assert info == {}
    np.testing.assert_array_equal(obs[-1], [0, 1])


@pytest.mark.parametrize('action', [[.25, .75], [.25, .7500001], [-3, 2], [1e300, -1e300], [0, 0]])
def test_action_normalization(frame, action):
    env = make_env(frame)
    env.step(np.array(action))
    weights = env.actions_memory[-1]
    assert np.isfinite(weights).all() and (weights >= 0).all()
    assert np.sum(weights) == pytest.approx(1., abs=1e-15)
    if action == [.25, .75]:
        np.testing.assert_array_equal(weights, action)


def test_original_reward_is_unscaled_asset_value(frame):
    env = make_env(frame, reward_scaling=1e-4)
    _, reward, terminated, truncated, info = env.step(np.array([.75, .25]))
    assert reward == pytest.approx(1050000)
    assert reward == env.portfolio_value
    assert not terminated and not truncated and 'data' not in info


def test_risk_reward_uses_pre_action_covariance(frame):
    env = make_env(frame, reward_mode='risk_sensitive', risk_lambda=.3, risk_reward_scale=1000)
    _, reward, *_ = env.step(np.array([.75, .25]))
    expected = 1000 * (np.log(1.05) - .3 * np.sqrt(252 * .00008125))
    assert reward == pytest.approx(expected)


def test_optional_transaction_cost(frame):
    env = make_env(frame, apply_transaction_cost=True)
    env.step(np.array([.75, .25]))
    assert env.portfolio_return_memory[-1] == pytest.approx(.05 - .00025)


def test_sb3_evaluation_keeps_all_dates(frame):
    env = make_env(frame)
    model = A2C('MlpPolicy', env, n_steps=5, seed=42, device='cpu')
    model.learn(total_timesteps=20)
    ret, actions = evaluate_policy_on_env(model, env)
    assert len(ret) == len(actions) == 4
    assert ret.daily_return.iloc[0] == 0.
    assert env.time_index == 3
    assert (actions.values >= 0).all()
    np.testing.assert_allclose(actions.sum(axis=1), 1., atol=1e-15)
    pd.testing.assert_series_equal(ret.date, compute_equal_weight_returns(frame).date)
    assert list(actions.columns) == ['A', 'B']
    obs, info = env.reset(seed=42)
    assert len(env.asset_memory) == 1 and env.portfolio_value == 1000000


def test_time_column_and_last_transition(frame):
    env = make_env(frame.rename(columns={'date': 'time'}))
    for t in range(3):
        _, _, terminated, truncated, _ = env.step(np.array([.5, .5]))
        assert terminated == (t == 2) and not truncated
    assert len(env.save_asset_memory()) == 4
    np.testing.assert_allclose(env.save_asset_memory().daily_return,
                               compute_equal_weight_returns(frame).daily_return)
