"""CPU A2C reproduction: python experiments/baseline.py --run-name baseline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

# Set before importing torch/SB3; all runtime artifacts live in the workspace.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
import stable_baselines3
from stable_baselines3 import A2C
from experiments.common import INDICATORS, prepare_datasets
from experiments.env_wrapper import PortfolioAllocationEnv, evaluate_policy_on_env
from experiments.metrics import calculate_metrics, compute_equal_weight_returns
from experiments.evaluate import generate_comparison_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=50000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-name', default='baseline')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--learning-rate', type=float, default=.0002)
    parser.add_argument('--n-steps', type=int, default=5)
    parser.add_argument('--ent-coef', type=float, default=.005)
    args = parser.parse_args()
    if args.timesteps <= 0 or args.n_steps <= 0:
        parser.error('timesteps and n-steps must be positive')
    if not args.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_name):
        parser.error('run-name must contain only letters, digits, underscores or hyphens')
    started = time.perf_counter()
    # Small MLPs train faster with a single CPU thread, avoiding host oversubscription.
    torch.set_num_threads(1)
    train, val, test, meta = prepare_datasets(ROOT / 'data')
    n = train.tic.nunique()
    config = dict(stock_dim=n, hmax=100, initial_amount=1_000_000., transaction_cost_pct=.001,
                  reward_scaling=1e-4, tech_indicator_list=INDICATORS,
                  reward_mode='original', apply_transaction_cost=False)
    train_env = PortfolioAllocationEnv(train, **config)
    model = A2C('MlpPolicy', train_env, learning_rate=args.learning_rate,
                n_steps=args.n_steps, ent_coef=args.ent_coef, seed=args.seed,
                device='cpu', tensorboard_log=str(ROOT / 'logs/tensorboard'), verbose=0)
    training_started = time.perf_counter()
    print(f'Training {args.run_name}: {args.timesteps} steps, N={n}, CPU', flush=True)
    model.learn(total_timesteps=args.timesteps, tb_log_name=f'a2c_{args.run_name}')
    training_seconds = time.perf_counter() - training_started
    model_dir = ROOT / 'trained_models'
    model_dir.mkdir(exist_ok=True)
    model.save(model_dir / f'a2c_{args.run_name}')
    output = ROOT / 'results' / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    test_ret, test_actions = evaluate_policy_on_env(model, PortfolioAllocationEnv(test, **config), args.deterministic)
    val_ret, val_actions = evaluate_policy_on_env(model, PortfolioAllocationEnv(val, **config), args.deterministic)
    for prefix, ret, actions in [('', test_ret, test_actions), ('val_', val_ret, val_actions)]:
        ret.to_csv(output / f'{prefix}daily_return.csv', index=False)
        actions.to_csv(output / f'{prefix}actions.csv')
    val_metrics = calculate_metrics(val_ret.daily_return)
    (output / 'val_metrics.json').write_text(json.dumps(val_metrics, indent=2))
    ew = compute_equal_weight_returns(test)
    if not test_ret.date.equals(ew.date):
        raise RuntimeError('A2C and equal-weight dates must match exactly')
    comparison = generate_comparison_report({'Equal Weight': ew, 'Original A2C': test_ret},
                                            output, ROOT / 'figures', prefix=args.run_name)
    run_config = dict(vars(args), device='cpu', torch_threads=torch.get_num_threads(),
                      actual_timesteps=model.num_timesteps, training_seconds=training_seconds,
                      elapsed_seconds=time.perf_counter() - started, N=n,
                      missing_tickers=sorted(set(['DOW', 'WBA']) - set(train.tic)),
                      dataset_meta=meta, env_config=config, val_metrics=val_metrics,
                      test_metrics=calculate_metrics(test_ret.daily_return),
                      equal_weight_test_metrics=calculate_metrics(ew.daily_return),
                      stable_baselines3_version=stable_baselines3.__version__, torch_version=torch.__version__)
    (output / 'run_config.json').write_text(json.dumps(run_config, indent=2, default=str))
    print(comparison.to_string(index=False), flush=True)
    print(json.dumps({'training_seconds': training_seconds, 'elapsed_seconds': run_config['elapsed_seconds'],
                      'val_metrics': val_metrics}), flush=True)


if __name__ == '__main__':
    main()
