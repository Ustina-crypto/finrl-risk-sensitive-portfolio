"""Evaluate every saved A2C policy on the original two holdout periods, without fitting."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import A2C

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import split_train_val_test
from experiments.env_wrapper import evaluate_policy_on_env
from experiments.metrics import calculate_metrics, compute_equal_weight_returns
from experiments.risk_sensitive import _build_env, RISK_REWARD_SCALE


def main():
    torch.set_num_threads(1)
    _, val, test = split_train_val_test(pd.read_pickle(ROOT / "data/portfolio_cov_data.pkl"))
    runs = ROOT / "results"
    models = ROOT / "trained_models"
    summary = json.loads((runs / "improved/stage3_summary.json").read_text())
    cases = [(models / f"a2c_{name}.zip", runs / name, {}) for name in ("smoke","baseline")]
    for eid, cfg in summary["config"]["experiments"].items():
        for seed in summary["config"]["seeds"]:
            options = dict(reward_mode=cfg["reward_mode"], risk_lambda=cfg["risk_lambda"],
                           risk_reward_scale=RISK_REWARD_SCALE)
            cases.append((models / "stage3" / f"{eid}_seed{seed}.zip",
                          runs / "improved" / eid / f"seed_{seed}", options))
    for name, df in [("test", test), ("val", val)]:
        result = calculate_metrics(compute_equal_weight_returns(df).daily_return)
        for k, v in result.items():
            np.testing.assert_allclose(v, summary[f"equal_weight_{name}_metrics"][k], atol=1e-10)
    for model_path, folder, options in cases:
        model = A2C.load(model_path, device="cpu")
        for prefix, df in [("", test), ("val_", val)]:
            returns, weights = evaluate_policy_on_env(model, _build_env(df, **options))
            expected = pd.read_csv(folder / f"{prefix}daily_return.csv")
            actions = pd.read_csv(folder / f"{prefix}actions.csv", index_col=0)
            np.testing.assert_array_equal(pd.to_datetime(returns.date), pd.to_datetime(expected.date))
            np.testing.assert_array_equal(weights.columns, actions.columns)
            np.testing.assert_allclose(weights.values, actions.values, atol=1e-6, rtol=0)
            np.testing.assert_allclose(returns.daily_return, expected.daily_return, atol=1e-7, rtol=0)
        print("OK", model_path.name)
    print(f"Replayed {len(cases)} policies and equal weight on validation and test data.")


if __name__ == "__main__":
    main()
