"""Stage 3: Covariance risk-sensitive reward experiments (A2C, CPU).

Runs 5 A2C variants + Equal Weight baseline, saves models/metrics/figures.
Usage:
    python experiments/risk_sensitive.py --timesteps 50000 --seeds 42,123,2024 --workers 5
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import A2C

from experiments.common import INDICATORS, prepare_datasets
from experiments.env_wrapper import PortfolioAllocationEnv, evaluate_policy_on_env
from experiments.metrics import (
    calculate_metrics,
    compute_drawdown_series,
    compute_equal_weight_returns,
)

# ── Experiment definitions ────────────────────────────────────────────────
EXPERIMENTS = {
    "exp1_original": {
        "display": "Original A2C",
        "reward_mode": "original",
        "risk_lambda": 0.0,
    },
    "exp2_log_return": {
        "display": "Log-return A2C (λ=0)",
        "reward_mode": "risk_sensitive",
        "risk_lambda": 0.0,
    },
    "exp3_risk_0.001": {
        "display": "Risk A2C (λ=0.001)",
        "reward_mode": "risk_sensitive",
        "risk_lambda": 0.001,
    },
    "exp4_risk_0.003": {
        "display": "Risk A2C (λ=0.003)",
        "reward_mode": "risk_sensitive",
        "risk_lambda": 0.003,
    },
    "exp5_risk_0.005": {
        "display": "Risk A2C (λ=0.005)",
        "reward_mode": "risk_sensitive",
        "risk_lambda": 0.005,
    },
}

A2C_KWARGS = dict(
    policy="MlpPolicy",
    n_steps=5,
    ent_coef=0.005,
    learning_rate=0.0002,
    device="cpu",
)
RISK_REWARD_SCALE = 1000.0

METRIC_KEYS = [
    "Total Return",
    "Annual Return",
    "Annual Volatility",
    "Sharpe Ratio",
    "Max Drawdown",
]
DIAG_KEYS = ["Mean Ex-ante Ann. Vol", "Mean Daily Turnover"]


# ── Helpers ───────────────────────────────────────────────────────────────


def _set_threads():
    """Pin subprocess to single thread."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _build_env(df, **overrides):
    config = dict(
        stock_dim=df.tic.nunique(),
        hmax=100,
        initial_amount=1_000_000.0,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        tech_indicator_list=INDICATORS,
        reward_mode="original",
        risk_lambda=0.0,
        risk_reward_scale=RISK_REWARD_SCALE,
        apply_transaction_cost=False,
    )
    config.update(overrides)
    return PortfolioAllocationEnv(df, **config)


def _ex_ante_annual_vol(weights, cov_matrix):
    """Compute ex-ante annualised volatility from weights and cov matrix."""
    var = float(max(weights @ cov_matrix @ weights, 0.0))
    return float(np.sqrt(var * 252.0))


def _daily_turnover(weights_now, weights_prev):
    """Compute turnover between two weight vectors."""
    return float(0.5 * np.abs(weights_now - weights_prev).sum())


def _diagnose(actions_df, env_df):
    """Compute ex-ante vol and turnover diagnostics from saved actions."""
    tickers = sorted(env_df.tic.unique())
    dates = sorted(env_df.date.unique())
    if len(actions_df) != len(dates):
        raise ValueError("Actions and dates length mismatch")
    ex_ante_vols = []
    turnovers = []
    for i, d in enumerate(dates):
        w = actions_df.iloc[i].values.astype(np.float64)
        day_df = env_df[env_df.date == d].set_index("tic")
        cov = np.asarray(day_df.loc[tickers, "cov_list"].iloc[0], dtype=np.float64)
        ex_ante_vols.append(_ex_ante_annual_vol(w, cov))
        if i > 0:
            w_prev = actions_df.iloc[i - 1].values.astype(np.float64)
            turnovers.append(_daily_turnover(w, w_prev))
        else:
            turnovers.append(0.0)
    return {
        "Mean Ex-ante Ann. Vol": float(np.mean(ex_ante_vols)),
        "Mean Daily Turnover": float(np.mean(turnovers)),
    }


def _run_single(exp_id, seed, timesteps, output_dir, models_dir, train_df, val_df, test_df):
    """Train one A2C experiment with one seed; return metrics dict."""
    _set_threads()
    exp_cfg = EXPERIMENTS[exp_id]
    display = exp_cfg["display"]
    reward_mode = exp_cfg["reward_mode"]
    risk_lambda = exp_cfg["risk_lambda"]

    train_env = _build_env(
        train_df,
        reward_mode=reward_mode,
        risk_lambda=risk_lambda,
        risk_reward_scale=RISK_REWARD_SCALE,
    )
    model = A2C(
        A2C_KWARGS["policy"],
        train_env,
        n_steps=A2C_KWARGS["n_steps"],
        ent_coef=A2C_KWARGS["ent_coef"],
        learning_rate=A2C_KWARGS["learning_rate"],
        seed=seed,
        device=A2C_KWARGS["device"],
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)

    # Save model
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{exp_id}_seed{seed}.zip"
    model.save(str(model_path))

    # Evaluate on Test
    test_env = _build_env(
        test_df,
        reward_mode=reward_mode,
        risk_lambda=risk_lambda,
        risk_reward_scale=RISK_REWARD_SCALE,
    )
    test_ret, test_actions = evaluate_policy_on_env(model, test_env)

    # Evaluate on Validation
    val_env = _build_env(
        val_df,
        reward_mode=reward_mode,
        risk_lambda=risk_lambda,
        risk_reward_scale=RISK_REWARD_SCALE,
    )
    val_ret, val_actions = evaluate_policy_on_env(model, val_env)

    # Save CSVs
    exp_out = output_dir / exp_id
    seed_dir = exp_out / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    test_ret.to_csv(seed_dir / "daily_return.csv", index=False)
    test_actions.to_csv(seed_dir / "actions.csv")
    val_ret.to_csv(seed_dir / "val_daily_return.csv", index=False)
    val_actions.to_csv(seed_dir / "val_actions.csv")

    # Metrics
    test_metrics = calculate_metrics(test_ret.daily_return)
    val_metrics = calculate_metrics(val_ret.daily_return)

    # Diagnostics
    test_diag = _diagnose(test_actions, test_df)
    val_diag = _diagnose(val_actions, val_df)

    result = {
        "exp_id": exp_id,
        "display": display,
        "seed": seed,
        "reward_mode": reward_mode,
        "risk_lambda": risk_lambda,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "test_diagnostics": test_diag,
        "val_diagnostics": val_diag,
    }

    # Save per-seed metrics
    (seed_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def _aggregate_seeds(results, exp_id):
    """Aggregate 3-seed results into mean/std."""
    seeds_data = [r for r in results if r["exp_id"] == exp_id]
    if not seeds_data:
        return None

    def _agg(prefix):
        vals = {}
        for key in METRIC_KEYS:
            arr = np.array([sd[f"{prefix}_metrics"][key] for sd in seeds_data])
            vals[key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}
        for key in DIAG_KEYS:
            arr = np.array([sd[f"{prefix}_diagnostics"][key] for sd in seeds_data])
            vals[key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}
        return vals

    return {
        "exp_id": exp_id,
        "display": seeds_data[0]["display"],
        "reward_mode": seeds_data[0]["reward_mode"],
        "risk_lambda": seeds_data[0]["risk_lambda"],
        "test": _agg("test"),
        "val": _agg("val"),
        "seeds": [sd["seed"] for sd in seeds_data],
    }


def _select_best_lambda(aggregated):
    """Select lambda with best Val Sharpe Ratio (mean across seeds)."""
    candidates = [a for a in aggregated if a is not None and a["exp_id"].startswith("exp") and a["exp_id"] != "exp1_original"]
    if not candidates:
        return None
    best = max(candidates, key=lambda x: x["val"]["Sharpe Ratio"]["mean"])
    return {
        "selected_exp_id": best["exp_id"],
        "selected_display": best["display"],
        "selected_lambda": best["risk_lambda"],
        "val_sharpe_mean": best["val"]["Sharpe Ratio"]["mean"],
        "val_sharpe_std": best["val"]["Sharpe Ratio"]["std"],
    }


# ── Figure plotting ───────────────────────────────────────────────────────


def _plot_cumulative_return(aligned_data, best_lambda_display, output_path):
    """Test set cumulative return curves (3-seed average)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, len(aligned_data)))
    for i, (name, entry) in enumerate(aligned_data.items()):
        lw = 3.0 if name == best_lambda_display else 1.5
        alpha = 1.0 if name == best_lambda_display else 0.85
        ax.plot(
            entry["dates"],
            entry["cum_return"],
            label=name,
            linewidth=lw,
            alpha=alpha,
            color=colors[i],
        )
    ax.set_title("Test Set Cumulative Return (3-Seed Average)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_drawdown(aligned_data, output_path):
    """Test set drawdown curves."""
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, entry in aligned_data.items():
        ax.plot(entry["dates"], entry["drawdown"], label=name, linewidth=1.5)
    ax.set_title("Test Set Drawdown (3-Seed Average)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_lambda_sensitivity(aggregated, ew_metrics, original_metrics, output_path):
    """2×2 subplot of lambda sensitivity with benchmark lines."""
    candidates = [a for a in aggregated if a["exp_id"].startswith("exp") and a["exp_id"] != "exp1_original"]
    lambdas = [c["risk_lambda"] for c in candidates]
    metrics_map = {
        "Total Return": "Total Return",
        "Annual Volatility": "Annual Volatility",
        "Sharpe Ratio": "Sharpe Ratio",
        "Max Drawdown": "Max Drawdown",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for idx, (metric_name, metric_key) in enumerate(metrics_map.items()):
        ax = axes[idx]
        means = [c["test"][metric_key]["mean"] for c in candidates]
        stds = [c["test"][metric_key]["std"] for c in candidates]
        ax.errorbar(lambdas, means, yerr=stds, marker="o", capsize=5, linewidth=2, label="Risk A2C")
        # Benchmark lines
        ew_val = ew_metrics[metric_key]
        orig_val = original_metrics[metric_key]
        ax.axhline(y=ew_val, color="green", linestyle="--", linewidth=1.5, label=f"Equal Weight ({ew_val:.4f})")
        ax.axhline(y=orig_val, color="red", linestyle=":", linewidth=1.5, label=f"Original A2C ({orig_val:.4f})")
        ax.set_xlabel("λ")
        ax.set_ylabel(metric_name)
        ax.set_title(f"{metric_name} vs λ")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Lambda Sensitivity Analysis (Test Set, 3-Seed Mean ± Std)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Summary tables ────────────────────────────────────────────────────────


def _build_summary_csv(aggregated, prefix):
    """Build a DataFrame with 3-seed mean±std for each metric."""
    rows = []
    for a in aggregated:
        row = {"Experiment": a["display"], "exp_id": a["exp_id"]}
        for key in METRIC_KEYS:
            row[f"{key} (mean)"] = a[prefix][key]["mean"]
            row[f"{key} (std)"] = a[prefix][key]["std"]
        for key in DIAG_KEYS:
            row[f"{key} (mean)"] = a[prefix][key]["mean"]
            row[f"{key} (std)"] = a[prefix][key]["std"]
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def _build_comparison_md(aggregated, val_aggregated, best_lambda_info, test_seed42, val_seed42):
    """Build a comprehensive Markdown comparison report."""
    lines = [
        "# Stage 3: Covariance Risk-Sensitive Reward — Comparison Report",
        "",
        "## 1. Test Set (2018) — 3-Seed Mean ± Std",
        "",
        "| Experiment | Total Return | Annual Return | Annual Volatility | Sharpe Ratio | Max Drawdown | Mean Ex-ante Ann. Vol | Mean Daily Turnover |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a in aggregated:
        vals = []
        for key in METRIC_KEYS + DIAG_KEYS:
            m = a["test"][key]["mean"]
            s = a["test"][key]["std"]
            vals.append(f"{m:.6f} ± {s:.6f}")
        lines.append(f"| {a['display']} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 2. Validation Set (2017) — 3-Seed Mean ± Std",
        "",
        "| Experiment | Total Return | Annual Return | Annual Volatility | Sharpe Ratio | Max Drawdown | Mean Ex-ante Ann. Vol | Mean Daily Turnover |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a in aggregated:
        vals = []
        for key in METRIC_KEYS + DIAG_KEYS:
            m = a["val"][key]["mean"]
            s = a["val"][key]["std"]
            vals.append(f"{m:.6f} ± {s:.6f}")
        lines.append(f"| {a['display']} | " + " | ".join(vals) + " |")

    if best_lambda_info:
        lines += [
            "",
            "## 3. Validation Selection Result",
            "",
            f"Selected: **{best_lambda_info['selected_display']}** "
            f"(λ={best_lambda_info['selected_lambda']}) with "
            f"Val Sharpe = {best_lambda_info['val_sharpe_mean']:.4f} ± {best_lambda_info['val_sharpe_std']:.4f}",
            "",
        ]

    lines += [
        "## 4. Seed=42 Detailed — Test Set",
        "",
        "| Experiment | Total Return | Annual Return | Annual Volatility | Sharpe Ratio | Max Drawdown | Mean Ex-ante Ann. Vol | Mean Daily Turnover |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for exp_id, metrics_dict in test_seed42.items():
        vals = []
        for key in METRIC_KEYS + DIAG_KEYS:
            vals.append(f"{metrics_dict[key]:.6f}")
        display = EXPERIMENTS.get(exp_id, {}).get("display", exp_id)
        lines.append(f"| {display} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 5. Seed=42 Detailed — Validation Set",
        "",
        "| Experiment | Total Return | Annual Return | Annual Volatility | Sharpe Ratio | Max Drawdown | Mean Ex-ante Ann. Vol | Mean Daily Turnover |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for exp_id, metrics_dict in val_seed42.items():
        vals = []
        for key in METRIC_KEYS + DIAG_KEYS:
            vals.append(f"{metrics_dict[key]:.6f}")
        display = EXPERIMENTS.get(exp_id, {}).get("display", exp_id)
        lines.append(f"| {display} | " + " | ".join(vals) + " |")

    lines.append("")
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--seeds", type=str, default="42,123,2024")
    parser.add_argument("--lambdas", type=str, default="0.0,0.001,0.003,0.005")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="results/improved")
    parser.add_argument("--figures-dir", type=str, default="figures")
    parser.add_argument("--models-dir", type=str, default="trained_models/stage3")
    args = parser.parse_args()

    started = time.perf_counter()
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    output_dir = ROOT / args.output_dir
    figures_dir = ROOT / args.figures_dir
    models_dir = ROOT / args.models_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("[main] Loading datasets...", flush=True)
    train_df, val_df, test_df, meta = prepare_datasets(ROOT / "data")
    print(f"[main] Train: {len(train_df)} rows, Val: {len(val_df)}, Test: {len(test_df)}", flush=True)

    # Equal Weight baseline (no training needed)
    print("[main] Computing Equal Weight baseline...", flush=True)
    ew_test = compute_equal_weight_returns(test_df)
    ew_val = compute_equal_weight_returns(val_df)
    ew_test_metrics = calculate_metrics(ew_test.daily_return)
    ew_val_metrics = calculate_metrics(ew_val.daily_return)

    # Build experiment list
    exp_ids = list(EXPERIMENTS.keys())
    tasks = [(eid, s, args.timesteps, output_dir, models_dir, train_df, val_df, test_df)
             for eid in exp_ids for s in seeds]

    # Run experiments in parallel
    print(f"[main] Running {len(tasks)} tasks ({len(exp_ids)} experiments × {len(seeds)} seeds) "
          f"with {args.workers} workers...", flush=True)
    all_results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_single, *t) for t in tasks]
        for i, f in enumerate(futures):
            try:
                res = f.result()
                all_results.append(res)
                print(f"[main] Completed {i+1}/{len(tasks)}: {res['display']} seed={res['seed']}", flush=True)
            except Exception as e:
                print(f"[main] Task {i+1} failed: {e}", flush=True)

    if not all_results:
        print("[main] No results! Aborting.", flush=True)
        sys.exit(1)

    # Aggregate by experiment
    print("[main] Aggregating results...", flush=True)
    aggregated = []
    for eid in exp_ids:
        agg = _aggregate_seeds(all_results, eid)
        if agg:
            aggregated.append(agg)

    # Add Equal Weight as aggregated entry
    ew_agg = {
        "exp_id": "equal_weight",
        "display": "Equal Weight",
        "reward_mode": "n/a",
        "risk_lambda": None,
        "test": {k: {"mean": float(v), "std": 0.0} for k, v in ew_test_metrics.items()},
        "val": {k: {"mean": float(v), "std": 0.0} for k, v in ew_val_metrics.items()},
        "seeds": [],
    }
    for key in DIAG_KEYS:
        ew_agg["test"][key] = {"mean": 0.0, "std": 0.0}
        ew_agg["val"][key] = {"mean": 0.0, "std": 0.0}
    aggregated.append(ew_agg)

    # EW diagnostics (approximate: equal weight, no turnover)
    # For a truly equal-weighted portfolio, ex-ante vol = mean of sqrt(diag(cov)*252)
    # and turnover = 0 (rebalanced daily to equal weight)
    tickers = sorted(test_df.tic.unique())
    n_tickers = len(tickers)
    ew_weights = np.full(n_tickers, 1.0 / n_tickers)
    ew_ex_ante_vols = []
    for d in sorted(test_df.date.unique()):
        day_df = test_df[test_df.date == d].set_index("tic")
        cov = np.asarray(day_df.loc[tickers, "cov_list"].iloc[0], dtype=np.float64)
        ew_ex_ante_vols.append(_ex_ante_annual_vol(ew_weights, cov))
    ew_agg["test"]["Mean Ex-ante Ann. Vol"] = {"mean": float(np.mean(ew_ex_ante_vols)), "std": 0.0}
    ew_agg["test"]["Mean Daily Turnover"] = {"mean": 0.0, "std": 0.0}

    ew_ex_ante_vols_val = []
    for d in sorted(val_df.date.unique()):
        day_df = val_df[val_df.date == d].set_index("tic")
        cov = np.asarray(day_df.loc[tickers, "cov_list"].iloc[0], dtype=np.float64)
        ew_ex_ante_vols_val.append(_ex_ante_annual_vol(ew_weights, cov))
    ew_agg["val"]["Mean Ex-ante Ann. Vol"] = {"mean": float(np.mean(ew_ex_ante_vols_val)), "std": 0.0}
    ew_agg["val"]["Mean Daily Turnover"] = {"mean": 0.0, "std": 0.0}

    # Selection on Validation
    best_lambda_info = _select_best_lambda(aggregated)
    print(f"[main] Validation selection: {best_lambda_info}", flush=True)

    # Build seed=42 detail dicts
    test_seed42 = {}
    val_seed42 = {}
    for r in all_results:
        if r["seed"] == 42:
            eid = r["exp_id"]
            test_seed42[eid] = {**r["test_metrics"], **r["test_diagnostics"]}
            val_seed42[eid] = {**r["val_metrics"], **r["val_diagnostics"]}
    test_seed42["equal_weight"] = {**ew_test_metrics, "Mean Ex-ante Ann. Vol": float(np.mean(ew_ex_ante_vols)), "Mean Daily Turnover": 0.0}
    val_seed42["equal_weight"] = {**ew_val_metrics, "Mean Ex-ante Ann. Vol": float(np.mean(ew_ex_ante_vols_val)), "Mean Daily Turnover": 0.0}

    # ── Save summary JSON ────────────────────────────────────────────────
    summary = {
        "config": {
            "timesteps": args.timesteps,
            "seeds": seeds,
            "workers": args.workers,
            "a2c_kwargs": A2C_KWARGS,
            "risk_reward_scale": RISK_REWARD_SCALE,
            "experiments": EXPERIMENTS,
        },
        "equal_weight_test_metrics": ew_test_metrics,
        "equal_weight_val_metrics": ew_val_metrics,
        "selected_on_validation": best_lambda_info,
        "experiments": [],
    }
    for a in aggregated:
        summary["experiments"].append(a)
    (output_dir / "stage3_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ── Save CSV summaries ────────────────────────────────────────────────
    test_csv = _build_summary_csv(aggregated, "test")
    test_csv.to_csv(output_dir / "stage3_test_summary.csv", index=False)
    val_csv = _build_summary_csv(aggregated, "val")
    val_csv.to_csv(output_dir / "stage3_val_summary.csv", index=False)

    # ── Save Markdown ─────────────────────────────────────────────────────
    md = _build_comparison_md(aggregated, aggregated, best_lambda_info, test_seed42, val_seed42)
    (output_dir / "stage3_comparison.md").write_text(md)

    # ── Print comparison tables ───────────────────────────────────────────
    print("\n" + "=" * 80, flush=True)
    print("TEST SET (2018) — 3-Seed Mean ± Std", flush=True)
    print("=" * 80, flush=True)
    header = f"{'Experiment':<30s} | {'Total Return':<16s} | {'Ann. Vol':<14s} | {'Sharpe':<14s} | {'Max DD':<14s} | {'Ex-ante Vol':<14s} | {'Turnover':<10s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for a in aggregated:
        tr = a["test"]["Total Return"]
        av = a["test"]["Annual Volatility"]
        sr = a["test"]["Sharpe Ratio"]
        md_ = a["test"]["Max Drawdown"]
        ea = a["test"]["Mean Ex-ante Ann. Vol"]
        to = a["test"]["Mean Daily Turnover"]
        print(f"{a['display']:<30s} | {tr['mean']:<8.4f}±{tr['std']:<.4f} | {av['mean']:<6.4f}±{av['std']:<.4f} | {sr['mean']:<6.4f}±{sr['std']:<.4f} | {md_['mean']:<6.4f}±{md_['std']:<.4f} | {ea['mean']:<6.4f}±{ea['std']:<.4f} | {to['mean']:<6.4f}±{to['std']:<.4f}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("VALIDATION SET (2017) — 3-Seed Mean ± Std", flush=True)
    print("=" * 80, flush=True)
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for a in aggregated:
        tr = a["val"]["Total Return"]
        av = a["val"]["Annual Volatility"]
        sr = a["val"]["Sharpe Ratio"]
        md_ = a["val"]["Max Drawdown"]
        ea = a["val"]["Mean Ex-ante Ann. Vol"]
        to = a["val"]["Mean Daily Turnover"]
        print(f"{a['display']:<30s} | {tr['mean']:<8.4f}±{tr['std']:<.4f} | {av['mean']:<6.4f}±{av['std']:<.4f} | {sr['mean']:<6.4f}±{sr['std']:<.4f} | {md_['mean']:<6.4f}±{md_['std']:<.4f} | {ea['mean']:<6.4f}±{ea['std']:<.4f} | {to['mean']:<6.4f}±{to['std']:<.4f}", flush=True)

    # ── Figures ───────────────────────────────────────────────────────────
    print("\n[main] Generating figures...", flush=True)

    # Align dates for cumulative return / drawdown
    aligned_data = {}
    for a in aggregated:
        if a["exp_id"] == "equal_weight":
            ew_ret = ew_test
            aligned_data[a["display"]] = {
                "dates": pd.to_datetime(ew_ret["date"]),
                "cum_return": (1.0 + ew_ret["daily_return"]).cumprod().values,
                "drawdown": compute_drawdown_series(ew_ret["daily_return"]).values,
            }
        else:
            # Average returns across seeds
            exp_results = [r for r in all_results if r["exp_id"] == a["exp_id"]]
            if not exp_results:
                continue
            # Read first seed's dates
            seed_dir_0 = output_dir / a["exp_id"] / f"seed_{exp_results[0]['seed']}"
            ret_df = pd.read_csv(seed_dir_0 / "daily_return.csv")
            dates = pd.to_datetime(ret_df["date"])
            # Average daily returns
            all_rets = []
            for r in exp_results:
                sd = output_dir / a["exp_id"] / f"seed_{r['seed']}"
                df = pd.read_csv(sd / "daily_return.csv")
                all_rets.append(df["daily_return"].values)
            avg_ret = np.mean(all_rets, axis=0)
            cum_ret = np.cumprod(1.0 + avg_ret)
            dd = compute_drawdown_series(pd.Series(avg_ret))
            aligned_data[a["display"]] = {
                "dates": dates,
                "cum_return": cum_ret,
                "drawdown": dd.values,
            }

    best_display = best_lambda_info["selected_display"] if best_lambda_info else None
    _plot_cumulative_return(aligned_data, best_display, figures_dir / "stage3_cumulative_return.png")
    _plot_drawdown(aligned_data, figures_dir / "stage3_drawdown.png")

    # Lambda sensitivity
    _plot_lambda_sensitivity(aggregated, ew_test_metrics, test_seed42.get("exp1_original", ew_test_metrics),
                             figures_dir / "stage3_lambda_sensitivity.png")

    # ── Report ────────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - started
    print(f"\n[main] Done in {elapsed:.1f}s", flush=True)
    print(f"[main] Models: {models_dir}", flush=True)
    print(f"[main] Results: {output_dir}", flush=True)
    print(f"[main] Figures: {figures_dir}", flush=True)


if __name__ == "__main__":
    main()