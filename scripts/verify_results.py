"""Audit saved returns, allocations, model archives and validation selection offline."""
from pathlib import Path
import csv
import json
import math
from statistics import mean, stdev
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "trained_models"
META = json.loads((ROOT / "snapshot/dataset_meta.json").read_text())


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b, label):
    check(math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9), (label, a, b))


def audit(path, model, metrics, steps):
    with ZipFile(model) as z:
        check(z.testzip() is None and "policy.pth" in z.namelist(), model)
        data = json.loads(z.read("data"))
        check(data["num_timesteps"] == steps and data["seed"] == metrics["seed"], model)
    for split, prefix in [("test", ""), ("val", "val_")]:
        with (path / (prefix + "daily_return.csv")).open() as f:
            returns = list(csv.DictReader(f))
        with (path / (prefix + "actions.csv")).open() as f:
            reader = csv.DictReader(f)
            check(reader.fieldnames == ["date"] + META["ticker_list"], path)
            actions = list(reader)
        dates = [r["date"] for r in returns]
        check(len(dates) == int(META[split]["trading_days"]) and dates == sorted(set(dates))
              and dates == [a["date"] for a in actions], path)
        check([dates[0], dates[-1]] == [META[split][k][:10] for k in ("start", "end")], path)
        nav = peak = 1.
        dd = 0.
        daily = []
        for row, alloc in zip(returns, actions):
            weights = [float(alloc[t]) for t in META["ticker_list"]]
            check(min(weights) >= 0, path)
            close(sum(weights), 1, path)
            daily.append(float(row["daily_return"]))
            nav *= 1 + daily[-1]
            peak = max(nav, peak)
            dd = min(dd, nav / peak - 1)
            close(nav * 1e6, row["portfolio_value"], path)
        stats = {"Total Return": nav-1, "Annual Return": nav**(252/len(daily))-1,
                 "Annual Volatility": stdev(daily)*math.sqrt(252), "Max Drawdown": dd,
                 "Sharpe Ratio": mean(daily)/stdev(daily)*math.sqrt(252)}
        for key, value in stats.items():
            close(value, metrics[split + "_metrics"][key], (path, split, key))


def main():
    for name, steps in [("smoke", 5000), ("baseline", 50000)]:
        path = RESULTS / name
        cfg = json.loads((path / "run_config.json").read_text())
        audit(path, MODELS / f"a2c_{name}.zip", cfg, steps)
    base = RESULTS / "improved"
    summary = json.loads((base / "stage3_summary.json").read_text())
    exps = {x["exp_id"]: x for x in summary["experiments"]}
    check(len(exps) == 6 and "equal_weight" in exps, "expected 5 variants and EW")
    for eid, exp in exps.items():
        if eid == "equal_weight":
            continue
        runs = []
        for seed in [42, 123, 2024]:
            path = base / eid / f"seed_{seed}"
            cfg = json.loads((path / "metrics.json").read_text())
            check(cfg["seed"] == seed and cfg["exp_id"] == eid, path)
            audit(path, MODELS / "stage3" / f"{eid}_seed{seed}.zip", cfg, 50000)
            runs.append(cfg)
        for split in ("val", "test"):
            for key, fields in exp[split].items():
                values = [{**r[split+"_metrics"], **r[split+"_diagnostics"]}[key] for r in runs]
                close(mean(values), fields["mean"], (eid, split, key))
                close(stdev(values), fields["std"], (eid, split, key))
    best = max((x for x in exps.values() if x["reward_mode"] == "risk_sensitive"),
               key=lambda x: x["val"]["Sharpe Ratio"]["mean"])
    check(best["exp_id"] == summary["selected_on_validation"]["selected_exp_id"], "selection")
    print(f"OK: 17 model archives, 34 validation/test paths, 15 multi-seed runs, lambda={best['risk_lambda']}")


if __name__ == "__main__":
    main()
