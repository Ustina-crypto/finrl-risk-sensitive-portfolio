"""Rebuild local caches offline from the original feature panel. Run from repo root."""
from pathlib import Path
import json
import shutil
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import prepare_datasets


def main():
    src = ROOT / "snapshot"
    dest = ROOT / "data"
    dest.mkdir(exist_ok=True)
    files = ["processed_data.pkl", "portfolio_cov_data.pkl", "dataset_meta.json"]
    if any((dest / name).exists() for name in files):
        raise SystemExit("Existing cache found. Move data/ aside before rebuilding.")
    meta = json.loads((src / "dataset_meta.json").read_text())
    panel = pd.read_csv(src / "processed.csv.gz", float_precision="round_trip")
    panel.columns.name = "Price"
    expected = pd.MultiIndex.from_product([sorted(panel.date.unique()), meta["ticker_list"]])
    if (not pd.MultiIndex.from_frame(panel[["date","tic"]]).equals(expected)
            or len(panel) != meta["num_rows"] or list(panel) != meta["columns"]
            or not np.isfinite(panel.iloc[:, 2:].values).all()):
        raise ValueError("Unexpected feature panel or ticker order")
    panel.to_pickle(dest / files[0])
    shutil.copyfile(src / files[2], dest / files[2])
    train, val, test, generated = prepare_datasets(dest)
    for split in ["train", "val", "test"]:
        if any(str(generated[split][k]) != str(v) for k, v in meta[split].items()):
            raise ValueError(f"Unexpected {split} split: {generated[split]}")
    print("Rebuilt snapshot:", len(train), len(val), len(test), "rows")


if __name__ == "__main__":
    main()
