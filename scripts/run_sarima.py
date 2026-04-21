"""Run SARIMA walk-forward evaluation. Mirrors 02_sarima_baseline.ipynb."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR, OUTPUTS_DIR

import numpy as np
import pandas as pd

from src.sarima_model import sarima_walk_forward
from src.persistence import persistence_forecast
from src.metrics import mae, compute_all_metrics


def main():
    print("Loading data ...")
    train = pd.read_parquet(CACHED_DATA_DIR / "train.parquet")
    val = pd.read_parquet(CACHED_DATA_DIR / "val.parquet")
    test = pd.read_parquet(CACHED_DATA_DIR / "test.parquet")
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    # Persistence baseline
    persist_df = pd.concat([val, test])
    persist_actual, persist_pred, persist_origins = persistence_forecast(persist_df)
    test_start = test.index[0]
    mask = [o >= test_start for o in persist_origins]
    persist_actual = persist_actual[mask]
    persist_pred = persist_pred[mask]
    persist_mae = mae(persist_actual, persist_pred)
    print(f"Persistence MAE: {persist_mae:.1f} MW")

    # SARIMA walk-forward (train+val as history, test for evaluation)
    # Use a rolling 2-year window (17520h) to keep memory bounded during fits
    print("\nStarting SARIMA walk-forward (this will take 1–3 hours) ...")
    train_full = pd.concat([train, val]).tail(2160)  # 90 days — keeps Kalman filter memory bounded
    print(f"Using rolling window: {len(train_full)} rows ({len(train_full)/24:.0f} days) as max history")

    sarima_actual, sarima_pred, sarima_origins = sarima_walk_forward(
        train_full, test,
        order=(2, 0, 2),
        seasonal_order=(1, 1, 1, 24),
        fourier_order=5,
        refit_every_n_days=7,
    )

    # Metrics
    sarima_metrics = compute_all_metrics(sarima_actual, sarima_pred, persistence_mae=persist_mae)
    sarima_metrics["experiment"] = "sarima"

    print("\nSARIMA results:")
    for k, v in sarima_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Save
    out_dir = OUTPUTS_DIR / "sarima"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(sarima_metrics, f, indent=2)
    np.save(out_dir / "test_actuals.npy", sarima_actual)
    np.save(out_dir / "test_predictions.npy", sarima_pred)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
