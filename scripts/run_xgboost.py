"""Run XGBoost walk-forward evaluation with and without weather features."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR, OUTPUTS_DIR

import numpy as np
import pandas as pd

from src.xgboost_model import xgboost_walk_forward
from src.metrics import compute_all_metrics
from src.persistence import persistence_forecast


def run_xgboost_experiment(name, include_weather):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name} (weather={include_weather})")
    print(f"{'='*60}\n")

    train_df = pd.read_parquet(CACHED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(CACHED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(CACHED_DATA_DIR / "test.parquet")

    # Combine train+val for final training (consistent with LSTM evaluation)
    train_full = pd.concat([train_df, val_df])

    actuals, preds, origins, model, feature_cols = xgboost_walk_forward(
        train_full, test_df, include_weather=include_weather
    )

    # Persistence MAE for skill score
    persist_df = pd.concat([val_df, test_df])
    persist_actual, persist_pred, _ = persistence_forecast(persist_df)
    from src.metrics import mae
    n = min(len(persist_actual), len(actuals))
    persist_mae = mae(persist_actual[:n], persist_pred[:n])

    metrics = compute_all_metrics(actuals, preds, persistence_mae=persist_mae)
    metrics["experiment"] = name
    metrics["n_features"] = len(feature_cols)
    metrics["features"] = feature_cols

    out_dir = OUTPUTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    np.save(out_dir / "test_actuals.npy", actuals)
    np.save(out_dir / "test_predictions.npy", preds)

    print(f"\nResults for {name}:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif k != "features":
            print(f"  {k}: {v}")
    print(f"  Metrics saved to {out_dir / 'metrics.json'}")
    return metrics


def main():
    results = {}
    for name, weather in [("xgb_rich", False), ("xgb_rich_weather", True)]:
        results[name] = run_xgboost_experiment(name, weather)

    print(f"\n{'='*60}")
    print("XGB SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'Experiment':<25} {'MAE':>8} {'MAPE':>8} {'Skill':>8}")
    print("-" * 55)
    for name, m in results.items():
        print(f"{name:<25} {m['MAE']:>8.1f} {m['MAPE']:>7.2f}% {m['skill_score']:>8.3f}")


if __name__ == "__main__":
    main()
