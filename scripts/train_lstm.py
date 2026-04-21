"""Train LSTM forecaster with checkpoint save/resume. Runnable from CLI."""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.features import add_calendar_features, build_lstm_sequences
from src.lstm_model import LSTMForecaster, train_one_epoch, evaluate, create_dataloaders
from src.metrics import mae, compute_all_metrics
from src.persistence import persistence_forecast


CALENDAR_FEATURE_COLS = [
    "hour_sin", "hour_cos",
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
    "is_weekend", "is_holiday",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train LSTM load forecaster")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lookback", type=int, default=168)
    parser.add_argument("--decoder-type", choices=["direct", "recursive", "seq2seq"], default="direct")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--weather", action="store_true", help="Include weather features (temperature_2m, shortwave_radiation)")
    parser.add_argument("--smoke-test", action="store_true", help="Quick 2-epoch run on small subset")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints")
    parser.add_argument("--experiment-name", type=str, default=None,
                        help="Name for output subdirectory (default: auto-generated)")
    return parser.parse_args()


WEATHER_COLS = ["temperature_2m", "shortwave_radiation"]


def load_data(lookback, smoke_test=False, weather=False):
    """Load and prepare train/val/test data."""
    train_df = pd.read_parquet(CACHED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(CACHED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(CACHED_DATA_DIR / "test.parquet")

    # Add calendar features
    for df in [train_df, val_df, test_df]:
        add_calendar_features(df)

    if smoke_test:
        # Use last 2000 rows of train, 500 of val
        train_df = train_df.tail(2000)
        val_df = val_df.tail(500)
        test_df = test_df.head(500)

    # Scale load
    scaler = StandardScaler()
    train_df["load_scaled"] = scaler.fit_transform(train_df[["load"]])
    val_df["load_scaled"] = scaler.transform(val_df[["load"]])
    test_df["load_scaled"] = scaler.transform(test_df[["load"]])

    # Optionally scale and include weather features
    feature_cols = list(CALENDAR_FEATURE_COLS)
    if weather:
        available = [c for c in WEATHER_COLS if c in train_df.columns]
        if available:
            weather_scaler = StandardScaler()
            for col in available:
                scaled_col = f"{col}_scaled"
                train_df[scaled_col] = weather_scaler.fit_transform(train_df[[col]])
                val_df[scaled_col] = weather_scaler.transform(val_df[[col]])
                test_df[scaled_col] = weather_scaler.transform(test_df[[col]])
                feature_cols.append(scaled_col)
            print(f"Weather features added: {available}")
        else:
            print("WARNING: --weather set but no weather columns found in parquet")

    # Build sequences
    X_train, y_train = build_lstm_sequences(train_df, lookback=lookback, load_col="load_scaled", feature_cols=feature_cols)
    X_val, y_val = build_lstm_sequences(val_df, lookback=lookback, load_col="load_scaled", feature_cols=feature_cols)
    X_test, y_test = build_lstm_sequences(test_df, lookback=lookback, load_col="load_scaled", feature_cols=feature_cols)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, scaler


def main():
    args = parse_args()

    if args.smoke_test:
        args.epochs = 2
        print("=== SMOKE TEST MODE ===")

    # Experiment name
    if args.experiment_name is None:
        weather_suffix = "_weather" if args.weather else ""
        args.experiment_name = f"lstm_{args.lookback}h_{args.decoder_type}{weather_suffix}"

    out_dir = OUTPUTS_DIR / args.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = CHECKPOINTS_DIR / args.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    X_train, y_train, X_val, y_val, X_test, y_test, scaler = load_data(
        args.lookback, args.smoke_test, args.weather
    )
    train_loader, val_loader = create_dataloaders(X_train, y_train, X_val, y_val, args.batch_size)

    # Model
    input_size = X_train.shape[2]
    model = LSTMForecaster(
        input_size=input_size,
        hidden_size=args.hidden_size,
        horizon=24,
        decoder_type=args.decoder_type,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    # Resume from checkpoint
    start_epoch = 0
    best_val_mae = float("inf")
    last_ckpt = ckpt_dir / "lstm_last.pt"
    best_ckpt = ckpt_dir / "lstm_best.pt"

    if last_ckpt.exists() and not args.fresh:
        print(f"Resuming from {last_ckpt} ...")
        checkpoint = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_mae = checkpoint.get("best_val_mae", float("inf"))
        print(f"Resumed at epoch {start_epoch}, best val MAE so far: {best_val_mae:.4f}")

    # Training loop
    patience_counter = 0
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_preds = evaluate(model, val_loader, criterion, device)

        # Unscale predictions for MAE in original units
        val_preds_mw = scaler.inverse_transform(val_preds.reshape(-1, 1)).reshape(val_preds.shape)
        val_actual_mw = scaler.inverse_transform(y_val.reshape(-1, 1)).reshape(y_val.shape)
        val_mae = mae(val_actual_mw, val_preds_mw)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train loss: {train_loss:.6f} | Val loss: {val_loss:.6f} | "
              f"Val MAE: {val_mae:.1f} MW")

        # Save last checkpoint
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_mae": min(best_val_mae, val_mae),
            "args": vars(args),
        }, last_ckpt)

        # Save best checkpoint
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_ckpt)
            print(f"  -> New best val MAE: {best_val_mae:.1f} MW")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience and not args.smoke_test:
                print(f"Early stopping at epoch {epoch+1} (patience={args.patience})")
                break

    # Evaluate on test set with best model
    print("\nEvaluating best model on test set ...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))

    _, test_loader = create_dataloaders(X_test, y_test, X_test, y_test, args.batch_size)
    _, test_preds = evaluate(model, test_loader, criterion, device)

    # Unscale
    test_preds_mw = scaler.inverse_transform(test_preds.reshape(-1, 1)).reshape(test_preds.shape)
    test_actual_mw = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)

    # Compute persistence MAE for skill score
    test_df = pd.read_parquet(CACHED_DATA_DIR / "test.parquet")
    # Need history for persistence — load val + test
    val_df = pd.read_parquet(CACHED_DATA_DIR / "val.parquet")
    persist_df = pd.concat([val_df, test_df])
    persist_actual, persist_pred, _ = persistence_forecast(persist_df)
    # Trim to match test period
    n_persist = min(len(persist_actual), len(test_actual_mw))
    persist_mae = mae(persist_actual[:n_persist], persist_pred[:n_persist])

    metrics = compute_all_metrics(test_actual_mw, test_preds_mw, persistence_mae=persist_mae)
    metrics["experiment"] = args.experiment_name
    metrics["epochs_trained"] = epoch + 1

    print(f"\nTest Results ({args.experiment_name}):")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Save metrics
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Save predictions
    np.save(out_dir / "test_actuals.npy", test_actual_mw)
    np.save(out_dir / "test_predictions.npy", test_preds_mw)


if __name__ == "__main__":
    main()
