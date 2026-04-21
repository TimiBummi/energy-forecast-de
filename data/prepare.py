"""Clean and split load + weather data into train/val/test parquets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR

import pandas as pd


SPLITS = {
    "train": ("2019-01-01", "2023-12-31"),
    "val": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-03-31"),
}


def load_and_clean():
    # Load data
    load_path = CACHED_DATA_DIR / "load_raw.parquet"
    weather_path = CACHED_DATA_DIR / "weather_raw.parquet"

    print(f"Reading {load_path} ...")
    load_df = pd.read_parquet(load_path)

    # Ensure hourly frequency by resampling
    load_df = load_df.resample("1h").mean()

    # Forward-fill gaps up to 2 hours
    load_df = load_df.ffill(limit=2)

    # Drop remaining NaN rows
    n_before = len(load_df)
    load_df = load_df.dropna(subset=["load"])
    n_dropped = n_before - len(load_df)
    if n_dropped > 0:
        print(f"Dropped {n_dropped} rows with missing load after forward-fill")

    # Merge weather if available
    if weather_path.exists():
        print(f"Reading {weather_path} ...")
        weather_df = pd.read_parquet(weather_path)
        df = load_df.join(weather_df, how="left")
        print(f"Merged weather columns: {list(weather_df.columns)}")
    else:
        print("No weather data found, proceeding with load only")
        df = load_df

    return df


def split_and_save(df):
    for name, (start, end) in SPLITS.items():
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end + " 23:59:59", tz="UTC")
        split = df.loc[start_ts:end_ts]

        out_path = CACHED_DATA_DIR / f"{name}.parquet"
        split.to_parquet(out_path)
        print(f"{name:>5s}: {len(split):>6d} rows | {split.index.min().date()} → {split.index.max().date()} | → {out_path}")


def main():
    df = load_and_clean()
    print(f"\nTotal: {len(df)} rows, {df.index.min().date()} → {df.index.max().date()}")
    print(f"Columns: {list(df.columns)}\n")
    split_and_save(df)
    print("\nDone.")


if __name__ == "__main__":
    main()
