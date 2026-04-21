"""Fetch hourly actual total load for DE-LU from ENTSO-E Transparency Platform."""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR

import pandas as pd
from entsoe import EntsoePandasClient


BIDDING_ZONE = "DE_LU"
START = pd.Timestamp("2019-01-01", tz="UTC")
END = pd.Timestamp("2026-04-01", tz="UTC")  # exclusive end
OUTPUT_PATH = CACHED_DATA_DIR / "load_raw.parquet"


def fetch_load():
    import os

    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        sys.exit(
            "ERROR: ENTSOE_API_TOKEN environment variable not set.\n"
            "Get a free token at https://transparency.entsoe.eu/ → login → 'Web API Security Token'."
        )

    print(f"Fetching DE-LU actual total load from {START.date()} to {END.date()} ...")
    client = EntsoePandasClient(api_key=token)
    ts = client.query_load(BIDDING_ZONE, start=START, end=END)

    # query_load can return a DataFrame with multiple columns or a Series
    if isinstance(ts, pd.DataFrame):
        ts = ts.iloc[:, 0]
    ts.name = "load"

    # Ensure UTC index
    if ts.index.tz is None:
        ts.index = ts.index.tz_localize("UTC")
    else:
        ts.index = ts.index.tz_convert("UTC")

    df = ts.to_frame()
    df.index.name = "datetime"
    df.to_parquet(OUTPUT_PATH)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")
    print(f"Date range: {df.index.min()} → {df.index.max()}")


def main():
    parser = argparse.ArgumentParser(description="Fetch ENTSO-E load data for DE-LU")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"File already exists: {OUTPUT_PATH}")
        print("Use --force to re-download.")
        return

    fetch_load()


if __name__ == "__main__":
    main()
