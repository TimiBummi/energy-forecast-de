"""Fetch hourly temperature and solar irradiance for central Germany from Open-Meteo."""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CACHED_DATA_DIR

import pandas as pd
import requests

LATITUDE = 51.5
LONGITUDE = 10.5
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OUTPUT_PATH = CACHED_DATA_DIR / "weather_raw.parquet"

VARIABLES = ["temperature_2m", "shortwave_radiation"]


def fetch_year_chunk(start_date, end_date):
    """Fetch one chunk of weather data from Open-Meteo archive API."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(VARIABLES),
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    hourly = data["hourly"]
    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        "temperature_2m": hourly["temperature_2m"],
        "shortwave_radiation": hourly["shortwave_radiation"],
    })
    df["datetime"] = df["datetime"].dt.tz_localize("UTC")
    df = df.set_index("datetime")
    return df


def fetch_weather():
    chunks = []
    # Chunk by year to stay within API limits
    for year in range(2019, 2027):
        start = f"{year}-01-01"
        end = f"{year}-12-31" if year < 2026 else "2026-03-31"
        if year == 2026:
            start = "2026-01-01"
        print(f"  Fetching {start} → {end} ...")
        try:
            chunk = fetch_year_chunk(start, end)
            chunks.append(chunk)
        except Exception as e:
            print(f"  Warning: failed for {start}→{end}: {e}")
            continue

    df = pd.concat(chunks)
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    df.to_parquet(OUTPUT_PATH)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")
    print(f"Date range: {df.index.min()} → {df.index.max()}")


def main():
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo weather data for Germany")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    if OUTPUT_PATH.exists() and not args.force:
        print(f"File already exists: {OUTPUT_PATH}")
        print("Use --force to re-download.")
        return

    print("Fetching weather data from Open-Meteo archive API ...")
    fetch_weather()


if __name__ == "__main__":
    main()
