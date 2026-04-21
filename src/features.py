"""Feature engineering for LSTM, XGBoost, and SARIMAX."""

import numpy as np
import pandas as pd
import holidays


def add_calendar_features(df):
    """Add calendar features to a DataFrame with a DatetimeIndex.
    Returns the DataFrame with new columns (modifies in place)."""
    idx = df.index

    # Hour-of-day sin/cos encoding
    hour = idx.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Day-of-week one-hot
    dow = idx.dayofweek
    for d in range(7):
        df[f"dow_{d}"] = (dow == d).astype(int)

    # Weekend flag
    df["is_weekend"] = (dow >= 5).astype(int)

    # Holiday flag (Germany)
    de_holidays = holidays.Germany()
    df["is_holiday"] = df.index.date
    df["is_holiday"] = df["is_holiday"].apply(lambda d: int(d in de_holidays))

    return df


def build_lstm_sequences(df, lookback=168, horizon=24, load_col="load", feature_cols=None):
    """Build (X, y) arrays for LSTM.

    X shape: (n_samples, lookback, n_features)
    y shape: (n_samples, horizon)

    Slides a window with step=horizon (non-overlapping targets).
    """
    if feature_cols is None:
        feature_cols = []

    cols = [load_col] + feature_cols
    data = df[cols].values  # (T, n_features)
    load = df[load_col].values  # (T,)

    X_list, y_list = [], []
    for i in range(0, len(data) - lookback - horizon + 1, horizon):
        X_list.append(data[i : i + lookback])
        y_list.append(load[i + lookback : i + lookback + horizon])

    return np.array(X_list), np.array(y_list)


def build_lstm_sequences_with_yearago(df, lookback=168, horizon=24, load_col="load",
                                       feature_cols=None):
    """Build LSTM sequences that include a year-ago context channel.

    Adds a 'load_yearago' column = load shifted by ~8760 hours (1 year).
    Rows without year-ago data are dropped.

    Returns (X, y) with the year-ago load as an extra feature column.
    """
    if feature_cols is None:
        feature_cols = []

    df = df.copy()
    df["load_yearago"] = df[load_col].shift(8760)
    df = df.dropna(subset=["load_yearago"])

    extended_features = feature_cols + ["load_yearago"]
    return build_lstm_sequences(df, lookback, horizon, load_col, extended_features)


def build_xgboost_features(df, lags=None, load_col="load"):
    """Build a tabular feature DataFrame for XGBoost.

    Creates lag features, rolling stats, calendar features,
    and includes weather columns if present.
    Drops rows with NaN from lagging.
    """
    if lags is None:
        lags = [1, 2, 24, 48, 168, 336]

    df = df.copy()

    # Lag features
    for lag in lags:
        df[f"load_lag_{lag}h"] = df[load_col].shift(lag)

    # Rolling statistics
    df["load_rolling_mean_6h"] = df[load_col].shift(1).rolling(6).mean()
    df["load_rolling_mean_24h"] = df[load_col].shift(1).rolling(24).mean()
    df["load_rolling_std_24h"] = df[load_col].shift(1).rolling(24).std()

    # Difference from same hour yesterday
    df["load_diff_24h"] = df[load_col].shift(1) - df[load_col].shift(25)

    # Calendar features
    df = add_calendar_features(df)

    # Drop NaN rows introduced by lagging
    df = df.dropna()

    return df


def build_fourier_features(index, period=168, order=5):
    """Build Fourier sin/cos features for SARIMAX exogenous terms.

    Returns DataFrame with columns sin_1..sin_{order}, cos_1..cos_{order}
    indexed by the provided DatetimeIndex.
    """
    t = np.arange(len(index))
    data = {}
    for k in range(1, order + 1):
        data[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        data[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)

    return pd.DataFrame(data, index=index)
