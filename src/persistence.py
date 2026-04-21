"""Seasonal naive (persistence) baseline: same hour last week."""

import numpy as np


def persistence_forecast(df, horizon=24, seasonal_lag=168, load_col="load"):
    """Walk-forward persistence baseline.

    ŷ(t+h) = y(t+h - seasonal_lag) for h=0..horizon-1.

    Args:
        df: DataFrame with datetime index and load column.
            Must include enough history before the evaluation period
            for the seasonal lag (168h = 1 week).
        horizon: forecast steps (24)
        seasonal_lag: lookback for naive forecast (168 = same hour last week)
        load_col: name of load column

    Returns:
        actuals: np.array (n_days, horizon)
        predictions: np.array (n_days, horizon)
        origins: list of datetime origins
    """
    load = df[load_col].values
    index = df.index

    actuals, predictions, origins = [], [], []

    for i in range(seasonal_lag, len(load) - horizon + 1, horizon):
        actual = load[i : i + horizon]
        predicted = load[i - seasonal_lag : i - seasonal_lag + horizon]

        if len(actual) == horizon and len(predicted) == horizon:
            actuals.append(actual)
            predictions.append(predicted)
            origins.append(index[i])

    return np.array(actuals), np.array(predictions), origins
