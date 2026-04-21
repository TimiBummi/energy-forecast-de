"""Forecast evaluation metrics. All functions take numpy arrays."""

import numpy as np


def mae(actual, predicted):
    """Mean Absolute Error (MW). Arrays can be any shape."""
    return np.mean(np.abs(actual - predicted))


def rmse(actual, predicted):
    """Root Mean Square Error (MW)."""
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mape(actual, predicted):
    """Mean Absolute Percentage Error (%). Excludes zero actuals."""
    mask = actual != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def skill_score(model_mae, persistence_mae):
    """1 - model_mae / persistence_mae. 0 = no better, 1 = perfect, <0 = worse."""
    if persistence_mae == 0:
        return np.nan
    return 1 - model_mae / persistence_mae


def metrics_by_horizon(actual, predicted):
    """Per-horizon metrics. Input shape: (n_days, 24).
    Returns dict with 'MAE' and 'RMSE' arrays of shape (24,)."""
    return {
        "MAE": np.mean(np.abs(actual - predicted), axis=0),
        "RMSE": np.sqrt(np.mean((actual - predicted) ** 2, axis=0)),
    }


def compute_all_metrics(actual, predicted, persistence_mae=None):
    """Compute all metrics. Returns dict."""
    result = {
        "MAE": float(mae(actual, predicted)),
        "RMSE": float(rmse(actual, predicted)),
        "MAPE": float(mape(actual, predicted)),
    }
    if persistence_mae is not None:
        result["skill_score"] = float(skill_score(result["MAE"], persistence_mae))
    return result
