"""Visualization functions for forecast evaluation."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


sns.set_theme(style="whitegrid")


def plot_actual_vs_predicted(actual_day, predicted_day, origin_date, model_name, ax=None):
    """Plot one day's actual vs predicted load (24 hours)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.get_figure()

    hours = range(24)
    ax.plot(hours, actual_day, "k-", linewidth=2, label="Actual")
    ax.plot(hours, predicted_day, "r--", linewidth=1.5, label=model_name)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Load (MW)")
    ax.set_title(f"{model_name} — {origin_date}")
    ax.legend()
    ax.set_xticks(range(0, 24, 3))

    return fig


def plot_sample_days(actuals, predictions, origins, model_name, n_days=4, save_path=None):
    """2x2 grid of actual-vs-predicted for sample days."""
    n_days = min(n_days, len(origins))
    indices = np.random.choice(len(origins), size=n_days, replace=False)
    indices.sort()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, idx in zip(axes.flat, indices):
        origin_str = str(origins[idx])[:10]
        plot_actual_vs_predicted(actuals[idx], predictions[idx], origin_str, model_name, ax=ax)

    fig.suptitle(f"{model_name} — Sample Days", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def plot_horizon_breakdown(metrics_by_horizon_dict, model_names, save_path=None):
    """MAE vs forecast horizon (h=0..23), one line per model."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for name in model_names:
        mae_arr = metrics_by_horizon_dict[name]["MAE"]
        ax.plot(range(24), mae_arr, marker="o", markersize=3, label=name)

    ax.set_xlabel("Forecast horizon (hours ahead)")
    ax.set_ylabel("MAE (MW)")
    ax.set_title("MAE by Forecast Horizon")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def plot_error_heatmap(actuals, predictions, origins, model_name, save_path=None):
    """Heatmap: hour-of-day (x) vs day-of-week (y), color = mean absolute error."""
    errors = np.abs(actuals - predictions)  # (n_days, 24)

    # Map origins to day-of-week
    dows = [o.weekday() for o in origins]
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # Build (7, 24) matrix of mean errors
    heatmap_data = np.full((7, 24), np.nan)
    for dow in range(7):
        mask = [d == dow for d in dows]
        if any(mask):
            heatmap_data[dow] = errors[mask].mean(axis=0)

    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(
        heatmap_data,
        ax=ax,
        xticklabels=range(24),
        yticklabels=dow_names,
        cmap="YlOrRd",
        cbar_kws={"label": "MAE (MW)"},
    )
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_title(f"{model_name} — Error Heatmap")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def plot_residuals(actuals, predictions, model_name, save_path=None):
    """Histogram of residuals + Q-Q plot."""
    residuals = (actuals - predictions).flatten()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram
    ax1.hist(residuals, bins=80, density=True, alpha=0.7, color="steelblue")
    ax1.set_xlabel("Residual (MW)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"{model_name} — Residual Distribution")

    # Q-Q plot
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title(f"{model_name} — Q-Q Plot")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig
