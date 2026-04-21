"""XGBoost wrapper with walk-forward evaluation and SHAP interpretability."""

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

from src.features import build_xgboost_features


_DEFAULT_PARAMS = dict(
    max_depth=6,
    learning_rate=0.1,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)


def train_xgboost(X_train, y_train, X_val=None, y_val=None, params=None):
    """Train XGBoost regressor. Returns fitted model."""
    merged = {**_DEFAULT_PARAMS, **(params or {})}

    use_early_stopping = X_val is not None and y_val is not None
    if not use_early_stopping:
        merged.pop("early_stopping_rounds", None)

    model = xgb.XGBRegressor(**merged)

    fit_kwargs = {}
    if use_early_stopping:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False

    model.fit(X_train, y_train, **fit_kwargs)
    return model


def xgboost_walk_forward(
    train_df,
    test_df,
    horizon=24,
    lags=None,
    include_weather=False,
    load_col="load",
):
    """Walk-forward evaluation of XGBoost.

    Builds features for the combined train+test period using build_xgboost_features(),
    trains one model on the training portion, then predicts day-by-day on test.

    Returns:
        actuals: np.array (n_days, 24)
        predictions: np.array (n_days, 24)
        origins: list of pd.Timestamp
        model: fitted XGBoost model (for SHAP)
        feature_cols: list of feature column names
    """
    if lags is None:
        lags = [1, 2, 24, 48, 168, 336]

    # Build features on combined data (lags need history from train into test)
    full_df = pd.concat([train_df, test_df]).sort_index()
    feat_df = build_xgboost_features(full_df, lags=lags, load_col=load_col)

    # Remove weather columns if not wanted
    weather_cols = ["temperature_2m", "shortwave_radiation"]
    if not include_weather:
        feat_df = feat_df.drop(
            columns=[c for c in weather_cols if c in feat_df.columns],
            errors="ignore",
        )

    # Feature columns = everything except load
    feature_cols = [c for c in feat_df.columns if c != load_col]

    # Split back into train/test
    train_end = train_df.index[-1]
    test_start = test_df.index[0]
    feat_train = feat_df.loc[:train_end]
    feat_test = feat_df.loc[test_start:]

    # Train
    print(f"Training XGBoost with {len(feature_cols)} features on {len(feat_train)} rows ...")
    X_train = feat_train[feature_cols]
    y_train = feat_train[load_col]
    model = train_xgboost(X_train.values, y_train.values)

    # Walk-forward: predict in non-overlapping 24h blocks
    actuals_list, preds_list, origins_list = [], [], []
    n_test_rows = len(feat_test)
    n_days = n_test_rows // horizon

    for day_idx in range(n_days):
        start = day_idx * horizon
        end = start + horizon
        if end > n_test_rows:
            break

        block = feat_test.iloc[start:end]
        actual = block[load_col].values
        X_block = block[feature_cols].values
        pred = model.predict(X_block)

        actuals_list.append(actual)
        preds_list.append(pred)
        origins_list.append(block.index[0])

        if (day_idx + 1) % 100 == 0:
            print(f"  Progress: {day_idx + 1}/{n_days} days")

    print(f"Walk-forward complete: {len(origins_list)} days evaluated")

    return (
        np.array(actuals_list),
        np.array(preds_list),
        origins_list,
        model,
        feature_cols,
    )


def compute_shap_values(model, X_sample, feature_names=None):
    """Compute SHAP values. Returns shap.Explanation object."""
    if isinstance(X_sample, np.ndarray) and feature_names is not None:
        X_sample = pd.DataFrame(X_sample, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    return explainer(X_sample)


def plot_shap_summary(shap_values, X_sample, save_path=None):
    """SHAP beeswarm summary plot."""
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    return fig


def plot_shap_dependence(shap_values, X_sample, feature_name, save_path=None):
    """SHAP dependence plot for a single feature."""
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(feature_name, shap_values.values, X_sample, ax=ax, show=False)
    ax.set_title(f"SHAP Dependence — {feature_name}")
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return fig


def plot_shap_waterfall(shap_values, idx, save_path=None):
    """SHAP waterfall plot for a single prediction."""
    fig = plt.figure(figsize=(10, 6))
    shap.waterfall_plot(shap_values[idx], show=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    return fig
