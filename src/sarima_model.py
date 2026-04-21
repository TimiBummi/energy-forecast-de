"""
sarima_model.py
SARIMAX wrapper with walk-forward evaluation for day-ahead electricity load forecasting.
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features import build_fourier_features


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fit_sarima(train_series, order=(2, 0, 2), seasonal_order=(1, 1, 1, 24),
               exog_train=None):
    """Fit a SARIMAX model and return the fitted result.

    Parameters
    ----------
    train_series : pd.Series
        Hourly electricity load values with a DatetimeIndex.
    order : tuple
        Non-seasonal (p, d, q) order.
    seasonal_order : tuple
        Seasonal (P, D, Q, s) order.  s=24 for hourly data with a daily cycle.
    exog_train : pd.DataFrame or None
        Optional exogenous regressors (e.g. Fourier terms) aligned with
        train_series.

    Returns
    -------
    statsmodels.tsa.statespace.sarimax.SARIMAXResultsWrapper
        Fitted SARIMAX model.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train_series,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=200)
    return result


def sarima_walk_forward(
    train_df,
    test_df,
    order=(2, 0, 2),
    seasonal_order=(1, 1, 1, 24),
    fourier_order=5,
    horizon=24,
    refit_every_n_days=7,
    load_col="load",
):
    """Walk-forward evaluation of SARIMAX with Fourier exogenous terms.

    At each forecast origin (spaced *horizon* hours apart across *test_df*):

    1. Builds Fourier features for the combined train+test period via
       ``build_fourier_features()``.
    2. Refits the SARIMAX model every *refit_every_n_days* days using all
       data available up to (but not including) the forecast origin.  On days
       where a refit is not due, the existing fitted model is used with an
       ``apply()`` call to update its state.
    3. Forecasts the next *horizon* hours with ``model.forecast()``.
    4. Collects actuals and predictions.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data with a DatetimeIndex and at minimum the *load_col*
        column.  Any additional columns are treated as potential exogenous
        regressors.
    test_df : pd.DataFrame
        Test data with the same structure as *train_df*.
    order : tuple
        Non-seasonal (p, d, q) order passed to SARIMAX.
    seasonal_order : tuple
        Seasonal (P, D, Q, s) order.
    fourier_order : int
        Number of Fourier sine/cosine pairs to include as exogenous terms.
    horizon : int
        Forecast horizon in hours (default 24 → one full day).
    refit_every_n_days : int
        Full model refit frequency.  A refit always happens on day 0.
    load_col : str
        Name of the load column in the DataFrames.

    Returns
    -------
    actuals : np.ndarray, shape (n_days, 24)
    predictions : np.ndarray, shape (n_days, 24)
    origins : list of pd.Timestamp
        Forecast origin timestamps (start of each predicted window).
    """
    # ------------------------------------------------------------------
    # 1. Combine train + test and build Fourier features for the full range
    # ------------------------------------------------------------------
    full_df = pd.concat([train_df, test_df]).sort_index()
    fourier_full = build_fourier_features(full_df.index, period=168, order=fourier_order)

    train_load = train_df[load_col]
    train_fourier = fourier_full.loc[train_df.index]

    n_test_steps = len(test_df)
    n_days = n_test_steps // horizon  # number of complete forecast windows

    actuals = np.empty((n_days, horizon))
    predictions = np.empty((n_days, horizon))
    origins = []

    fitted_model = None

    for day_idx in range(n_days):
        # ------------------------------------------------------------------
        # Build the "history" window available at this forecast origin
        # ------------------------------------------------------------------
        origin_pos = len(train_df) + day_idx * horizon
        origin_ts = full_df.index[origin_pos]
        origins.append(origin_ts)

        history_load = full_df[load_col].iloc[:origin_pos]
        history_fourier = fourier_full.iloc[:origin_pos]

        # Actuals for this window
        actuals[day_idx] = (
            full_df[load_col].iloc[origin_pos: origin_pos + horizon].values
        )

        # Future Fourier features (the window we want to forecast)
        future_fourier = fourier_full.iloc[origin_pos: origin_pos + horizon]

        # ------------------------------------------------------------------
        # 2. Fit / refit on schedule
        # ------------------------------------------------------------------
        should_refit = (day_idx % refit_every_n_days == 0) or (fitted_model is None)

        if should_refit:
            try:
                fitted_model = fit_sarima(
                    history_load,
                    order=order,
                    seasonal_order=seasonal_order,
                    exog_train=history_fourier,
                )
            except Exception as exc:  # noqa: BLE001
                # Convergence failure — fall back to the previous model if
                # available, otherwise emit NaNs for this window.
                if fitted_model is None:
                    predictions[day_idx] = np.nan
                    if day_idx % 50 == 0:
                        print(
                            f"Day {day_idx:4d}/{n_days} | origin={origin_ts} | "
                            f"WARN initial fit failed: {exc}"
                        )
                    continue
                # Keep the old fitted_model and fall through to forecasting.
                print(
                    f"Day {day_idx:4d}/{n_days} | origin={origin_ts} | "
                    f"WARN refit failed (keeping previous model): {exc}"
                )
        else:
            # Apply the stored parameters to the extended history so the
            # model's Kalman filter state is current.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted_model = fitted_model.apply(
                        history_load, exog=history_fourier, refit=False
                    )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Day {day_idx:4d}/{n_days} | origin={origin_ts} | "
                    f"WARN apply failed: {exc}"
                )

        # ------------------------------------------------------------------
        # 3. Forecast next *horizon* hours
        # ------------------------------------------------------------------
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = fitted_model.forecast(steps=horizon, exog=future_fourier)
            predictions[day_idx] = fc.values
        except Exception as exc:  # noqa: BLE001
            predictions[day_idx] = np.nan
            print(
                f"Day {day_idx:4d}/{n_days} | origin={origin_ts} | "
                f"WARN forecast failed: {exc}"
            )

        # ------------------------------------------------------------------
        # 4. Progress logging
        # ------------------------------------------------------------------
        if day_idx % 50 == 0:
            print(f"Day {day_idx:4d}/{n_days} | origin={origin_ts}")

    return actuals, predictions, origins
