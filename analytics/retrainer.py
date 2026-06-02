"""Incremental retraining utilities for target forecast residual models.

This trains a residual model per asset mapping (features + forecast_price) -> (actual - forecast).
The model is saved to `models/{asset}_residual.joblib` and safely swapped.
"""
from typing import Callable, Dict, List, Tuple
import os
import csv
import json
import tempfile

import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib


def _build_residual_training_pairs_from_history(
    asset: str,
    yf_ticker: str,
    fetch_history_fn: Callable[[str, str], object],
    min_samples: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    try:
        from analytics.target_price_forecast import _backtest_interval, _feature_frame, FORECAST_INTERVALS
    except Exception:
        return []

    history = fetch_history_fn(yf_ticker, asset)
    if history is None or history.empty:
        return []

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, minutes in FORECAST_INTERVALS:
        horizon_steps = max(1, round(minutes / 5))
        for end_index in range(45, len(history) - horizon_steps):
            try:
                window = history.iloc[: end_index + 1].copy()
                close_col = "Close" if "Close" in window.columns else "Adj Close"
                if close_col not in window.columns or len(window) <= horizon_steps:
                    continue

                backtest = _backtest_interval(window, close_col, horizon_steps)
                if not backtest:
                    continue

                model_base = float(window[close_col].iloc[-1])
                forecast_price = float(model_base * (1.0 + backtest["predicted_return"]))
                actual_price = float(history.iloc[end_index + horizon_steps][close_col])
                if model_base <= 0 or forecast_price <= 0 or actual_price <= 0:
                    continue

                feats = _feature_frame(window, close_col).iloc[-1].fillna(0.0).values
                x = np.concatenate([feats, np.array([forecast_price])])
                y = np.array([actual_price - forecast_price])
                pairs.append((x, y))
            except Exception:
                continue

    return pairs[: max(min_samples, len(pairs))]


def train_residual_models(
    completed_csv: str,
    asset_map: Dict[str, tuple],
    fetch_history_fn: Callable[[str, str], object],
    out_dir: str = "models",
    min_samples: int = 12,
    n_jobs: int = -1,
) -> Dict[str, Dict]:
    """Train residual models for assets from completed outcomes CSV.

    completed_csv: path to CSV written by app
    asset_map: mapping asset_key -> (label, currency, yf_ticker)
    fetch_history_fn: function(yf_ticker, asset_key) -> DataFrame (history)
    Returns dict of trained assets metadata.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows_by_asset = {}
    if os.path.exists(completed_csv):
        try:
            with open(completed_csv, "r", newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    asset = r.get("asset")
                    if not asset:
                        continue
                    rows_by_asset.setdefault(asset, []).append(r)
        except Exception:
            pass

    assets_to_train = set(rows_by_asset.keys()) or set(asset_map.keys())
    trained = {}
    for asset in assets_to_train:
        rows = rows_by_asset.get(asset, [])
        yf_ticker = asset_map.get(asset, (None, None, asset))[2]
        if not yf_ticker:
            continue

        X_list = []
        y_list = []
        for r in rows:
            try:
                forecast_price = float(r.get("Forecast Price") or r.get("forecast_price") or 0.0)
                actual_price = float(r.get("Actual Price") or r.get("actual_price") or 0.0)
            except Exception:
                continue
            if forecast_price <= 0:
                continue

            # Fetch latest history and build features with the same helpers used by forecast engine
            try:
                hist = fetch_history_fn(yf_ticker, asset)
                if hist is None or hist.empty:
                    continue
                # Import feature builder lazily to avoid circular imports
                from analytics.target_price_forecast import _feature_frame
                feats = _feature_frame(hist, "Close").iloc[-1].fillna(0.0).values
                # Combine forecast price as a feature
                x = np.concatenate([feats, np.array([forecast_price])])
                residual = actual_price - forecast_price
                X_list.append(x)
                y_list.append(residual)
            except Exception:
                continue

        if len(X_list) < min_samples:
            supplement = _build_residual_training_pairs_from_history(asset, yf_ticker, fetch_history_fn, min_samples)
            for x, y_val in supplement:
                X_list.append(x)
                y_list.append(float(y_val))

        if len(X_list) < min_samples:
            continue

        X = np.vstack(X_list)
        y = np.array(y_list)

        # Train random forest residual regressor
        try:
            model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=n_jobs)
            model.fit(X, y)
            new_mae = float(np.mean(np.abs(model.predict(X) - y)))
            final_path = os.path.join(out_dir, f"{asset}_residual.joblib")
            save_model = True

            if os.path.exists(final_path):
                old_model = load_residual_model(final_path)
                if old_model is not None:
                    try:
                        old_mae = float(np.mean(np.abs(old_model.predict(X) - y)))
                        save_model = new_mae < old_mae
                    except Exception:
                        save_model = True

            if save_model:
                tmpf = tempfile.NamedTemporaryFile(delete=False, dir=out_dir)
                joblib.dump(model, tmpf.name)
                tmpf.close()
                os.replace(tmpf.name, final_path)
                trained[asset] = {
                    "model_path": final_path,
                    "samples": len(X_list),
                    "mae": new_mae,
                }
        except Exception:
            continue

    # Write metadata
    meta_path = os.path.join(out_dir, "residuals_meta.json")
    try:
        with open(meta_path, "w") as mf:
            json.dump(trained, mf)
    except Exception:
        pass

    return trained


def load_residual_model(path: str):
    try:
        if os.path.exists(path):
            return joblib.load(path)
    except Exception:
        pass
    return None
