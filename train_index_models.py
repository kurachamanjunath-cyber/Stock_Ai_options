"""Train rolling out-of-sample index-direction models for the built-in app."""

import argparse
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from analytics.intelligence import (
    MIN_MODEL_ACCURACY_EDGE, MIN_MODEL_BRIER_GAIN, MODEL_FEATURES,
    MODEL_FEATURE_VERSION, MODEL_VALIDATION_VERSION, MIN_SELECTIVE_ACCURACY,
    MIN_SELECTIVE_PREDICTIONS, SELECTIVE_PROBABILITY_THRESHOLD,
    MIN_SELECTIVE_SESSIONS,
    chronological_baseline_score, directional_model_factories, expanding_time_splits,
    enrich_ohlcv, selective_prediction_metrics,
)
from analytics.upstox_integration import UpstoxClient

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)
except Exception:
    pass

FEATURES = MODEL_FEATURES
INDEXES = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}
INTRADAY_HISTORY_START = "2022-01-01"
DAILY_HISTORY_START = "2000-01-01"


def normalize_frame(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(columns=str.title)
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in frame.columns and isinstance(frame[column], pd.DataFrame):
            frame[column] = frame[column].iloc[:, 0]
    return frame.dropna(subset=["Close"])


def fetch_upstox_frame(symbol, interval, days):
    backend_url = os.getenv("STOCK_AI_BACKEND_URL", "").rstrip("/")
    # The app backend intentionally caps interactive history requests at one year;
    # full-history training must query Upstox directly to avoid silent truncation.
    if backend_url and days <= 365:
        try:
            response = requests.get(
                f"{backend_url}/api/history/{symbol}",
                params={"interval": interval, "days": days}, timeout=15,
            )
            if response.status_code == 200:
                payload = response.json()
                if payload.get("interval") == interval and payload.get("records"):
                    frame = pd.DataFrame(payload["records"])
                    frame["DateTime"] = pd.to_datetime(frame["timestamp"])
                    frame = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                    return normalize_frame(frame.set_index("DateTime").sort_index())
        except Exception:
            pass
    client = UpstoxClient()
    return normalize_frame(client.get_history(symbol, interval=interval, days=days))


def train_one(symbol, ticker, timeframe, interval):
    history_start = DAILY_HISTORY_START if timeframe == "daily" else INTRADAY_HISTORY_START
    start_date = pd.Timestamp(history_start, tz="Asia/Kolkata")
    days = max(1, (pd.Timestamp.now(tz="Asia/Kolkata").normalize() - start_date).days + 1)
    frame = fetch_upstox_frame(symbol, interval, days=days)
    if timeframe == "daily" and frame is not None and not frame.empty:
        local_index = pd.DatetimeIndex(frame.index)
        local_index = local_index.tz_localize("Asia/Kolkata") if local_index.tz is None else local_index.tz_convert("Asia/Kolkata")
        frame = frame.copy()
        frame["_session_date"] = local_index.date
        frame = frame.loc[[day.weekday() < 5 for day in local_index.date]]
        aggregations = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in frame:
            aggregations["Volume"] = "sum"
        if "OI" in frame:
            aggregations["OI"] = "last"
        frame = frame.groupby("_session_date", sort=True).agg(aggregations)
        frame.index = pd.DatetimeIndex(frame.index).tz_localize("Asia/Kolkata")
    training_dates = pd.DatetimeIndex(frame.index)
    session_count = len(set((training_dates.tz_localize("Asia/Kolkata") if training_dates.tz is None else training_dates.tz_convert("Asia/Kolkata")).date)) if len(frame) else 0
    date_range = {
        "training_sessions": session_count,
        "training_start": str(frame.index[0]) if len(frame) else None,
        "training_end": str(frame.index[-1]) if len(frame) else None,
        "training_window_sessions": "all_available",
        "training_start_requested": history_start,
    }
    if session_count < 30 or len(frame) < 180:
        return {"status": "INSUFFICIENT_DATA_FOR_VALIDATION", "rows": len(frame), **date_range}

    frame = enrich_ohlcv(frame)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    next_close = close.shift(-1)
    frame["target"] = np.where(next_close.notna(), (next_close > close).astype(float), np.nan)

    valid = frame[FEATURES + ["target"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 140 or valid["target"].nunique() < 2:
        return {"status": "NO_DIRECTIONAL_VARIATION", "rows": len(frame), **date_range}

    fold_scores = []
    fold_baseline_accuracies = []
    fold_briers = []
    fold_brier_baselines = []
    out_of_sample_probabilities = []
    out_of_sample_labels = []
    out_of_sample_timestamps = []
    out_of_sample_probabilities = []
    out_of_sample_labels = []
    for train, test in expanding_time_splits(valid):
        model_probabilities = []
        for model in directional_model_factories():
            try:
                model.fit(train[FEATURES], train["target"])
                probabilities = model.predict_proba(test[FEATURES])
                classes = list(model.classes_)
                model_probabilities.append(probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(test)))
            except Exception:
                continue
        if not model_probabilities:
            continue
        ensemble_up = np.mean(np.vstack(model_probabilities), axis=0)
        test_labels = test["target"].to_numpy()
        fold_scores.append(float(np.mean((ensemble_up >= 0.5) == test_labels)))
        fold_briers.append(float(np.mean((ensemble_up - test_labels) ** 2)))
        out_of_sample_probabilities.extend(ensemble_up.tolist())
        out_of_sample_labels.extend(test_labels.astype(int).tolist())
        out_of_sample_timestamps.extend(test.index.tolist())
        out_of_sample_probabilities.extend(ensemble_up.tolist())
        out_of_sample_labels.extend(test_labels.astype(int).tolist())
        baseline_accuracy, baseline_brier, _ = chronological_baseline_score(train, test)
        fold_baseline_accuracies.append(baseline_accuracy)
        fold_brier_baselines.append(baseline_brier)

    trained_models = []
    probabilities = []
    latest = frame[FEATURES].iloc[-1:].replace([np.inf, -np.inf], np.nan).fillna(valid[FEATURES].median())
    for model in directional_model_factories():
        try:
            model.fit(valid[FEATURES], valid["target"])
            trained_models.append(model)
            prediction = model.predict_proba(latest)[0]
            classes = list(model.classes_)
            probabilities.append(float(prediction[classes.index(1)]) if 1 in classes else 0.0)
        except Exception:
            continue

    if not trained_models or not fold_scores or not fold_briers:
        return {"status": "MODEL_ERROR", "rows": len(frame), **date_range}

    holdout_accuracy = float(np.mean(fold_scores))
    baseline_accuracy = float(np.mean(fold_baseline_accuracies)) if fold_baseline_accuracies else 1.0
    holdout_brier = float(np.mean(fold_briers))
    baseline_brier = float(np.mean(fold_brier_baselines)) if fold_brier_baselines else 1.0
    accuracy_edge = holdout_accuracy - baseline_accuracy
    brier_gain = baseline_brier - holdout_brier
    selective = selective_prediction_metrics(out_of_sample_probabilities, out_of_sample_labels,
                                             out_of_sample_timestamps)
    selective_pass = (selective["predictions"] >= MIN_SELECTIVE_PREDICTIONS
                      and selective["sessions"] >= MIN_SELECTIVE_SESSIONS
                      and selective["accuracy"] is not None
                      and selective["accuracy"] >= MIN_SELECTIVE_ACCURACY)
    if (accuracy_edge < MIN_MODEL_ACCURACY_EDGE or brier_gain < MIN_MODEL_BRIER_GAIN or not selective_pass):
        return {"status": "NO_VALIDATED_EDGE", "rows": len(frame), "accuracy": round(holdout_accuracy * 100, 2),
                "baseline_accuracy": round(baseline_accuracy * 100, 2),
                "brier": round(holdout_brier, 4), "baseline_brier": round(baseline_brier, 4),
                "accuracy_edge": round(accuracy_edge * 100, 2), "brier_gain": round(brier_gain, 4),
                "selective_threshold": SELECTIVE_PROBABILITY_THRESHOLD,
                "selective_accuracy": None if selective["accuracy"] is None else round(selective["accuracy"] * 100, 2),
                "selective_predictions": selective["predictions"],
                "selective_sessions": selective["sessions"],
                "selective_coverage": round(selective["coverage"] * 100, 2), **date_range}

    os.makedirs("models", exist_ok=True)
    artifact = {
        "models": trained_models,
        "features": FEATURES,
        "model_feature_version": MODEL_FEATURE_VERSION,
        "validation_version": MODEL_VALIDATION_VERSION,
        "target_definition": "next candle closes up versus down",
        "accuracy": holdout_accuracy,
        "accuracy_edge": accuracy_edge,
        "baseline_accuracy": baseline_accuracy,
        "brier": holdout_brier,
        "baseline_brier": baseline_brier,
        "selective_threshold": SELECTIVE_PROBABILITY_THRESHOLD,
        "selective_accuracy": selective["accuracy"],
        "selective_predictions": selective["predictions"],
        "selective_sessions": selective["sessions"],
        "selective_coverage": selective["coverage"],
        "minimum_accuracy_edge": MIN_MODEL_ACCURACY_EDGE,
        "minimum_brier_gain": MIN_MODEL_BRIER_GAIN,
        "minimum_selective_accuracy": MIN_SELECTIVE_ACCURACY,
        "minimum_selective_predictions": MIN_SELECTIVE_PREDICTIONS,
        "minimum_selective_sessions": MIN_SELECTIVE_SESSIONS,
        "validation_status": "VALIDATED",
        "training_window_sessions": "all_available",
        "training_scope": "all_available",
        "validation_method": "three disjoint expanding walk-forward folds with one-bar boundary purge and 95% selective precision gate",
        "training_sessions": session_count,
        "training_start": date_range["training_start"],
        "training_end": date_range["training_end"],
        "data_source": "Upstox V3",
        "probability_up": float(np.mean(probabilities)),
        "trained_at": datetime.now().isoformat(),
        "rows": len(frame),
        "ticker": ticker,
        "timeframe": timeframe,
    }
    path = os.path.join("models", f"{symbol}_{timeframe}_ensemble.joblib")
    joblib.dump(artifact, path)

    return {
        "status": "SUCCESS",
        "artifact": path,
        "rows": len(frame),
        "accuracy": round(artifact["accuracy"] * 100, 2),
        "baseline_accuracy": round(baseline_accuracy * 100, 2),
        "brier": round(holdout_brier, 4),
        "baseline_brier": round(baseline_brier, 4),
        "accuracy_edge": round(accuracy_edge * 100, 2),
        "brier_gain": round(brier_gain, 4),
        "selective_threshold": SELECTIVE_PROBABILITY_THRESHOLD,
        "selective_accuracy": round(selective["accuracy"] * 100, 2),
        "selective_predictions": selective["predictions"],
        "selective_sessions": selective["sessions"],
        "selective_coverage": round(selective["coverage"] * 100, 2),
        "probability_up": round(artifact["probability_up"] * 100, 2),
        **date_range,
    }


def main():
    argparse.ArgumentParser(description="Train index models on all available Upstox V3 candle history").parse_args()
    results = {"trained_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
               "training_window_sessions": "all_available", "training_scope": "all_available",
               "validation_method": "three disjoint expanding walk-forward folds with one-bar boundary purge and 95% selective precision gate",
               "model_feature_version": MODEL_FEATURE_VERSION,
               "validation_version": MODEL_VALIDATION_VERSION,
               "target_definition": "next candle closes up versus down",
               "baseline_definition": "majority-rate or 60/40 momentum baseline selected on earlier training data only",
               "minimum_accuracy_edge": MIN_MODEL_ACCURACY_EDGE,
               "minimum_brier_gain": MIN_MODEL_BRIER_GAIN,
               "selective_probability_threshold": SELECTIVE_PROBABILITY_THRESHOLD,
               "minimum_selective_accuracy": MIN_SELECTIVE_ACCURACY,
               "minimum_selective_predictions": MIN_SELECTIVE_PREDICTIONS,
               "minimum_selective_sessions": MIN_SELECTIVE_SESSIONS,
               "data_source": "Upstox V3", "indexes": {}}
    configurations = {
        "daily": "1d",
        "1h": "1h",
        "15m": "15m",
    }

    for symbol, ticker in INDEXES.items():
        results["indexes"][symbol] = {}
        for timeframe, interval in configurations.items():
            try:
                result = train_one(symbol, ticker, timeframe, interval)
                results["indexes"][symbol][timeframe] = result
                if result.get("status") == "NO_VALIDATED_EDGE":
                    artifact_path = os.path.join("models", f"{symbol}_{timeframe}_ensemble.joblib")
                    if os.path.exists(artifact_path):
                        os.remove(artifact_path)
            except Exception as exc:
                results["indexes"][symbol][timeframe] = {"status": "DATA_ERROR", "detail": str(exc)[:300]}

    os.makedirs("models", exist_ok=True)
    complete_history = all(
        metrics.get("rows", 0) > 0
        for timeframes in results["indexes"].values()
        for metrics in timeframes.values()
    )
    metadata_name = "training_meta.json" if complete_history else "training_attempt_meta.json"
    with open(os.path.join("models", metadata_name), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    if not complete_history:
        print("Historical data was incomplete; retained the last complete training metadata.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
