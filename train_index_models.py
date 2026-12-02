"""Train rolling out-of-sample index-direction models for the built-in app."""

import argparse
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analytics.intelligence import enrich_ohlcv

FEATURES = ["RET1", "RET5", "RET10", "RSI", "MACD", "MACD_SIGNAL", "VOL_Z", "BODY"]
INDEXES = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}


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


def factories():
    return [
        RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_leaf=4, random_state=42, class_weight="balanced"),
        GradientBoostingClassifier(n_estimators=160, learning_rate=0.025, max_depth=3, random_state=42),
        make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000)),
    ]


def train_one(symbol, ticker, timeframe, period, interval, live_frame=None):
    frame = normalize_frame(yf.download(ticker, period=period, interval=interval, progress=False, threads=False, auto_adjust=False))
    if live_frame is not None and not live_frame.empty:
        live_columns = normalize_frame(live_frame.copy())
        if not live_columns.empty:
            frame = pd.concat([frame, live_columns], axis=0)
            frame = frame.loc[:, ~frame.columns.duplicated()].copy()
            frame = normalize_frame(frame)
    if len(frame) < 180:
        return {"status": "INSUFFICIENT_DATA", "rows": len(frame)}

    frame = enrich_ohlcv(frame)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    threshold = close.pct_change().abs().rolling(30).median().shift(1)
    threshold = threshold.fillna(max(0.0003, float(close.pct_change().abs().median() or 0.0003)))
    frame["target"] = (close.shift(-1) > close * (1 + threshold.clip(lower=0.0003))).astype(int)

    valid = frame[FEATURES + ["target"]].replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1]
    if len(valid) < 140 or valid["target"].nunique() < 2:
        return {"status": "NO_DIRECTIONAL_VARIATION", "rows": len(frame)}

    fold_scores = []
    for edge in (0.70, 0.80, 0.90):
        split = int(len(valid) * edge)
        train = valid.iloc[:split]
        test = valid.iloc[split:]
        if len(train) < 80 or len(test) < 12:
            continue
        for model in factories():
            try:
                model.fit(train[FEATURES], train["target"])
                fold_scores.append(float(model.score(test[FEATURES], test["target"])))
            except Exception:
                continue

    trained_models = []
    probabilities = []
    latest = frame[FEATURES].iloc[-1:].replace([np.inf, -np.inf], np.nan).fillna(valid[FEATURES].median())
    for model in factories():
        try:
            model.fit(valid[FEATURES], valid["target"])
            trained_models.append(model)
            probabilities.append(float(model.predict_proba(latest)[0][1]))
        except Exception:
            continue

    if not trained_models:
        return {"status": "MODEL_ERROR", "rows": len(frame)}

    os.makedirs("models", exist_ok=True)
    artifact = {
        "models": trained_models,
        "features": FEATURES,
        "accuracy": float(np.mean(fold_scores)) if fold_scores else 0.0,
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
        "probability_up": round(artifact["probability_up"] * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Train rolling index-direction models")
    parser.add_argument("--live-snapshot", default=None, help="JSON file containing live OHLCV frames")
    args = parser.parse_args()

    live_snapshot = None
    if args.live_snapshot:
        try:
            with open(args.live_snapshot, "r", encoding="utf-8") as handle:
                live_snapshot = json.load(handle)
        except Exception:
            live_snapshot = None

    live_symbol = live_snapshot.get("symbol") if isinstance(live_snapshot, dict) else None
    live_frames = live_snapshot.get("frames", {}) if isinstance(live_snapshot, dict) else {}

    live_supported = bool(live_symbol in INDEXES)
    results = {"trained_at": datetime.now().isoformat(), "live_data_integrated": live_supported, "indexes": {}}
    configurations = {
        "daily": ("2y", "1d"),
        "1h": ("60d", "1h"),
        "15m": ("60d", "15m"),
    }

    for symbol, ticker in INDEXES.items():
        results["indexes"][symbol] = {}
        for timeframe, (period, interval) in configurations.items():
            live_frame = None
            if symbol == live_symbol and timeframe in live_frames:
                live_frame = pd.DataFrame(live_frames[timeframe])
            results["indexes"][symbol][timeframe] = train_one(
                symbol, ticker, timeframe, period, interval, live_frame=live_frame
            )

    os.makedirs("models", exist_ok=True)
    with open(os.path.join("models", "training_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
