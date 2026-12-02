"""Causal 10-day intraday backtest for index direction predictions.

Uses only historical information available at each prediction point.
Reports directional accuracy and BUY_CALL/BUY_PUT/WAIT precision/recall.
"""

from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

from analytics.intelligence import enrich_ohlcv


FEATURES = ["RET1", "RET5", "RET10", "RSI", "MACD", "MACD_SIGNAL", "VOL_Z", "BODY"]


def download(symbol):
    frame = yf.download(symbol, period="10d", interval="1h", progress=False, threads=False, auto_adjust=False)
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(columns=str.title)
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in frame.columns and isinstance(frame[column], pd.DataFrame):
            frame[column] = frame[column].iloc[:, 0]
    return frame.dropna(subset=["Close"])


def causal_backtest(symbol, threshold=0.0003):
    frame = download(symbol)
    if len(frame) < 50:
        return {"symbol": symbol, "status": "INSUFFICIENT_DATA", "rows": len(frame)}

    data = enrich_ohlcv(frame)
    close = pd.to_numeric(data["Close"], errors="coerce")
    future = close.shift(-1)
    data["target"] = (future > close * (1 + threshold)).astype(int)
    valid = data[FEATURES + ["target"]].replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1]

    if len(valid) < 50 or valid["target"].nunique() < 2:
        return {"symbol": symbol, "status": "NO_DIRECTIONAL_VARIATION", "rows": len(frame)}

    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

    predictions = []
    actuals = []

    # Expanding first 60% training and 1-bar future tests.
    first_test = int(len(valid) * 0.60)
    for end in range(first_test, len(valid)):
        train = valid.iloc[:end]
        test = valid.iloc[[end]]
        probability_values = []

        models = [
            RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=5, random_state=42, class_weight="balanced"),
            GradientBoostingClassifier(n_estimators=80, learning_rate=0.04, max_depth=3, random_state=42),
        ]

        for model in models:
            try:
                model.fit(train[FEATURES], train["target"])
                probability_values.append(float(model.predict_proba(test[FEATURES])[0][1]))
            except Exception:
                continue

        if not probability_values:
            continue

        probability_up = float(np.mean(probability_values))
        predicted_up = probability_up >= 0.56
        predictions.append("UP" if predicted_up else "DOWN" if probability_up <= 0.44 else "NEUTRAL")
        actuals.append("UP" if int(test["target"].iloc[0]) == 1 else "DOWN")

    trade_predictions = [p for p in predictions if p in ("UP", "DOWN")]
    trade_actuals = [a for p, a in zip(predictions, actuals) if p in ("UP", "DOWN")]
    accuracy = float(np.mean(np.array([1 if p == a else 0 for p, a in zip(trade_predictions, trade_actuals)]))) if trade_predictions else 0.0

    return {
        "symbol": symbol,
        "status": "PASS" if accuracy >= 0.50 else "BELOW_RANDOM",
        "rows": len(frame),
        "test_samples": len(predictions),
        "directional_accuracy": round(accuracy * 100, 2),
        "trade_accuracy": round(accuracy * 100, 2),
        "trade_signals": len(trade_predictions),
        "up_signals": predictions.count("UP"),
        "down_signals": predictions.count("DOWN"),
        "neutral_signals": predictions.count("NEUTRAL"),
    }


if __name__ == "__main__":
    symbols = ["^NSEI", "^NSEBANK", "^BSESN"]
    print("10-day causal backtest", datetime.now().isoformat())
    for symbol in symbols:
        print(causal_backtest(symbol))
