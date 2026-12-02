"""Professional-grade decision support for Indian index options.

This module combines multi-timeframe trend, momentum, volatility, liquidity and
walk-forward model evidence. It intentionally returns WAIT when data quality or
confirmation is insufficient. It never represents any signal as guaranteed.
"""

from datetime import datetime
from typing import Dict, List, Optional

import joblib
import numpy as np
import os
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def enrich_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic indicators used by the ensemble decision engine."""
    data = frame.copy()
    for column in ("Open", "High", "Low", "Close"):
        if column not in data:
            raise ValueError(f"Missing OHLC column: {column}")

    close = pd.to_numeric(data["Close"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    volume = pd.to_numeric(data.get("Volume", pd.Series(0.0, index=data.index)), errors="coerce").fillna(0)

    data["EMA9"] = close.ewm(span=9, adjust=False).mean()
    data["EMA21"] = close.ewm(span=21, adjust=False).mean()
    data["SMA20"] = close.rolling(20).mean()
    data["SMA50"] = close.rolling(50).mean()
    data["VWAP"] = (close * volume).cumsum() / volume.cumsum().replace(0, np.nan)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    data["MACD"] = macd
    data["MACD_SIGNAL"] = macd.ewm(span=9, adjust=False).mean()

    previous_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
    data["ATR"] = tr.rolling(14).mean()
    data["RET1"] = close.pct_change()
    data["RET5"] = close.pct_change(5)
    data["RET10"] = close.pct_change(10)
    data["VOL_Z"] = ((volume - volume.rolling(20).mean()) / volume.rolling(20).std().replace(0, np.nan)).fillna(0)
    data["BODY"] = (close - pd.to_numeric(data["Open"], errors="coerce")) / close.replace(0, np.nan)
    data = data.replace([np.inf, -np.inf], np.nan)
    return data


def calculate_data_quality(frames: Dict[str, pd.DataFrame], spot: float, quote_timestamp: Optional[datetime]) -> Dict:
    """Validate freshness and completeness across required timeframes."""
    issues: List[str] = []
    total_score = 100.0

    if spot <= 0:
        issues.append("Spot price unavailable")
        total_score -= 50

    if quote_timestamp:
        try:
            timestamp = quote_timestamp
            if getattr(timestamp, "tzinfo", None) is not None:
                timestamp = timestamp.replace(tzinfo=None)
            age_seconds = max(0.0, (datetime.now() - timestamp).total_seconds())
        except Exception:
            age_seconds = 999999.0
        if age_seconds > 300:
            issues.append("Live quote older than 5 minutes")
            total_score -= 25
    else:
        issues.append("Quote timestamp unavailable")
        total_score -= 10

    for name in ("15m", "1h", "daily"):
        frame = frames.get(name)
        if frame is None or len(frame) < 60:
            issues.append(f"Insufficient {name} history")
            total_score -= 15
        elif frame[["Open", "High", "Low", "Close"]].tail(20).isna().any().any():
            issues.append(f"Missing recent {name} OHLC values")
            total_score -= 10

    return {"score": max(0.0, min(100.0, total_score)), "issues": issues}


def walk_forward_directional_score(frame: pd.DataFrame, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> Dict:
    """Train on earlier rows, validate on later rows, and score the latest candle."""
    features = ["RET1", "RET5", "RET10", "RSI", "MACD", "MACD_SIGNAL", "VOL_Z", "BODY"]
    if len(frame) < 180:
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "INSUFFICIENT_HISTORY"}

    data = frame.copy()
    close = pd.to_numeric(data["Close"], errors="coerce")
    rolling_threshold = close.pct_change().abs().rolling(30).median().shift(1)
    rolling_threshold = rolling_threshold.fillna(max(0.0003, float(close.pct_change().abs().median() or 0.0003)))
    data["target"] = (close.shift(-1) > close * (1 + rolling_threshold.clip(lower=0.0003))).astype(int)

    valid = data[features + ["target"]].replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1]
    if len(valid) < 140 or valid["target"].nunique() < 2:
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "NO_DIRECTIONAL_VARIATION"}

    latest = frame[features].iloc[-1:].replace([np.inf, -np.inf], np.nan)
    if latest.isna().any(axis=1).iloc[0]:
        latest = latest.fillna(valid[features].median())

    def factories():
        return [
            RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=5, random_state=42, class_weight="balanced"),
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42),
            make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000)),
        ]

    fold_scores = []
    for fold_edge in (0.70, 0.80, 0.90):
        split = int(len(valid) * fold_edge)
        train = valid.iloc[:split]
        test = valid.iloc[split:]
        if len(train) < 80 or len(test) < 12:
            continue
        for model in factories():
            try:
                model.fit(train[features], train["target"])
                fold_scores.append(float(model.score(test[features], test["target"])))
            except Exception:
                continue

    probability_values = []
    for model in factories():
        try:
            model.fit(valid[features], valid["target"])
            probability_values.append(float(model.predict_proba(latest)[0][1]))
        except Exception:
            continue

    trained_artifact = None
    if symbol and timeframe:
        artifact_path = os.path.join("models", f"{symbol}_{timeframe}_ensemble.joblib")
        if os.path.exists(artifact_path):
            try:
                trained_artifact = joblib.load(artifact_path)
            except Exception:
                trained_artifact = None

    if trained_artifact:
        artifact_probability_values = []
        for artifact_model in trained_artifact.get("models", []):
            try:
                artifact_probability_values.append(float(artifact_model.predict_proba(latest)[0][1]))
            except Exception:
                continue
        if artifact_probability_values:
            return {
                "probability_up": float(np.mean(artifact_probability_values)),
                "accuracy": float(trained_artifact.get("accuracy", 0.0)),
                "status": "SUCCESS_PRETRAINED",
            }

    if not probability_values:
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "MODEL_ERROR"}

    return {
        "probability_up": float(np.mean(probability_values)),
        "accuracy": float(np.mean(fold_scores)) if fold_scores else 0.0,
        "status": "SUCCESS",
    }


def get_market_intelligence(frames: Dict[str, pd.DataFrame], spot: float, quote_timestamp: Optional[datetime] = None, symbol: Optional[str] = None) -> Dict:
    """Combine technical and walk-forward evidence into a cautious trade decision."""
    quality = calculate_data_quality(frames, spot, quote_timestamp)
    timeframes = {}
    weighted_up = 0.0
    weighted_down = 0.0
    reasons: List[str] = []
    weights = {"15m": 0.35, "1h": 0.40, "daily": 0.25}

    for name, frame in frames.items():
        if frame is None or len(frame) < 60:
            continue
        enriched = enrich_ohlcv(frame)
        row = enriched.iloc[-1]
        close = _safe_float(row["Close"])
        ema9 = _safe_float(row["EMA9"])
        ema21 = _safe_float(row["EMA21"])
        sma20 = _safe_float(row["SMA20"])
        rsi = _safe_float(row["RSI"], 50.0)
        macd = _safe_float(row["MACD"])
        macd_signal = _safe_float(row["MACD_SIGNAL"])
        ret1 = _safe_float(row["RET1"])
        weight = weights.get(name, 0.20)

        direction = "NEUTRAL"
        if close > ema9 and ema9 > ema21 and close > sma20 and macd >= macd_signal:
            direction = "UP"
            weighted_up += weight
            reasons.append(f"{name}: bullish trend and MACD")
        elif close < ema9 and ema9 < ema21 and close < sma20 and macd <= macd_signal:
            direction = "DOWN"
            weighted_down += weight
            reasons.append(f"{name}: bearish trend and MACD")

        if rsi > 58:
            weighted_up += weight * 0.25
        elif rsi < 42:
            weighted_down += weight * 0.25

        if ret1 > 0:
            weighted_up += weight * 0.10
        elif ret1 < 0:
            weighted_down += weight * 0.10

        model = walk_forward_directional_score(enriched, symbol=symbol, timeframe=name)
        probability_up = model["probability_up"]
        if model["status"] == "SUCCESS":
            if probability_up >= 0.56:
                weighted_up += weight * 0.50
            elif probability_up <= 0.44:
                weighted_down += weight * 0.50

        timeframes[name] = {
            "direction": direction,
            "rsi": rsi,
            "probability_up": probability_up,
            "model_accuracy": model["accuracy"],
            "model_status": model["status"],
            "close": close,
        }

    total = weighted_up + weighted_down
    if total <= 0:
        dominant = "NEUTRAL"
        edge = 0.0
    else:
        dominant = "UP" if weighted_up > weighted_down else "DOWN" if weighted_down > weighted_up else "NEUTRAL"
        edge = abs(weighted_up - weighted_down) / total

    agreement = sum(1 for frame in timeframes.values() if frame["direction"] == ("UP" if dominant == "UP" else "DOWN" if dominant == "DOWN" else "NEUTRAL"))
    confidence = 0.0
    if dominant != "NEUTRAL":
        confidence = 35.0 + edge * 45.0
        accuracies = [v["model_accuracy"] for v in timeframes.values() if v["model_accuracy"] > 0]
        if accuracies:
            confidence = confidence * 0.70 + float(np.mean(accuracies)) * 100 * 0.30
        confidence = min(92.0, confidence)

    signal = "WAIT"
    if quality["score"] >= 75 and agreement >= 2 and confidence >= 68:
        signal = "BUY_CALL" if dominant == "UP" else "BUY_PUT" if dominant == "DOWN" else "WAIT"

    if quality["issues"]:
        reasons = quality["issues"] + reasons

    return {
        "signal": signal,
        "direction": dominant,
        "confidence": round(confidence, 1),
        "agreement_count": agreement,
        "data_quality": quality,
        "timeframes": timeframes,
        "reasons": reasons[:10],
        "timestamp": datetime.now(),
    }


def rank_live_option_chain(chain: pd.DataFrame, spot: float, strike_interval: float, direction: str) -> Dict:
    """Rank liquid ATM/near-ATM contracts by spread, OI and expected delta band."""
    if chain is None or chain.empty:
        return {"status": "UNAVAILABLE", "contracts": pd.DataFrame()}

    required = {"Strike", "Option", "Bid", "Ask", "OpenInterest", "Volume"}
    if not required.issubset(chain.columns):
        return {"status": "INVALID_CHAIN", "contracts": pd.DataFrame()}

    option_type = "CE" if direction == "UP" else "PE" if direction == "DOWN" else None
    if option_type is None:
        return {"status": "WAIT", "contracts": pd.DataFrame()}

    candidates = chain[chain["Option"] == option_type].copy()
    candidates["mid"] = (candidates["Bid"] + candidates["Ask"]) / 2
    candidates["spread_pct"] = np.where(candidates["mid"] > 0, (candidates["Ask"] - candidates["Bid"]) / candidates["mid"] * 100, 999)
    candidates = candidates[
        (candidates["Ask"] > candidates["Bid"])
        & (candidates["Bid"] > 0)
        & (candidates["spread_pct"] <= 8)
    ].copy()

    if candidates.empty:
        return {"status": "NO_LIQUID_CONTRACT", "contracts": pd.DataFrame()}

    atm = round(spot / strike_interval) * strike_interval
    candidates["atm_distance"] = (candidates["Strike"] - atm).abs()
    candidates["oi_score"] = candidates["OpenInterest"].clip(lower=0)
    candidates["volume_score"] = candidates["Volume"].clip(lower=0)
    candidates["score"] = (
        45 * candidates["volume_score"].rank(pct=True)
        + 35 * candidates["oi_score"].rank(pct=True)
        + 20 * (1 - candidates["atm_distance"].rank(pct=True))
        - candidates["spread_pct"].clip(upper=8)
    )
    candidates = candidates.sort_values(["score", "atm_distance"], ascending=[False, True])

    return {"status": "AVAILABLE", "contracts": candidates.head(8)}
