"""Professional-grade decision support for Indian index options.

This module combines multi-timeframe trend, momentum, volatility, liquidity and
walk-forward model evidence. It intentionally returns WAIT when data quality or
confirmation is insufficient. It never represents any signal as guaranteed.
"""

from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Dict, List, Optional

import joblib
import numpy as np
import os
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier

try:
    from .candlestick_patterns import detect_candlestick_patterns
except Exception:
    detect_candlestick_patterns = None

MODEL_FEATURE_VERSION = 2
MIN_MODEL_ACCURACY_EDGE = 0.01
MIN_MODEL_BRIER_GAIN = 0.005
MODEL_FEATURES = [
    "RET1", "RET2", "RET5", "RET10", "RSI", "MACD_PCT", "MACD_SIGNAL_PCT",
    "VOL_Z", "BODY", "RANGE_PCT", "UPPER_WICK_PCT", "LOWER_WICK_PCT",
    "CLOSE_LOCATION", "EMA_SPREAD", "SMA20_SPREAD", "ATR_PCT",
]


def directional_model_factories():
    """Moderate tree models that retain the observed class probabilities."""
    return [
        RandomForestClassifier(n_estimators=160, max_depth=7, min_samples_leaf=12,
                               max_features=0.8, random_state=42, n_jobs=1),
        HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
                                       min_samples_leaf=15, l2_regularization=2.0,
                                       early_stopping=False, random_state=42),
        GradientBoostingClassifier(n_estimators=120, learning_rate=0.03, max_depth=2,
                                   min_samples_leaf=10, subsample=0.8, random_state=42),
    ]


def _safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def _latest_candle_is_forming(frame: pd.DataFrame, timeframe: str) -> bool:
    """Identify an active bar so candlestick patterns use only completed candles."""
    if frame is None or frame.empty:
        return False
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    last = pd.Timestamp(frame.index[-1])
    last = last.tz_localize("Asia/Kolkata") if last.tzinfo is None else last.tz_convert("Asia/Kolkata")
    if timeframe == "daily":
        return last.date() == now.date() and now.hour * 60 + now.minute < 15 * 60 + 30
    minutes = {"15m": 15, "1h": 60}.get(timeframe)
    return bool(minutes and last + pd.Timedelta(minutes=minutes) > now)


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
    data["MACD_PCT"] = data["MACD"] / close.replace(0, np.nan)
    data["MACD_SIGNAL_PCT"] = data["MACD_SIGNAL"] / close.replace(0, np.nan)

    previous_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
    data["ATR"] = tr.rolling(14).mean()
    data["RET1"] = close.pct_change()
    data["RET2"] = close.pct_change(2)
    data["RET5"] = close.pct_change(5)
    data["RET10"] = close.pct_change(10)
    data["VOL_Z"] = ((volume - volume.rolling(20).mean()) / volume.rolling(20).std().replace(0, np.nan)).fillna(0)
    data["BODY"] = (close - pd.to_numeric(data["Open"], errors="coerce")) / close.replace(0, np.nan)
    candle_range = (high - low).replace(0, np.nan)
    data["RANGE_PCT"] = candle_range / close.replace(0, np.nan)
    data["UPPER_WICK_PCT"] = (high - pd.concat([data["Open"], close], axis=1).max(axis=1)) / close.replace(0, np.nan)
    data["LOWER_WICK_PCT"] = (pd.concat([data["Open"], close], axis=1).min(axis=1) - low) / close.replace(0, np.nan)
    data["CLOSE_LOCATION"] = (close - low) / candle_range
    data["EMA_SPREAD"] = (data["EMA9"] - data["EMA21"]) / close.replace(0, np.nan)
    data["SMA20_SPREAD"] = (close - data["SMA20"]) / close.replace(0, np.nan)
    data["ATR_PCT"] = data["ATR"] / close.replace(0, np.nan)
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


def recent_market_sessions(frame: pd.DataFrame, session_count: int = 30) -> pd.DataFrame:
    """Keep model fitting and walk-forward validation inside the latest market sessions."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    data = frame.sort_index().copy()
    try:
        index = pd.DatetimeIndex(data.index)
        local_index = index.tz_localize("Asia/Kolkata") if index.tz is None else index.tz_convert("Asia/Kolkata")
        session_dates = list(dict.fromkeys(local_index.date))[-session_count:]
        return data.loc[pd.Index(local_index.date).isin(session_dates)]
    except Exception:
        return pd.DataFrame()


def walk_forward_directional_score(frame: pd.DataFrame, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> Dict:
    """Use recent completed bars for a live walk-forward check and next-bar direction score."""
    features = MODEL_FEATURES
    if timeframe and _latest_candle_is_forming(frame, timeframe):
        frame = frame.iloc[:-1]
    frame = enrich_ohlcv(recent_market_sessions(frame, 30))
    if len(frame) < 180:
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "INSUFFICIENT_HISTORY"}

    data = frame.copy()
    close = pd.to_numeric(data["Close"], errors="coerce")
    next_close = close.shift(-1)
    data["target"] = np.where(next_close.notna(), (next_close > close).astype(float), np.nan)

    valid = data[features + ["target"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 140 or valid["target"].nunique() < 2:
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "NO_DIRECTIONAL_VARIATION"}

    latest = frame[features].iloc[-1:].replace([np.inf, -np.inf], np.nan)
    if latest.isna().any(axis=1).iloc[0]:
        latest = latest.fillna(valid[features].median())

    fold_scores = []
    fold_baseline_scores = []
    fold_briers = []
    fold_brier_baselines = []
    for fold_edge in (0.70, 0.80, 0.90):
        split = int(len(valid) * fold_edge)
        train = valid.iloc[:split]
        test = valid.iloc[split:]
        if len(train) < 80 or len(test) < 12:
            continue
        train_up_rate = float(train["target"].mean())
        model_probabilities = []
        for model in directional_model_factories():
            try:
                model.fit(train[features], train["target"])
                probabilities = model.predict_proba(test[features])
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
        prior_probability = np.full(len(test), train_up_rate)
        momentum_probability = np.where(test["RET1"].to_numpy() >= 0, 0.60, 0.40)
        majority_prediction = int(train_up_rate >= 0.5)
        momentum_prediction = (momentum_probability >= 0.5).astype(int)
        fold_baseline_scores.append(max(float(np.mean(test_labels == majority_prediction)),
                                        float(np.mean(test_labels == momentum_prediction))))
        fold_brier_baselines.append(min(float(np.mean((prior_probability - test_labels) ** 2)),
                                        float(np.mean((momentum_probability - test_labels) ** 2))))

    probability_values = []
    for model in directional_model_factories():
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

    artifact_is_recent = False
    if trained_artifact and trained_artifact.get("training_end"):
        try:
            trained_end = pd.Timestamp(trained_artifact["training_end"])
            current_end = pd.Timestamp(frame.index[-1])
            trained_end = trained_end.tz_localize("Asia/Kolkata") if trained_end.tzinfo is None else trained_end.tz_convert("Asia/Kolkata")
            current_end = current_end.tz_localize("Asia/Kolkata") if current_end.tzinfo is None else current_end.tz_convert("Asia/Kolkata")
            artifact_is_recent = 0 <= (current_end.date() - trained_end.date()).days <= 3
        except Exception:
            artifact_is_recent = False

    if (trained_artifact and trained_artifact.get("model_feature_version") == MODEL_FEATURE_VERSION
            and trained_artifact.get("training_scope") == "all_available"
            and trained_artifact.get("training_sessions", 0) >= 30
            and trained_artifact.get("accuracy", 0) - trained_artifact.get("baseline_accuracy", 1) >= MIN_MODEL_ACCURACY_EDGE
            and trained_artifact.get("baseline_brier", 0) - trained_artifact.get("brier", 1) >= MIN_MODEL_BRIER_GAIN
            and trained_artifact.get("validation_status") == "VALIDATED" and artifact_is_recent):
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

    accuracy = float(np.mean(fold_scores)) if fold_scores else 0.0
    baseline_accuracy = float(np.mean(fold_baseline_scores)) if fold_baseline_scores else 1.0
    brier_score = float(np.mean(fold_briers)) if fold_briers else 1.0
    baseline_brier = float(np.mean(fold_brier_baselines)) if fold_brier_baselines else 0.0
    if (not fold_scores or accuracy - baseline_accuracy < MIN_MODEL_ACCURACY_EDGE
            or baseline_brier - brier_score < MIN_MODEL_BRIER_GAIN):
        return {"probability_up": 0.5, "accuracy": 0.0, "status": "NO_VALIDATED_EDGE"}

    return {
        "probability_up": float(np.mean(probability_values)),
        "accuracy": accuracy,
        "status": "SUCCESS",
    }


def get_market_intelligence(frames: Dict[str, pd.DataFrame], spot: float, quote_timestamp: Optional[datetime] = None,
                           symbol: Optional[str] = None, news_context: Optional[Dict] = None) -> Dict:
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
        if model["status"] in {"SUCCESS", "SUCCESS_PRETRAINED"}:
            if probability_up >= 0.56:
                weighted_up += weight * 0.50
            elif probability_up <= 0.44:
                weighted_down += weight * 0.50

        if detect_candlestick_patterns:
            try:
                pattern_frame = enriched.iloc[:-1] if _latest_candle_is_forming(enriched, name) else enriched
                pattern = detect_candlestick_patterns(pattern_frame.tail(200), close_col="Close")
                pattern["candle_status"] = "forming candle excluded" if len(pattern_frame) < len(enriched) else "latest completed candle"
                pattern_signal = pattern.get("signal", "WAIT")
                pattern_confidence = _safe_float(pattern.get("confidence"), 0.0)
                if pattern_confidence >= 70 and pattern_signal == "BUY_CALL":
                    weighted_up += weight * 0.20
                    reasons.append(f"{name}: {pattern.get('current_pattern', 'candlestick')} bullish pattern ({pattern_confidence}/100 heuristic strength)")
                elif pattern_confidence >= 70 and pattern_signal == "BUY_PUT":
                    weighted_down += weight * 0.20
                    reasons.append(f"{name}: {pattern.get('current_pattern', 'candlestick')} bearish pattern ({pattern_confidence}/100 heuristic strength)")
                pattern_name = str(pattern.get("current_pattern") or "NONE")
                pattern_details = pattern
            except Exception:
                pattern_name = "UNAVAILABLE"
                pattern_details = {"signal": "WAIT", "confidence": 0, "patterns": []}
        else:
            pattern_name = "UNAVAILABLE"
            pattern_details = {"signal": "WAIT", "confidence": 0, "patterns": []}

        timeframes[name] = {
            "direction": direction,
            "rsi": rsi,
            "probability_up": probability_up,
            "model_accuracy": model["accuracy"],
            "model_status": model["status"],
            "close": close,
            "as_of": str(enriched.index[-1]),
            "candlestick": pattern_name,
            "candlestick_details": pattern_details,
        }

    news_learning = (news_context or {}).get("learning") or {}
    if news_learning.get("status") == "READY" and news_learning.get("probability_up") is not None:
        news_probability = _safe_float(news_learning.get("probability_up"), 0.5)
        if news_probability >= 0.56:
            weighted_up += 0.15
            reasons.append("News-aware 15-minute model: validated bullish context")
        elif news_probability <= 0.44:
            weighted_down += 0.15
            reasons.append("News-aware 15-minute model: validated bearish context")

    total = weighted_up + weighted_down
    if total <= 0:
        dominant = "NEUTRAL"
        edge = 0.0
    else:
        dominant = "UP" if weighted_up > weighted_down else "DOWN" if weighted_down > weighted_up else "NEUTRAL"
        edge = abs(weighted_up - weighted_down) / total

    agreement = sum(1 for frame in timeframes.values() if frame["direction"] == ("UP" if dominant == "UP" else "DOWN" if dominant == "DOWN" else "NEUTRAL"))
    validated_models = [
        frame for frame in timeframes.values()
        if frame["model_status"] in {"SUCCESS", "SUCCESS_PRETRAINED"}
    ]
    if news_learning.get("status") == "READY":
        validated_models.append({"probability_up": _safe_float(news_learning.get("probability_up"), 0.5),
                                 "model_accuracy": _safe_float(news_learning.get("holdout_accuracy"), 0.0)})
    model_confirms_direction = any(
        (dominant == "UP" and frame["probability_up"] >= 0.56)
        or (dominant == "DOWN" and frame["probability_up"] <= 0.44)
        for frame in validated_models
    )
    confidence = 0.0
    if dominant != "NEUTRAL":
        confidence = 35.0 + edge * 45.0
        accuracies = [v["model_accuracy"] for v in timeframes.values() if v["model_accuracy"] > 0]
        if news_learning.get("status") == "READY" and _safe_float(news_learning.get("holdout_accuracy")) > 0:
            accuracies.append(_safe_float(news_learning.get("holdout_accuracy")))
        if accuracies:
            confidence = confidence * 0.70 + float(np.mean(accuracies)) * 100 * 0.30
        confidence = min(92.0, confidence)

    signal = "WAIT"
    if quality["score"] >= 75 and agreement >= 2 and confidence >= 68 and model_confirms_direction:
        signal = "BUY_CALL" if dominant == "UP" else "BUY_PUT" if dominant == "DOWN" else "WAIT"
    elif quality["score"] >= 75 and agreement >= 2 and not model_confirms_direction:
        reasons.append("WAIT: no currently validated index model confirms the candle direction")

    if quality["issues"]:
        reasons = quality["issues"] + reasons

    return {
        "signal": signal,
        "direction": dominant,
        "confidence": round(confidence, 1),
        "agreement_count": agreement,
        "validated_model_count": len(validated_models),
        "data_quality": quality,
        "timeframes": timeframes,
        "reasons": reasons[:10],
        "timestamp": datetime.now(),
        "news_context": news_context or {"status": "UNAVAILABLE", "headline_count": 0},
    }


def rank_live_option_chain(chain: pd.DataFrame, spot: float, strike_interval: float, direction: str) -> Dict:
    """Rank liquid ATM/near-ATM contracts from a fresh live Upstox chain."""
    if chain is None or chain.empty:
        return {"status": "UNAVAILABLE", "contracts": pd.DataFrame()}

    required = {"Strike", "Option", "Bid", "Ask", "OpenInterest", "Volume"}
    if not required.issubset(chain.columns):
        return {"status": "INVALID_CHAIN", "contracts": pd.DataFrame()}

    option_type = "CE" if direction == "UP" else "PE" if direction == "DOWN" else None
    if option_type is None:
        return {"status": "WAIT", "contracts": pd.DataFrame()}

    candidates = chain[chain["Option"] == option_type].copy()
    numeric_columns = ["Strike", "Bid", "Ask", "OpenInterest", "Volume"]
    for column in numeric_columns:
        candidates[column] = pd.to_numeric(candidates[column], errors="coerce")
    candidates = candidates.dropna(subset=numeric_columns)

    candidates["mid"] = (candidates["Bid"] + candidates["Ask"])/2
    candidates["spread_pct"] = np.where(candidates["mid"] > 0, (candidates["Ask"] - candidates["Bid"])/candidates["mid"]*100, 999)
    candidates = candidates[
        (candidates["Ask"] > candidates["Bid"])
        & (candidates["Bid"] > 0)
        & (candidates["Ask"] > 0)
        & (candidates["spread_pct"] <= 5.0)
        & (candidates["OpenInterest"] >= 100)
        & (candidates["Strike"] > 0)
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
        - candidates["spread_pct"].clip(upper=5)
    )
    candidates = candidates.sort_values(["score", "atm_distance"], ascending=[False, True])

    return {"status": "AVAILABLE", "contracts": candidates.head(8)}
