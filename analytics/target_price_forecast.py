"""Short-interval target price forecasts for commodity dashboards."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple
from datetime import datetime, time, timedelta
import pytz

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from analytics.candlestick_patterns import (
    calculate_support_resistance,
    detect_candlestick_patterns,
)
from analytics.volume_detector import (
    detect_open_interest_anomaly,
    detect_volume_anomaly,
)


# Market hours configuration (IST timezone)
MARKET_HOURS = {
    "MCX": {  # MCX commodities (Gold, Silver, Natural Gas, Crude, Copper, Zinc, Lead)
        "market_name": "MCX India",
        "start": time(10, 0),  # 10:00 AM
        "end": time(23, 30),   # 11:30 PM
        "timezone": "Asia/Kolkata",
    },
    "NSE": {  # NSE indices (NIFTY, SENSEX, BANKNIFTY)
        "market_name": "NSE India",
        "start": time(9, 15),  # 9:15 AM
        "end": time(15, 30),   # 3:30 PM
        "timezone": "Asia/Kolkata",
    },
    "GLOBAL": {  # Global futures (24/7 markets)
        "market_name": "24/7 Global",
        "start": time(0, 0),   # 24/7
        "end": time(23, 59),
        "timezone": "UTC",
    }
}

FORECAST_INTERVALS: List[Tuple[str, int]] = [
    ("15 mins", 15),
    ("30 mins", 30),
    ("45 mins", 45),
    ("1 hr", 60),
    ("2 hr", 120),
    ("3 hr", 180),
    ("4 hr", 240),
    ("5 hr", 300),
]


def _get_market_hours(asset_key: str) -> Dict:
    """Get market hours for an asset."""
    if asset_key.startswith("MCX"):
        return MARKET_HOURS["MCX"]
    elif asset_key in ["NIFTY", "SENSEX", "BANKNIFTY"]:
        return MARKET_HOURS["NSE"]
    else:
        return MARKET_HOURS["GLOBAL"]


def _generate_market_intervals(asset_key: str, today: Optional[datetime] = None) -> List[Tuple[datetime, datetime]]:
    """Generate 15-minute intervals for today's market hours."""
    if today is None:
        today = datetime.now(pytz.timezone("Asia/Kolkata"))
    
    market_hours = _get_market_hours(asset_key)
    tz = pytz.timezone(market_hours["timezone"])
    today = today.astimezone(tz)
    
    market_start = today.replace(
        hour=market_hours["start"].hour,
        minute=market_hours["start"].minute,
        second=0,
        microsecond=0
    )
    market_end = today.replace(
        hour=market_hours["end"].hour,
        minute=market_hours["end"].minute,
        second=0,
        microsecond=0
    )
    
    intervals = []
    current = market_start
    while current < market_end:
        next_15min = current + timedelta(minutes=15)
        if next_15min <= market_end:
            intervals.append((current, next_15min))
        current = next_15min
    
    return intervals


def _format_market_interval(start_time: datetime, end_time: datetime) -> str:
    """Format a market interval as a readable string."""
    return f"{start_time.strftime('%H:%M')} - {end_time.strftime('%H:%M')}"


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _latest(series: pd.Series, default: float = 0.0) -> float:
    if series is None or len(series) == 0:
        return default
    return _safe_float(series.iloc[-1], default)


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _pattern_bias(pattern_signal: str, confidence: float) -> float:
    strength = _clip(confidence / 100.0, 0.0, 1.0)
    if pattern_signal == "BUY_CALL":
        return 0.0009 * strength
    if pattern_signal == "BUY_PUT":
        return -0.0009 * strength
    return 0.0


def _technical_bias(data: pd.DataFrame, close_col: str) -> float:
    close = _latest(data[close_col])
    if close <= 0:
        return 0.0

    sma_10 = _latest(data.get("SMA_10", pd.Series(dtype=float)), close)
    sma_20 = _latest(data.get("SMA_20", pd.Series(dtype=float)), close)
    rsi = _latest(data.get("RSI_14", pd.Series(dtype=float)), 50.0)
    macd = _latest(data.get("MACD", pd.Series(dtype=float)), 0.0)
    macd_signal = _latest(data.get("MACD_Signal", pd.Series(dtype=float)), 0.0)

    trend_bias = _clip((sma_10 - sma_20) / close, -0.0012, 0.0012)
    rsi_bias = _clip((50.0 - rsi) / 50.0, -1.0, 1.0) * 0.00035
    macd_bias = _clip((macd - macd_signal) / close, -0.0006, 0.0006)
    return trend_bias + rsi_bias + macd_bias


def _momentum_bias(data: pd.DataFrame, close_col: str) -> float:
    close = data[close_col].dropna()
    if len(close) < 3:
        return 0.0

    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if returns.empty:
        return 0.0

    fast = returns.tail(3).mean()
    medium = returns.tail(min(12, len(returns))).mean()
    return _clip((fast * 0.65) + (medium * 0.35), -0.003, 0.003)


def _sentiment_bias(sentiment_data: Optional[Dict]) -> float:
    if not sentiment_data:
        return 0.0
    sentiment = _safe_float(sentiment_data.get("overall_sentiment"), 0.0)
    confidence = _clip(_safe_float(sentiment_data.get("confidence"), 0.0) / 100.0, 0.0, 1.0)
    return _clip(sentiment, -1.0, 1.0) * confidence * 0.0008


def _open_interest_bias(data: pd.DataFrame) -> Tuple[float, Dict]:
    oi_col = next(
        (col for col in ["Open Interest", "OpenInterest", "OI", "open_interest"] if col in data.columns),
        None,
    )
    if not oi_col:
        return 0.0, {
            "oi_trend": "UNAVAILABLE",
            "oi_change_pct": 0.0,
            "oi_momentum": 0.0,
        }

    oi_result = detect_open_interest_anomaly(data[oi_col].dropna())
    oi_momentum = _safe_float(oi_result.get("oi_momentum"), 0.0)
    return _clip(oi_momentum / 100.0, -1.0, 1.0) * 0.0005, oi_result


def _support_resistance_bias(support_resistance: Dict, close_price: float) -> float:
    if close_price <= 0 or not support_resistance:
        return 0.0

    support = _safe_float(support_resistance.get("support"), close_price)
    resistance = _safe_float(support_resistance.get("resistance"), close_price)
    if support <= 0 or resistance <= 0 or support >= resistance:
        return 0.0

    if close_price < support:
        return 0.00125
    if close_price > resistance:
        return -0.00125

    midpoint = (support + resistance) / 2.0
    return _clip((midpoint - close_price) / close_price * 0.002, -0.0015, 0.0015)


def _feature_frame(data: pd.DataFrame, close_col: str) -> pd.DataFrame:
    close = data[close_col].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    open_price = data["Open"].astype(float)
    volume = data["Volume"].astype(float) if "Volume" in data.columns else pd.Series(0.0, index=data.index)

    features = pd.DataFrame(index=data.index)
    features["return_1"] = close.pct_change()
    features["return_3"] = close.pct_change(3)
    features["return_6"] = close.pct_change(6)
    features["return_12"] = close.pct_change(12)
    features["range_pct"] = (high - low) / close.replace(0, np.nan)
    features["body_pct"] = (close - open_price) / close.replace(0, np.nan)
    features["upper_wick_pct"] = (high - np.maximum(open_price, close)) / close.replace(0, np.nan)
    features["lower_wick_pct"] = (np.minimum(open_price, close) - low) / close.replace(0, np.nan)
    features["open_close_gap"] = (open_price - close) / close.replace(0, np.nan)
    features["range_volatility"] = features["range_pct"].rolling(4).std().fillna(0)
    features["volume_volatility"] = volume.pct_change().rolling(4).std().fillna(0)
    features["hour_of_day"] = data.index.hour / 23.0
    features["minute_of_hour"] = data.index.minute / 59.0
    features["day_of_week"] = data.index.dayofweek / 6.0
    features["sma_10_gap"] = (close - data.get("SMA_10", close.rolling(10).mean())) / close.replace(0, np.nan)
    features["sma_20_gap"] = (close - data.get("SMA_20", close.rolling(20).mean())) / close.replace(0, np.nan)
    features["sma_spread"] = (
        data.get("SMA_10", close.rolling(10).mean()) -
        data.get("SMA_20", close.rolling(20).mean())
    ) / close.replace(0, np.nan)
    features["rsi"] = data.get("RSI_14", pd.Series(50.0, index=data.index))
    features["macd_spread"] = (
        data.get("MACD", pd.Series(0.0, index=data.index)) -
        data.get("MACD_Signal", pd.Series(0.0, index=data.index))
    )
    features["atr_pct"] = data.get("ATR", high - low) / close.replace(0, np.nan)
    features["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    features["volume_trend"] = data.get("Volume_Trend", pd.Series(0.0, index=data.index))
    return features.replace([np.inf, -np.inf], np.nan)


def _ai_forecast_interval(
    clean: pd.DataFrame,
    close_col: str,
    horizon_steps: int,
    fallback_price: float,
) -> Dict:
    """Predict a horizon price using a local multi-model regression ensemble."""
    try:
        features = _feature_frame(clean, close_col)
        close = clean[close_col].astype(float)
        target_return = close.shift(-horizon_steps) / close - 1.0

        train_x = features.iloc[:-horizon_steps].copy()
        train_y = target_return.iloc[:-horizon_steps].copy()
        valid_mask = train_x.notna().all(axis=1) & train_y.notna()
        train_x = train_x[valid_mask]
        train_y = train_y[valid_mask]

        if len(train_x) < 45:
            return {
                "status": "FALLBACK",
                "price": fallback_price,
                "confidence": 20.0,
                "model": "insufficient candle history",
            }

        split = max(30, int(len(train_x) * 0.8))
        x_train = train_x.iloc[:split]
        y_train = train_y.iloc[:split]
        x_valid = train_x.iloc[split:]
        y_valid = train_y.iloc[split:]

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_valid_scaled = scaler.transform(x_valid) if len(x_valid) else x_train_scaled
        latest = features.iloc[[-1]].fillna(train_x.median())
        latest_scaled = scaler.transform(latest)

        models = [
            RandomForestRegressor(n_estimators=220, max_depth=10, min_samples_leaf=3, random_state=42),
            ExtraTreesRegressor(n_estimators=220, max_depth=10, min_samples_leaf=3, random_state=42),
            GradientBoostingRegressor(n_estimators=180, learning_rate=0.04, max_depth=4, random_state=42),
            Ridge(alpha=1.0),
            ElasticNet(alpha=0.0005, l1_ratio=0.25, random_state=42),
        ]

        preds = []
        weights = []
        scores = []
        for model in models:
            model.fit(x_train_scaled, y_train)
            model_pred = float(model.predict(latest_scaled)[0])
            preds.append(model_pred)
            if len(x_valid):
                valid_pred = model.predict(x_valid_scaled)
                mae = float(np.mean(np.abs(valid_pred - y_valid.values)))
                baseline = float(np.mean(np.abs(y_valid.values))) or 1e-9
                score = _clip(1.0 - (mae / baseline), 0.0, 1.0)
                weights.append(score + 0.05)
                scores.append(score)
            else:
                weights.append(0.5)

        pred_return = float(
            np.average(preds, weights=weights) if sum(weights) > 0 else np.median(preds)
        )
        pred_return = _clip(pred_return, -0.28, 0.28)
        dispersion = float(np.std(preds))
        validation_score = float(np.mean(scores)) if scores else 0.45
        confidence = _clip(
            (validation_score * 70.0) + max(0.0, 30.0 - dispersion * 1500.0),
            5.0,
            100.0,
        )
        price = float(fallback_price * (1.0 + pred_return))
        if price <= 0:
            price = float(max(fallback_price * 0.25, 0.01))

        return {
            "status": "SUCCESS",
            "price": price,
            "predicted_return": pred_return,
            "confidence": confidence,
            "validation_score": validation_score,
            "dispersion": dispersion,
            "model": "RF + ExtraTrees + GradientBoosting + Ridge + ElasticNet",
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "price": fallback_price,
            "confidence": 5.0,
            "model": str(exc),
        }


def _backtest_interval(
    clean: pd.DataFrame,
    close_col: str,
    horizon_steps: int,
    min_history: int = 45,
) -> Optional[Dict]:
    """Validate the model's recent completed forecast for a single horizon."""
    if len(clean) < horizon_steps + min_history + 1:
        return None

    features = _feature_frame(clean, close_col)
    close = clean[close_col].astype(float)
    target_return = close.shift(-horizon_steps) / close - 1.0
    backtest_pos = len(features) - horizon_steps - 1
    if backtest_pos < min_history or backtest_pos < 0:
        return None

    train_x = features.iloc[:backtest_pos].copy()
    train_y = target_return.iloc[:backtest_pos].copy()
    valid_mask = train_x.notna().all(axis=1) & train_y.notna()
    train_x = train_x[valid_mask]
    train_y = train_y[valid_mask]
    if len(train_x) < min_history:
        return None

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(train_x)
    latest = features.iloc[[backtest_pos]].fillna(train_x.median())
    latest_scaled = scaler.transform(latest)

    model = RandomForestRegressor(
        n_estimators=160,
        max_depth=8,
        min_samples_leaf=4,
        random_state=42,
    )
    model.fit(x_train_scaled, train_y)

    pred_return = float(model.predict(latest_scaled)[0])
    actual_return = _safe_float(target_return.iloc[backtest_pos])
    direction_correct = (
        (pred_return >= 0 and actual_return >= 0) or
        (pred_return < 0 and actual_return < 0)
    )

    return {
        "predicted_return": pred_return,
        "actual_return": actual_return,
        "error": actual_return - pred_return,
        "abs_error": abs(actual_return - pred_return),
        "direction_correct": direction_correct,
    }


def _evaluate_completed_forecast(
    clean: pd.DataFrame,
    close_col: str,
    horizon_steps: int,
) -> Optional[Dict]:
    """Evaluate the most recent completed forecast horizon using live-history data."""
    if len(clean) < horizon_steps + 10:
        return None

    backtest_pos = len(clean) - horizon_steps - 1
    if backtest_pos < 0:
        return None

    forecast_history = clean.iloc[: backtest_pos + 1].copy()
    if forecast_history.empty or len(forecast_history) < 30:
        return None

    forecast_time = forecast_history.index[-1] if hasattr(forecast_history.index, '__len__') else None
    model_base_price = _latest(forecast_history[close_col])
    if model_base_price <= 0:
        return None

    ai_result = _ai_forecast_interval(
        forecast_history,
        close_col,
        horizon_steps,
        fallback_price=model_base_price,
    )

    predicted_price = _safe_float(ai_result.get("price"), model_base_price)
    actual_price = _safe_float(clean[close_col].iloc[backtest_pos + horizon_steps])
    if predicted_price > model_base_price:
        met = actual_price >= predicted_price
    elif predicted_price < model_base_price:
        met = actual_price <= predicted_price
    else:
        met = abs(actual_price - predicted_price) <= max(0.001, model_base_price * 0.002)

    return {
        "Forecasted At": forecast_time.strftime('%Y-%m-%d %H:%M:%S') if forecast_time is not None else "UNKNOWN",
        "Interval": f"{horizon_steps * 5} mins" if horizon_steps < 12 else f"{horizon_steps // 12} hr",
        "Forecast Price": float(predicted_price),
        "Actual Price": float(actual_price),
        "Model Base": float(model_base_price),
        "Target Met": met,
        "Forecast Change %": float((predicted_price - model_base_price) / model_base_price * 100.0),
        "Actual Change %": float((actual_price - model_base_price) / model_base_price * 100.0),
        "Model": ai_result.get("model", "AI ensemble"),
        "Confidence": float(ai_result.get("confidence", 0.0)),
    }


def build_target_price_forecast(
    data: pd.DataFrame,
    current_price: float,
    close_col: str = "Close",
    volume_col: Optional[str] = "Volume",
    sentiment_data: Optional[Dict] = None,
    intervals: Iterable[Tuple[str, int]] = FORECAST_INTERVALS,
    external_bias: float = 0.0,
) -> Dict:
    """
    Forecast target prices for fixed intraday intervals.

    The blend intentionally stays explainable: recent price momentum, candle-pattern
    direction, volume confirmation, available open interest, news sentiment, and
    support/resistance gravity are combined into short-horizon target prices.
    """
    try:
        if data is None or data.empty or close_col not in data.columns:
            return {
                "rows": [],
                "confidence": 0.0,
                "signal": "WAIT",
                "message": "No market data available",
            }

        clean = data.copy().dropna(subset=[close_col])
        if clean.empty:
            return {
                "rows": [],
                "confidence": 0.0,
                "signal": "WAIT",
                "message": "No close-price data available",
            }

        model_base_price = _latest(clean[close_col])
        current_price = _safe_float(current_price, model_base_price)
        if model_base_price > 0 and current_price > 0:
            model_base_price = current_price
        pattern = detect_candlestick_patterns(clean, close_col)
        support_resistance = calculate_support_resistance(clean, close_col)

        backtest_results = []
        for _, minutes in intervals:
            horizon_steps = max(1, round(minutes / 5))
            backtest = _backtest_interval(clean, close_col, horizon_steps)
            if backtest is not None:
                backtest_results.append(backtest)

        average_direction_accuracy = (
            float(np.mean([1.0 if item["direction_correct"] else 0.0 for item in backtest_results]))
            if backtest_results else 0.0
        )
        average_abs_error = (
            float(np.mean([item["abs_error"] for item in backtest_results]))
            if backtest_results else 0.0
        )
        bias_adjustment = (
            float(np.mean([item["error"] for item in backtest_results])) * 0.35
            if backtest_results else 0.0
        )
        bias_adjustment = _clip(bias_adjustment, -0.08, 0.08)

        support_bias = _support_resistance_bias(support_resistance, model_base_price)

        if volume_col and volume_col in clean.columns:
            volume = detect_volume_anomaly(clean[volume_col].fillna(0), window=20)
        else:
            volume = {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "anomaly_type": "UNAVAILABLE",
                "volume_trend": "UNAVAILABLE",
            }

        oi_bias, oi_result = _open_interest_bias(clean)
        momentum = _momentum_bias(clean, close_col)
        pattern_component = _pattern_bias(
            pattern.get("signal", "HOLD"),
            _safe_float(pattern.get("confidence"), 0.0),
        )
        technical = _technical_bias(clean, close_col)
        sentiment = _sentiment_bias(sentiment_data)

        volume_score = _safe_float(volume.get("anomaly_score"), 0.0)
        base_drift = momentum + pattern_component + technical + sentiment + oi_bias
        fallback_confidence_seed = (
            _safe_float(pattern.get("confidence"), 0.0) * 0.30
            + min(volume_score, 100.0) * 0.15
            + (_safe_float(sentiment_data.get("confidence"), 0.0) * 0.10 if sentiment_data else 0.0)
        )

        rows = []
        confidences = []
        for label, minutes in intervals:
            horizon_steps = max(1, round(minutes / 5))
            fallback_price = model_base_price * (1.0 + (base_drift + support_bias) * max(minutes / 15.0, 1.0))
            ai_result = _ai_forecast_interval(clean, close_col, horizon_steps, fallback_price)
            expected_price = _safe_float(ai_result.get("price"), fallback_price)
            expected_price = float(expected_price * (1.0 + bias_adjustment + float(external_bias)))
            if expected_price <= 0.0:
                expected_price = float(max(model_base_price * 0.25, 0.01))

            expected_change_pct = (
                ((expected_price - model_base_price) / model_base_price) * 100.0
                if model_base_price
                else 0.0
            )
            max_change_pct = min(0.25, 0.045 + 0.03 * (minutes / 15.0))
            expected_change_pct = _clip(expected_change_pct, -max_change_pct, max_change_pct)
            expected_price = float(model_base_price * (1.0 + expected_change_pct / 100.0))
            direction = "UP" if expected_change_pct > 0 else "DOWN" if expected_change_pct < 0 else "FLAT"
            interval_confidence = _safe_float(ai_result.get("confidence"), fallback_confidence_seed + 30.0)
            confidences.append(interval_confidence)

            rows.append(
                {
                    "Interval": label,
                    "Current Price": float(current_price),
                    "Model Base Price": float(model_base_price),
                    "Forecast Expected Price": float(expected_price),
                    "Expected Change %": float(expected_change_pct),
                    "Direction": direction if abs(expected_change_pct) >= 0.01 else "FLAT",
                    "Confidence %": float(interval_confidence),
                    "Model": ai_result.get("model", "AI ensemble"),
                }
            )

        confidence = _clip(
            float(np.mean(confidences)) if confidences else 0.0
            + (average_direction_accuracy * 18.0)
            + min(volume_score, 100.0) * 0.05
            + min(_safe_float(pattern.get("confidence", 0.0)), 100.0) * 0.08,
            5.0,
            100.0,
        )
        final_change = rows[-1]["Expected Change %"] if rows else 0.0
        if final_change > 0.05:
            signal = "BULLISH"
        elif final_change < -0.05:
            signal = "BEARISH"
        else:
            signal = "NEUTRAL"

        completed_outcomes = []
        for _, minutes in intervals:
            horizon_steps = max(1, round(minutes / 5))
            completed = _evaluate_completed_forecast(clean, close_col, horizon_steps)
            if completed is not None:
                completed_outcomes.append(completed)

        # Compute bias observed from most recent completed outcomes (if any)
        completed_bias_adjustment = 0.0
        if completed_outcomes:
            errs = []
            for o in completed_outcomes:
                try:
                    model_base = float(o.get("Model", o.get("Model Base", 0.0)))
                except Exception:
                    model_base = float(o.get("Model Base", 0.0)) if o.get("Model Base") is not None else 0.0
                denom = model_base if model_base > 0 else 1.0
                err = (float(o.get("Actual Price", 0.0)) - float(o.get("Forecast Price", 0.0))) / denom
                errs.append(err)
            if errs:
                completed_bias_adjustment = float(np.mean(errs))

        return {
            "rows": rows,
            "confidence": float(confidence),
            "signal": signal,
            "base_drift": float(base_drift),
            "model": "AI ensemble per interval",
            "pattern": pattern,
            "support_resistance": support_resistance,
            "volume": volume,
            "open_interest": oi_result,
            "sentiment": sentiment_data or {},
            "validation": {
                "average_direction_accuracy": float(average_direction_accuracy),
                "average_abs_error": float(average_abs_error),
                "bias_adjustment": float(bias_adjustment),
                "tested_intervals": len(backtest_results),
                "intervals": backtest_results,
            },
            "completed_outcomes": completed_outcomes,
            "completed_bias_adjustment": completed_bias_adjustment,
        }

    except Exception as exc:
        return {
            "rows": [],
            "confidence": 0.0,
            "signal": "WAIT",
            "message": str(exc),
        }


def build_live_15min_forecast(
    data: pd.DataFrame,
    current_price: float,
    asset_key: str = "NIFTY",
    close_col: str = "Close",
    volume_col: Optional[str] = "Volume",
    sentiment_data: Optional[Dict] = None,
    external_bias: float = 0.0,
) -> Dict:
    """
    Generate forecasts for every 15-minute interval during today's market hours.
    Includes validation of whether each 15-min forecast was met.
    
    Args:
        data: OHLCV data with 5-min candles
        current_price: Current live price
        asset_key: Asset identifier (MCX*, NIFTY, SENSEX, BANKNIFTY, etc.)
        close_col: Close column name
        volume_col: Volume column name
        sentiment_data: Optional news sentiment data
        external_bias: External bias adjustment
    
    Returns:
        Dict with 15-min interval forecasts and validation results
    """
    try:
        if data is None or data.empty or close_col not in data.columns:
            return {
                "rows": [],
                "confidence": 0.0,
                "signal": "WAIT",
                "message": "No market data available",
                "market_hours": _get_market_hours(asset_key),
                "intervals_generated": 0,
            }
        
        # Get market hours for this asset
        market_hours = _get_market_hours(asset_key)
        
        # Generate 15-min intervals for today's market hours
        intervals = _generate_market_intervals(asset_key)
        
        if not intervals:
            return {
                "rows": [],
                "confidence": 0.0,
                "signal": "WAIT",
                "message": "No market hours intervals generated for today",
                "market_hours": market_hours,
                "intervals_generated": 0,
            }
        
        # Build forecast using standard function as baseline
        clean = data.copy().dropna(subset=[close_col])
        if clean.empty:
            return {
                "rows": [],
                "confidence": 0.0,
                "signal": "WAIT",
                "message": "No clean close-price data available",
                "market_hours": market_hours,
                "intervals_generated": len(intervals),
            }
        
        model_base_price = _latest(clean[close_col])
        current_price = _safe_float(current_price, model_base_price)
        if model_base_price > 0 and current_price > 0:
            model_base_price = current_price
        
        pattern = detect_candlestick_patterns(clean, close_col)
        support_resistance = calculate_support_resistance(clean, close_col)
        
        # Use standard intervals for computing baseline confidence
        backtest_results = []
        for _, minutes in FORECAST_INTERVALS:
            horizon_steps = max(1, round(minutes / 5))
            backtest = _backtest_interval(clean, close_col, horizon_steps)
            if backtest is not None:
                backtest_results.append(backtest)
        
        average_direction_accuracy = (
            float(np.mean([1.0 if item["direction_correct"] else 0.0 for item in backtest_results]))
            if backtest_results else 0.0
        )
        
        momentum = _momentum_bias(clean, close_col)
        pattern_component = _pattern_bias(
            pattern.get("signal", "HOLD"),
            _safe_float(pattern.get("confidence"), 0.0),
        )
        technical = _technical_bias(clean, close_col)
        sentiment = _sentiment_bias(sentiment_data)
        
        support_bias = _support_resistance_bias(support_resistance, model_base_price)
        base_drift = momentum + pattern_component + technical + sentiment
        
        # Generate 15-min interval forecasts
        rows = []
        for start_time, end_time in intervals:
            time_label = _format_market_interval(start_time, end_time)
            minutes_ahead = 15  # Each interval is 15 minutes
            horizon_steps = 3  # 3 candles * 5 min = 15 min
            
            # Use 15-min as the forecast interval
            fallback_price = model_base_price * (1.0 + (base_drift + support_bias) * 1.0)
            ai_result = _ai_forecast_interval(clean, close_col, horizon_steps, fallback_price)
            expected_price = _safe_float(ai_result.get("price"), fallback_price)
            expected_price = float(expected_price * (1.0 + float(external_bias)))
            
            if expected_price <= 0.0:
                expected_price = float(max(model_base_price * 0.25, 0.01))
            
            expected_change_pct = (
                ((expected_price - model_base_price) / model_base_price) * 100.0
                if model_base_price else 0.0
            )
            expected_change_pct = _clip(expected_change_pct, -0.25, 0.25)
            expected_price = float(model_base_price * (1.0 + expected_change_pct / 100.0))
            
            direction = "UP" if expected_change_pct > 0.01 else "DOWN" if expected_change_pct < -0.01 else "FLAT"
            interval_confidence = _safe_float(ai_result.get("confidence"), 50.0 + average_direction_accuracy * 18.0)
            
            # Validation: check if forecast was met
            completed = _evaluate_completed_forecast(clean, close_col, horizon_steps)
            validation_met = False
            actual_price = model_base_price
            actual_change_pct = 0.0
            
            if completed is not None:
                actual_price = float(completed.get("Actual Price", model_base_price))
                actual_change_pct = float(completed.get("Actual Change %", 0.0))
                
                # Check if direction was correct
                predicted_up = direction == "UP"
                actual_up = actual_change_pct > 0.01
                validation_met = (predicted_up and actual_up) or (not predicted_up and not actual_up and direction != "FLAT")
            
            rows.append({
                "Time Window": time_label,
                "Start Time": start_time.isoformat(),
                "End Time": end_time.isoformat(),
                "Current Price": float(current_price),
                "Model Base Price": float(model_base_price),
                "Forecast Expected Price": float(expected_price),
                "Actual Price": float(actual_price),
                "Expected Change %": float(expected_change_pct),
                "Actual Change %": float(actual_change_pct),
                "Direction": direction,
                "Confidence %": float(interval_confidence),
                "Validation Met": validation_met,
                "Model": ai_result.get("model", "AI ensemble"),
            })
        
        # Calculate overall statistics
        validations_met = sum(1 for row in rows if row.get("Validation Met", False))
        validation_rate = (validations_met / len(rows) * 100.0) if rows else 0.0
        
        # Determine overall signal based on majority direction
        up_count = sum(1 for row in rows if row["Direction"] == "UP")
        down_count = sum(1 for row in rows if row["Direction"] == "DOWN")
        
        if up_count > down_count:
            signal = "BULLISH"
        elif down_count > up_count:
            signal = "BEARISH"
        else:
            signal = "NEUTRAL"
        
        confidence = _clip(
            float(average_direction_accuracy * 18.0)
            + validation_rate * 0.5,
            5.0,
            100.0
        )
        
        return {
            "rows": rows,
            "confidence": float(confidence),
            "signal": signal,
            "message": f"Generated {len(rows)} 15-min interval forecasts for today's market hours",
            "market_hours": market_hours,
            "intervals_generated": len(rows),
            "validation_rate": float(validation_rate),
            "validations_met": int(validations_met),
            "pattern": pattern,
            "support_resistance": support_resistance,
            "sentiment": sentiment_data or {},
        }
        
    except Exception as exc:
        return {
            "rows": [],
            "confidence": 0.0,
            "signal": "WAIT",
            "message": str(exc),
            "market_hours": _get_market_hours(asset_key),
            "intervals_generated": 0,
        }
