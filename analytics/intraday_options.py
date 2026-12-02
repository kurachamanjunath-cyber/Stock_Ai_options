"""Intraday options recommendations based on candlestick patterns and support/resistance."""
import pandas as pd
import numpy as np
from typing import Dict
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .candlestick_patterns import detect_candlestick_patterns, calculate_support_resistance
from .greeks import calculate_greeks
from .volume_detector import detect_volume_anomaly


def _nearest_strike(current_price: float, strike_interval: float) -> float:
    """Round to the nearest valid strike without allowing zero-priced strikes."""
    if current_price <= 0:
        return 0.0
    if strike_interval <= 0:
        return float(current_price)
    return float(max(strike_interval, round(current_price / strike_interval) * strike_interval))


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _realized_volatility(closes: np.ndarray) -> float:
    returns = pd.Series(closes).pct_change().dropna()
    if returns.empty:
        return 0.2
    annualized = float(returns.tail(60).std() * np.sqrt(252))
    return min(1.5, max(0.05, annualized))


def _build_ai_feature_frame(data: pd.DataFrame, close_col: str) -> pd.DataFrame:
    model_data = data.copy()
    close = model_data[close_col].astype(float)
    high = model_data["High"].astype(float)
    low = model_data["Low"].astype(float)
    open_price = model_data["Open"].astype(float)

    model_data["return_1"] = close.pct_change()
    model_data["return_3"] = close.pct_change(3)
    model_data["return_5"] = close.pct_change(5)
    model_data["return_10"] = close.pct_change(10)
    model_data["range_pct"] = (high - low) / close.replace(0, np.nan)
    model_data["body_pct"] = (close - open_price) / close.replace(0, np.nan)
    model_data["upper_wick_pct"] = (high - np.maximum(open_price, close)) / close.replace(0, np.nan)
    model_data["lower_wick_pct"] = (np.minimum(open_price, close) - low) / close.replace(0, np.nan)
    model_data["sma_10_gap"] = (close - model_data.get("SMA_10", close.rolling(10).mean())) / close.replace(0, np.nan)
    model_data["sma_20_gap"] = (close - model_data.get("SMA_20", close.rolling(20).mean())) / close.replace(0, np.nan)
    model_data["sma_spread"] = (
        model_data.get("SMA_10", close.rolling(10).mean()) -
        model_data.get("SMA_20", close.rolling(20).mean())
    ) / close.replace(0, np.nan)
    model_data["rsi"] = model_data.get("RSI_14", pd.Series(index=model_data.index, data=50.0))
    model_data["macd_spread"] = (
        model_data.get("MACD", pd.Series(index=model_data.index, data=0.0)) -
        model_data.get("MACD_Signal", pd.Series(index=model_data.index, data=0.0))
    )
    model_data["atr_pct"] = model_data.get("ATR", high - low) / close.replace(0, np.nan)
    model_data["volume_trend"] = model_data.get("Volume_Trend", pd.Series(index=model_data.index, data=0.0))

    feature_cols = [
        "return_1", "return_3", "return_5", "return_10", "range_pct", "body_pct",
        "upper_wick_pct", "lower_wick_pct", "sma_10_gap", "sma_20_gap", "sma_spread",
        "rsi", "macd_spread", "atr_pct", "volume_trend",
    ]
    return model_data[feature_cols].replace([np.inf, -np.inf], np.nan)


def _predict_intraday_direction_ai(data: pd.DataFrame, current_price: float, close_col: str) -> Dict:
    """Train a compact local ensemble and predict the next-candle direction."""
    try:
        if len(data) < 60:
            return {
                "status": "FALLBACK",
                "message": "Need at least 60 candles for AI direction model",
                "signal": "WAIT",
                "confidence": 0.0,
            }

        features = _build_ai_feature_frame(data, close_col)
        closes = data[close_col].astype(float)
        next_return = closes.shift(-1) / closes - 1.0
        threshold = max(0.0005, float(next_return.abs().rolling(30).median().iloc[-2] or 0.0005) * 0.35)
        target = (next_return > threshold).astype(int)

        train_frame = features.iloc[:-1].copy()
        train_target = target.iloc[:-1]
        valid_mask = train_frame.notna().all(axis=1) & train_target.notna()
        train_frame = train_frame[valid_mask]
        train_target = train_target[valid_mask]

        if len(train_frame) < 45 or train_target.nunique() < 2:
            return {
                "status": "FALLBACK",
                "message": "Not enough directional variation for AI model",
                "signal": "WAIT",
                "confidence": 0.0,
            }

        split = max(30, int(len(train_frame) * 0.8))
        X_train = train_frame.iloc[:split]
        y_train = train_target.iloc[:split]
        X_valid = train_frame.iloc[split:]
        y_valid = train_target.iloc[split:]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_valid_scaled = scaler.transform(X_valid) if len(X_valid) else X_train_scaled
        latest_features = features.iloc[[-1]].fillna(train_frame.median())
        latest_scaled = scaler.transform(latest_features)

        models = [
            RandomForestClassifier(n_estimators=160, max_depth=7, min_samples_leaf=3, random_state=42),
            GradientBoostingClassifier(n_estimators=120, learning_rate=0.045, max_depth=3, random_state=42),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ]

        probabilities = []
        accuracies = []
        for model in models:
            model.fit(X_train_scaled, y_train)
            probabilities.append(float(model.predict_proba(latest_scaled)[0][1]))
            if len(X_valid):
                accuracies.append(float((model.predict(X_valid_scaled) == y_valid.values).mean()))

        prob_up = float(np.mean(probabilities))
        validation_accuracy = float(np.mean(accuracies)) if accuracies else 0.5
        edge = abs(prob_up - 0.5) * 2.0
        confidence = min(95.0, max(35.0, (edge * 70.0) + (validation_accuracy * 30.0)))

        if prob_up >= 0.56:
            signal = "BUY_CALL"
            direction = "BULLISH"
        elif prob_up <= 0.44:
            signal = "BUY_PUT"
            direction = "BEARISH"
        else:
            signal = "WAIT"
            direction = "NEUTRAL"

        recent_atr_pct = _safe_float(features["atr_pct"].dropna().tail(20).mean(), 0.01)
        expected_move_pct = max(recent_atr_pct * (0.65 + edge), threshold)
        expected_price = (
            current_price * (1 + expected_move_pct)
            if signal == "BUY_CALL"
            else current_price * (1 - expected_move_pct)
            if signal == "BUY_PUT"
            else current_price
        )

        return {
            "status": "SUCCESS",
            "signal": signal,
            "direction": direction,
            "confidence": float(confidence),
            "probability_up": prob_up,
            "probability_down": 1.0 - prob_up,
            "validation_accuracy": validation_accuracy,
            "expected_move_pct": float(expected_move_pct * 100.0),
            "expected_price": float(expected_price),
            "model": "RF + GradientBoosting + LogisticRegression ensemble",
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "message": str(e),
            "signal": "WAIT",
            "confidence": 0.0,
        }


def _option_trade(
    option_type: str,
    strike: float,
    current_price: float,
    target_underlying: float,
    stop_underlying: float,
    confidence: float,
    pattern: str,
    priority: str,
    volatility: float,
    ai_result: Dict,
) -> Dict:
    greeks_now = calculate_greeks(
        current_price,
        strike,
        1 / 365,
        sigma=volatility,
        option_type=option_type.lower(),
    )
    greeks_target = calculate_greeks(
        target_underlying,
        strike,
        1 / 365,
        sigma=volatility,
        option_type=option_type.lower(),
    )
    greeks_stop = calculate_greeks(
        stop_underlying,
        strike,
        1 / 365,
        sigma=volatility,
        option_type=option_type.lower(),
    )

    entry = max(_safe_float(greeks_now.get("premium")), current_price * 0.005)
    target = max(_safe_float(greeks_target.get("premium")), entry * 1.35)
    stop = min(entry * 0.65, max(_safe_float(greeks_stop.get("premium")), entry * 0.35))
    risk = max(entry - stop, 1e-9)
    reward = max(target - entry, 0.0)

    return {
        "type": option_type.upper(),
        "strike": float(strike),
        "entry_price": float(entry),
        "target_price": float(target),
        "stop_loss": float(stop),
        "target_underlying": float(target_underlying),
        "stop_underlying": float(stop_underlying),
        "confidence": float(confidence),
        "pattern": pattern,
        "priority": priority,
        "risk_reward_ratio": float(reward / risk),
        "ai_probability_up": ai_result.get("probability_up"),
        "ai_expected_move_pct": ai_result.get("expected_move_pct"),
        "technical_confirmation": f"AI confidence {confidence:.0f}%",
    }

def _safe_confidence(value, default: float = 0.0) -> float:
    try:
        value = float(value)
        return min(100.0, max(0.0, value))
    except Exception:
        return default


def _build_trade_signal_gate(
    ai_result: Dict,
    pattern_analysis: Dict,
    sentiment_data: Dict,
    volume_anomaly: Dict,
    live_quote: Dict,
) -> Dict:
    """Combine independent evidence and require agreement before authorizing a trade."""
    ai_signal = ai_result.get("signal", "WAIT")
    ai_confidence = _safe_confidence(ai_result.get("confidence", 0.0))

    pattern_signal = pattern_analysis.get("signal", "WAIT")
    pattern_confidence = _safe_confidence(pattern_analysis.get("confidence", 0.0))

    sentiment = float((sentiment_data or {}).get("overall_sentiment", 0.0) or 0.0)
    sentiment_confidence = _safe_confidence((sentiment_data or {}).get("confidence", 0.0))
    if sentiment > 0.2:
        sentiment_signal = "BUY_CALL"
    elif sentiment < -0.2:
        sentiment_signal = "BUY_PUT"
    else:
        sentiment_signal = "WAIT"

    volume_ratio = float(
        (volume_anomaly or {}).get("ratio",
        (volume_anomaly or {}).get("ratio_to_avg", 0.0)) or 0.0
    )
    volume_is_anomaly = bool((volume_anomaly or {}).get("is_anomaly", False))

    if live_quote:
        quote_age = 9999.0
        timestamp = live_quote.get("timestamp")
        if timestamp is not None:
            try:
                quote_age = max(0.0, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(timestamp).tz_localize("UTC")).total_seconds())
            except Exception:
                try:
                    quote_age = max(0.0, (pd.Timestamp.now() - pd.Timestamp(timestamp)).total_seconds())
                except Exception:
                    quote_age = 9999.0
        quote_fresh = quote_age <= 300.0 and live_quote.get("price") is not None
    else:
        quote_fresh = True
        quote_age = 0.0

    if ai_signal == "BUY_CALL":
        directional_evidence = {
            "AI": ai_confidence,
            "Pattern": pattern_confidence if pattern_signal == "BUY_CALL" else 0.0,
            "Sentiment": sentiment_confidence if sentiment_signal == "BUY_CALL" else 0.0,
            "Volume": min(100.0, volume_ratio * 50.0) if volume_is_anomaly else 45.0,
        }
    elif ai_signal == "BUY_PUT":
        directional_evidence = {
            "AI": ai_confidence,
            "Pattern": pattern_confidence if pattern_signal == "BUY_PUT" else 0.0,
            "Sentiment": sentiment_confidence if sentiment_signal == "BUY_PUT" else 0.0,
            "Volume": min(100.0, volume_ratio * 50.0) if volume_is_anomaly else 45.0,
        }
    else:
        directional_evidence = {"AI": ai_confidence, "Pattern": 0.0, "Sentiment": 0.0, "Volume": 45.0}

    agreement = sum(
        1
        for factor_name, agrees in (
            ("AI", ai_signal in {"BUY_CALL", "BUY_PUT"}),
            ("Pattern", pattern_signal == ai_signal),
            ("Sentiment", sentiment_signal == ai_signal),
        )
        if agrees
    )

    weights = {"AI": 0.45, "Pattern": 0.20, "Sentiment": 0.20, "Volume": 0.15}
    gate_confidence = sum(directional_evidence[name] * weights[name] for name in weights)

    reasons = []
    trade_allowed = ai_signal in {"BUY_CALL", "BUY_PUT"}
    if not trade_allowed:
        reasons.append("AI did not identify a directional edge")
    if ai_confidence < 68.0:
        trade_allowed = False
        reasons.append("AI confidence below 68%")
    if agreement < 2:
        trade_allowed = False
        reasons.append("Need agreement from at least two independent factors")
    if not quote_fresh:
        trade_allowed = False
        reasons.append("Live quote is stale or unavailable")
    if (sentiment_data or {}).get("num_articles_analyzed", 0) == 0:
        reasons.append("No recent news articles; sentiment omitted")

    signal = ai_signal if trade_allowed else "WAIT"

    return {
        "signal": signal,
        "status": "TRADE" if trade_allowed else "WAIT",
        "confidence": float(min(95.0, gate_confidence)),
        "agreement_count": agreement,
        "quote_fresh": quote_fresh,
        "quote_age_seconds": float(quote_age),
        "sentiment_signal": sentiment_signal,
        "sentiment_confidence": sentiment_confidence,
        "reasons": reasons,
        "evidence": directional_evidence,
    }


def recommend_intraday_options(
    data: pd.DataFrame,
    current_price: float,
    strike_interval: int = 100,
    close_col: str = "Close",
    sentiment_data: Dict = None,
    live_quote: Dict = None,
) -> Dict:
    """
    Recommend specific options (strike, call/put) for intraday trading based on patterns AND technicals.
    
    Args:
        data: OHLCV data with intraday candles
        current_price: Current market price
        strike_interval: Round to nearest interval
        close_col: Close column name
    
    Returns:
        Dict with recommended call/put strikes and entry prices for today
    """
    try:
        if len(data) < 5:
            return {
                "signal": "INSUFFICIENT_DATA",
                "message": "Need at least 5 candles for pattern analysis",
                "today_recommendation": None
            }
        
        # Detect candlestick patterns
        pattern_analysis = detect_candlestick_patterns(data, close_col)
        
        # Calculate support/resistance
        support_resistance = calculate_support_resistance(data, close_col)
        
        current_high = data["High"].iloc[-1]
        current_low = data["Low"].iloc[-1]
        
        support = support_resistance.get("support", current_low)
        resistance = support_resistance.get("resistance", current_high)
        pivot = support_resistance.get("pivot", current_price)
        
        # Calculate technical indicators
        closes = data[close_col].values
        rsi = _calculate_rsi(closes, period=14)
        sma_10 = closes[-10:].mean() if len(closes) >= 10 else closes.mean()
        sma_20 = closes[-20:].mean() if len(closes) >= 20 else closes.mean()
        
        # Determine technical bias
        price_above_sma20 = current_price > sma_20
        volatility = _realized_volatility(closes)
        ai_result = _predict_intraday_direction_ai(data, current_price, close_col)
        
        # Recommend strikes
        recommendation = {
            "pattern": pattern_analysis["current_pattern"],
            "pattern_confidence": pattern_analysis["confidence"],
            "pattern_signal": pattern_analysis["signal"],
            "trend": pattern_analysis.get("trend", "UNKNOWN"),
            "current_price": float(current_price),
            "support": float(support),
            "resistance": float(resistance),
            "pivot": float(pivot),
            "rsi": float(rsi),
            "sma_10": float(sma_10),
            "sma_20": float(sma_20),
            "ai_model": ai_result,
            "today_trades": []
        }
        
        signal = ai_result.get("signal") if ai_result.get("status") == "SUCCESS" else pattern_analysis["signal"]
        if signal not in ["BUY_CALL", "BUY_PUT"]:
            signal = pattern_analysis["signal"] if pattern_analysis["signal"] in ["BUY_CALL", "BUY_PUT"] else "WAIT"

        ai_confidence = float(ai_result.get("confidence", 0.0))
        pattern_confidence = float(pattern_analysis.get("confidence", 0.0))
        confidence = max(ai_confidence, pattern_confidence * 0.75)

        atr = _safe_float(
            data.get("ATR", pd.Series(dtype=float)).iloc[-1]
            if "ATR" in data and not data.get("ATR").dropna().empty
            else current_price * 0.01,
            current_price * 0.01,
        )
        expected_price = _safe_float(ai_result.get("expected_price"), current_price)
        expected_move_pct = abs(expected_price - current_price) / current_price if current_price else 0.0
        expected_move_pct = float(np.clip(expected_move_pct, max(atr, 0.01), min(0.12, max(atr * 2, 0.05))))
        expected_move = current_price * expected_move_pct
        atm_strike = _nearest_strike(current_price, strike_interval)

        if signal == "BUY_CALL":
            target_underlying = max(resistance, current_price + expected_move)
            stop_underlying = max(support, current_price - expected_move * 0.35)
            strike_candidates = [atm_strike, atm_strike + strike_interval]
            option_type = "CALL"
        elif signal == "BUY_PUT":
            target_underlying = min(support, current_price - expected_move)
            stop_underlying = min(resistance, current_price + expected_move * 0.35)
            strike_candidates = [atm_strike, max(strike_interval, atm_strike - strike_interval)]
            option_type = "PUT"
        else:
            recommendation["signal"] = "WAIT"
            recommendation["overall_direction"] = "NEUTRAL"
            recommendation["message"] = ai_result.get(
                "message",
                "AI model does not see enough edge. Consider waiting for better setup."
            )
            recommendation["option_candidates"] = 0
            return recommendation

        def _trade_priority(idx: int):
            return "AI PRIMARY" if idx == 0 else f"AI OTM {idx}"

        for idx, strike in enumerate(sorted(set(strike_candidates))):
            trade = _option_trade(
                option_type,
                strike,
                current_price,
                target_underlying,
                stop_underlying,
                confidence,
                pattern_analysis["current_pattern"],
                _trade_priority(idx),
                volatility,
                ai_result,
            )
            recommendation["today_trades"].append(trade)

        if signal == "BUY_CALL":
            for trade in recommendation["today_trades"]:
                trade["upside_potential"] = float(((target_underlying - current_price) / current_price) * 100)

            recommendation["signal"] = "BUY_CALL"
            recommendation["overall_direction"] = "BULLISH"
            recommendation["message"] = "AI ensemble predicts bullish intraday option setup."
        else:
            for trade in recommendation["today_trades"]:
                trade["downside_potential"] = float(((current_price - target_underlying) / current_price) * 100)

            recommendation["signal"] = "BUY_PUT"
            recommendation["overall_direction"] = "BEARISH"
            recommendation["message"] = "AI ensemble predicts bearish intraday option setup."

        recommendation["option_candidates"] = len(recommendation["today_trades"])
        recommendation["target_underlying"] = float(target_underlying)
        recommendation["stop_underlying"] = float(stop_underlying)
        recommendation["expected_move_pct"] = float(expected_move_pct * 100.0)

        if "Volume" in data.columns:
            volume_anomaly = detect_volume_anomaly(data["Volume"].dropna(), window=20)
        else:
            volume_anomaly = {"is_anomaly": False, "ratio": 0.0, "confidence": 0.0}

        gate = _build_trade_signal_gate(
            ai_result,
            pattern_analysis,
            sentiment_data or {},
            volume_anomaly,
            live_quote or {},
        )

        recommendation = {
            **recommendation,
            **gate,
        }
        if gate["status"] != "TRADE":
            recommendation["today_trades"] = []
            recommendation["option_candidates"] = 0
            recommendation["message"] = "WAIT: " + "; ".join(gate["reasons"]) if gate["reasons"] else "WAIT: no sufficiently confirmed setup"

        return recommendation
    
    except Exception as e:
        return {
            "signal": "ERROR",
            "error": str(e),
            "today_trades": [],
            "today_recommendation": None
        }


def _calculate_rsi(prices: np.ndarray, period: int = 14) -> float:
    """Calculate RSI for the latest candle."""
    if len(prices) < period + 1:
        return 50.0
    
    deltas = np.diff(prices[-period-1:])
    seed = deltas[:period]
    up = seed[seed >= 0].sum() / period
    down = -seed[seed < 0].sum() / period
    rs = up / down if down != 0 else 0
    rsi = 100.0 - 100.0 / (1.0 + rs)
    
    for delta in deltas[period:]:
        if delta > 0:
            up = (up * (period - 1) + delta) / period
            down = down * (period - 1) / period
        else:
            down = (down * (period - 1) - delta) / period
            up = up * (period - 1) / period
        
        rs = up / down if down != 0 else 0
        rsi = 100.0 - 100.0 / (1.0 + rs)
    
    return rsi


def get_intraday_price_targets(current_price: float, pattern_signal: str, volatility: float = 0.02) -> Dict:
    """
    Calculate intraday price targets based on current price and volatility.
    
    Args:
        current_price: Current market price
        pattern_signal: Signal from candlestick pattern (BUY_CALL/BUY_PUT/WAIT)
        volatility: Expected volatility as percentage (default 2%)
    
    Returns:
        Dict with intraday targets
    """
    
    day_move = current_price * volatility
    
    targets = {
        "very_bullish": current_price + (day_move * 2),
        "bullish": current_price + day_move,
        "current": current_price,
        "bearish": current_price - day_move,
        "very_bearish": current_price - (day_move * 2),
    }
    
    if pattern_signal == "BUY_CALL":
        targets["expected_target"] = targets["bullish"]
        targets["breakeven"] = current_price
        targets["risk_zone"] = targets["bearish"]
    elif pattern_signal == "BUY_PUT":
        targets["expected_target"] = targets["bearish"]
        targets["breakeven"] = current_price
        targets["risk_zone"] = targets["bullish"]
    else:
        targets["expected_target"] = targets["current"]
    
    return targets
