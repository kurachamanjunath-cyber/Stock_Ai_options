"""Candlestick pattern detection for intraday trading strategy."""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

def detect_candlestick_patterns(data: pd.DataFrame, close_col: str = "Close") -> Dict:
    """Describe the latest OHLC candle and context; strength is heuristic, not probability."""
    try:
        required = ["Open", "High", "Low", close_col]
        if data is None or len(data) < 3 or any(column not in data for column in required):
            return {"patterns": [], "current_pattern": "INSUFFICIENT_DATA", "confidence": 0,
                    "signal": "WAIT", "trend_context": "UNKNOWN", "strength_is_probability": False}

        clean = data[required].apply(pd.to_numeric, errors="coerce")
        clean = clean.replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < 3:
            return {"patterns": [], "current_pattern": "INVALID_OHLC", "confidence": 0,
                    "signal": "WAIT", "trend_context": "UNKNOWN", "strength_is_probability": False}
        o, h, l, c = (clean[name].to_numpy(dtype=float) for name in ("Open", "High", "Low", close_col))
        if np.any(h < np.maximum(o, c)) or np.any(l > np.minimum(o, c)) or np.any(h < l):
            return {"patterns": [], "current_pattern": "INVALID_OHLC", "confidence": 0,
                    "signal": "WAIT", "trend_context": "UNKNOWN", "strength_is_probability": False}

        # Establish reversal context from candles before the latest candle.
        context = c[-min(6, len(c)):-1]
        trend = "BULLISH" if context[-1] > context[0] else "BEARISH" if context[-1] < context[0] else "NEUTRAL"
        op, hi, lo, cl = o[-1], h[-1], l[-1], c[-1]
        body, span = abs(cl - op), hi - lo
        upper, lower = hi - max(op, cl), min(op, cl) - lo
        candidates = []

        def add(name, direction, strength, explanation):
            candidates.append({"name": name, "direction": direction, "strength": strength,
                               "explanation": explanation})

        if span > 0 and body <= span * 0.08:
            add("DOJI", "NEUTRAL", 45, "open and close are nearly equal; wait for direction")
        elif span > 0 and body <= span * 0.30 and upper >= body and lower >= body:
            add("SPINNING_TOP", "NEUTRAL", 40, "small real body with wicks on both sides")

        if body > 0 and span > 0:
            if lower >= 2 * body and upper <= 0.50 * body:
                if trend == "BEARISH" and cl >= op:
                    add("HAMMER", "BULLISH", 72, "lower-wick rejection after a short-term decline")
                elif trend == "BULLISH":
                    add("HANGING_MAN", "BEARISH", 65, "lower-wick candle after a rise; confirmation needed")
            if upper >= 2 * body and lower <= 0.50 * body:
                if trend == "BEARISH" and cl >= op:
                    add("INVERTED_HAMMER", "BULLISH", 65, "upper-wick rejection after a decline; confirmation needed")
                elif trend == "BULLISH" and cl <= op:
                    add("SHOOTING_STAR", "BEARISH", 72, "upper-wick rejection after a short-term rise")

        if is_marubozu_bullish(op, hi, lo, cl) and trend == "BULLISH":
            add("BULLISH_MARUBOZU", "BULLISH", 72, "strong bullish body with minimal wicks")
        elif is_marubozu_bearish(op, hi, lo, cl) and trend == "BEARISH":
            add("BEARISH_MARUBOZU", "BEARISH", 72, "strong bearish body with minimal wicks")

        engulf = is_engulfing(o[-2], c[-2], op, hi, lo, cl)
        if engulf:
            name, direction, strength = engulf
            reversal_context = (direction == "BULLISH" and trend == "BEARISH") or (direction == "BEARISH" and trend == "BULLISH")
            add(name, direction if reversal_context else "NEUTRAL", strength if reversal_context else 50,
                "latest real body engulfs the prior body" + (" after a countertrend move" if reversal_context else "; prior trend does not confirm reversal"))
        harami = is_harami(o[-2], c[-2], op, hi, lo, cl)
        if harami:
            name, direction, strength = harami
            reversal_context = (direction == "BULLISH" and trend == "BEARISH") or (direction == "BEARISH" and trend == "BULLISH")
            add(name, direction if reversal_context else "NEUTRAL", strength if reversal_context else 45,
                "latest real body is inside the prior body" + (" after a countertrend move" if reversal_context else "; prior trend does not confirm reversal"))
        if is_morning_star(o, h, l, c) and trend == "BEARISH":
            add("MORNING_STAR", "BULLISH", 78, "three-candle reversal after a decline")
        if is_evening_star(o, h, l, c) and trend == "BULLISH":
            add("EVENING_STAR", "BEARISH", 78, "three-candle reversal after a rise")

        directional = [item for item in candidates if item["direction"] in {"BULLISH", "BEARISH"}]
        if directional:
            strongest = max(directional, key=lambda item: item["strength"])
            signal = "BUY_CALL" if strongest["direction"] == "BULLISH" else "BUY_PUT"
            name, strength = strongest["name"], strongest["strength"]
        elif candidates:
            strongest = max(candidates, key=lambda item: item["strength"])
            signal, name, strength = "WAIT", strongest["name"], strongest["strength"]
        else:
            signal, name, strength = "WAIT", "NO_PATTERN", 0

        return {"patterns": candidates, "current_pattern": name, "confidence": strength,
                "signal": signal, "trend": trend, "trend_context": trend,
                "current_close": float(cl), "current_high": float(hi), "current_low": float(lo),
                "as_of": str(clean.index[-1]), "strength_is_probability": False}
    except Exception as exc:
        return {"patterns": [], "current_pattern": "ERROR", "confidence": 0, "signal": "WAIT",
                "trend": "UNKNOWN", "trend_context": "UNKNOWN", "strength_is_probability": False,
                "error": str(exc)}

# ===== SINGLE CANDLE DETECTORS =====

def is_hammer(o: float, h: float, l: float, c: float) -> bool:
    """Hammer: Small body at top, long lower wick. Bullish reversal."""
    body_size = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    
    return lower_wick > 2 * body_size and upper_wick < body_size * 0.5 and body_size > 0

def is_inverted_hammer(o: float, h: float, l: float, c: float) -> bool:
    """Inverted Hammer: Small body at bottom, long upper wick. Bearish."""
    body_size = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    
    return upper_wick > 2 * body_size and lower_wick < body_size * 0.5 and body_size > 0

def is_doji(o: float, h: float, l: float, c: float) -> bool:
    """Doji: Open ≈ Close, long wicks both sides. Indecision."""
    body_size = abs(c - o)
    total_range = h - l
    
    return body_size < total_range * 0.05 and total_range > 0

def is_spinning_top(o: float, h: float, l: float, c: float) -> bool:
    """Spinning Top: Small body in middle, moderate wicks. Indecision."""
    body_size = abs(c - o)
    total_range = h - l
    
    return body_size < total_range * 0.3 and total_range > 0 and body_size > total_range * 0.1

def is_marubozu_bullish(o: float, h: float, l: float, c: float) -> bool:
    """Marubozu Bullish: Open = Low, Close = High. Strong bullish."""
    return abs(o - l) < (h - l) * 0.02 and abs(c - h) < (h - l) * 0.02 and c > o

def is_marubozu_bearish(o: float, h: float, l: float, c: float) -> bool:
    """Marubozu Bearish: Open = High, Close = Low. Strong bearish."""
    return abs(o - h) < (h - l) * 0.02 and abs(c - l) < (h - l) * 0.02 and c < o

# ===== TWO CANDLE DETECTORS =====

def is_engulfing(o1: float, c1: float, o2: float, h2: float, l2: float, c2: float) -> Tuple or None:
    """Engulfing: Second candle's body completely engulfs first candle's body."""
    body1_open = min(o1, c1)
    body1_close = max(o1, c1)
    body2_open = min(o2, c2)
    body2_close = max(o2, c2)
    
    # Bullish engulfing
    if c2 > o2 and body2_open < body1_open and body2_close > body1_close:
        return ("BULLISH_ENGULFING", "BULLISH", 85)
    
    # Bearish engulfing
    if c2 < o2 and body2_open > body1_close and body2_close < body1_open:
        return ("BEARISH_ENGULFING", "BEARISH", 85)
    
    return None

def is_harami(o1: float, c1: float, o2: float, h2: float, l2: float, c2: float) -> Tuple or None:
    """Harami: Second candle's body is inside first candle's body. Reversal."""
    body1_open = min(o1, c1)
    body1_close = max(o1, c1)
    body2_open = min(o2, c2)
    body2_close = max(o2, c2)
    
    # Bodies must not overlap significantly
    if body2_open > body1_open and body2_close < body1_close:
        if c2 > o2:  # Bullish harami
            return ("BULLISH_HARAMI", "BULLISH", 70)
        else:  # Bearish harami
            return ("BEARISH_HARAMI", "BEARISH", 70)
    
    return None

# ===== THREE CANDLE DETECTORS =====

def is_morning_star(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> bool:
    """Morning Star: Long bearish, small body, then long bullish. Bullish reversal."""
    if len(c) < 3:
        return False
    
    # First candle: bearish
    if c[-3] > o[-3]:
        return False
    
    # Second candle: small body (gap down)
    body2_size = abs(c[-2] - o[-2])
    candle1_size = abs(c[-3] - o[-3])
    
    if body2_size > candle1_size * 0.5:
        return False
    
    # Third candle: bullish, closes above first candle's midpoint
    if c[-1] < o[-1]:
        return False
    
    midpoint = (c[-3] + o[-3]) / 2
    return c[-1] > midpoint

def is_evening_star(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> bool:
    """Evening Star: Long bullish, small body, then long bearish. Bearish reversal."""
    if len(c) < 3:
        return False
    
    # First candle: bullish
    if c[-3] < o[-3]:
        return False
    
    # Second candle: small body (gap up)
    body2_size = abs(c[-2] - o[-2])
    candle1_size = abs(c[-3] - o[-3])
    
    if body2_size > candle1_size * 0.5:
        return False
    
    # Third candle: bearish, closes below first candle's midpoint
    if c[-1] > o[-1]:
        return False
    
    midpoint = (c[-3] + o[-3]) / 2
    return c[-1] < midpoint

# ===== TREND DETECTORS =====

def is_higher_highs_lows(h: np.ndarray, l: np.ndarray) -> bool:
    """Higher Highs & Higher Lows: Strong uptrend pattern."""
    if len(h) < 5:
        return False
    
    # Check last 5 candles for higher highs and higher lows
    higher_highs = h[-1] > h[-2] > h[-3] and h[-2] > h[-4]
    higher_lows = l[-1] > l[-2] > l[-3] and l[-2] > l[-4]
    
    return higher_highs and higher_lows

def is_lower_highs_lows(h: np.ndarray, l: np.ndarray) -> bool:
    """Lower Highs & Lower Lows: Strong downtrend pattern."""
    if len(h) < 5:
        return False
    
    # Check last 5 candles for lower highs and lower lows
    lower_highs = h[-1] < h[-2] < h[-3] and h[-2] < h[-4]
    lower_lows = l[-1] < l[-2] < l[-3] and l[-2] < l[-4]
    
    return lower_highs and lower_lows

def calculate_support_resistance(data: pd.DataFrame, close_col: str = "Close", window: int = 20) -> Dict:
    """
    Calculate support and resistance levels.
    
    Args:
        data: OHLCV data
        close_col: Close column name
        window: Lookback period
    
    Returns:
        Dict with support/resistance levels
    """
    try:
        if len(data) < window:
            return {
                "support": float(data["Low"].min()),
                "resistance": float(data["High"].max()),
                "pivot": float(data[close_col].iloc[-1])
            }
        
        recent_data = data.tail(window)
        
        # Pivot Point calculation
        high = recent_data["High"].max()
        low = recent_data["Low"].min()
        close = recent_data[close_col].iloc[-1]
        
        pivot = (high + low + close) / 3
        resistance = (2 * pivot) - low
        support = (2 * pivot) - high
        
        return {
            "support": float(support),
            "resistance": float(resistance),
            "pivot": float(pivot),
            "level_high": float(high),
            "level_low": float(low)
        }
    
    except Exception as e:
        return {
            "support": 0,
            "resistance": 0,
            "pivot": 0,
            "error": str(e)
        }
