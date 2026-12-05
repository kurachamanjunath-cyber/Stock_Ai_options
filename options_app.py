import os
import json
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import requests

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except Exception:
    go = None
    make_subplots = None


def get_project_dir():
    candidates = []
    try:
        candidates.append(os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        pass
    candidates.extend([os.getcwd(), os.path.abspath(".")])
    for candidate in candidates:
        if candidate and os.path.isfile(os.path.join(candidate, "train_index_models.py")):
            return candidate
    for candidate in candidates:
        if candidate and os.path.isdir(candidate):
            return candidate
    return os.getcwd() or "."


PROJECT_DIR = get_project_dir()

try:
    env_path = os.path.join(PROJECT_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as env_file:
            for env_line in env_file:
                line = env_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
except Exception:
    pass

try:
    from analytics.live_nse import get_live_nse_quote, get_nse_index_history, get_nse_option_chain
except Exception:
    get_live_nse_quote = None
    get_nse_index_history = None
    get_nse_option_chain = None

try:
    from analytics.mcx_live import get_live_mcx_quote
except Exception:
    get_live_mcx_quote = None

try:
    from analytics.intelligence import get_market_intelligence, rank_live_option_chain
except Exception:
    get_market_intelligence = None
    rank_live_option_chain = None

try:
    from analytics.option_learning import train_and_score, start_live_stream, live_stream_status, get_live_ticks, score_live_chain
except Exception:
    train_and_score = None
    start_live_stream = None
    live_stream_status = None
    get_live_ticks = None
    score_live_chain = None

try:
    from analytics.upstox_integration import get_upstox_available_indices, upstox_client
except Exception:
    get_upstox_available_indices = None
    upstox_client = None

try:
    from analytics.market_context import get_market_news_context, learn_and_score_news, start_market_news_collector
except Exception:
    get_market_news_context = None
    learn_and_score_news = None
    start_market_news_collector = None

if start_market_news_collector:
    start_market_news_collector()

try:
    from analytics.candlestick_patterns import calculate_support_resistance
except Exception:
    calculate_support_resistance = None

st.set_page_config(page_title="India NSE & MCX Decision Desk", layout="wide")
st.session_state.setdefault("dark_mode", True)

ASSETS = {
    "NIFTY": {"ticker": "^NSEI", "interval": 50, "currency": "₹"},
    "BANKNIFTY": {"ticker": "^NSEBANK", "interval": 100, "currency": "₹"},
    "SENSEX": {"ticker": "^BSESN", "interval": 100, "currency": "₹"},
    "FINNIFTY": {"ticker": "^NSEFIN", "interval": 50, "currency": "₹"},
    "MIDCPNIFTY": {"ticker": "^MIDCPNIFTY", "interval": 25, "currency": "₹"},
    "NIFTYNEXT50": {"ticker": "^CNXNXT50", "interval": 50, "currency": "₹"},
    "NIFTYIT": {"ticker": "^CNXIT", "interval": 50, "currency": "₹"},
    "NIFTYAUTO": {"ticker": "^CNXAUTO", "interval": 50, "currency": "₹"},
    "NIFTYPHARMA": {"ticker": "^CNXPHARMA", "interval": 50, "currency": "₹"},
    "NIFTYMETAL": {"ticker": "^CNXMETAL", "interval": 50, "currency": "₹"},
    "NIFTYPSUBANK": {"ticker": "^CNXPSUBANK", "interval": 25, "currency": "₹"},
    "NIFTYREALTY": {"ticker": "^CNXREALTY", "interval": 25, "currency": "₹"},
    "NIFTYFMCG": {"ticker": "^CNXFMCG", "interval": 50, "currency": "₹"},
    "NIFTYENERGY": {"ticker": "^CNXENERGY", "interval": 50, "currency": "₹", "category": "NSE"},
    "MCXGOLD": {"ticker": "MCXGOLD", "interval": 100, "currency": "₹", "category": "MCX", "reference": "Upstox V3 MCX Gold"},
    "MCXSILVER": {"ticker": "SI=F", "interval": 100, "currency": "₹", "category": "MCX", "reference": "Investing.com Silver"},
    "MCXCRUDE": {"ticker": "CL=F", "interval": 50, "currency": "₹", "category": "MCX", "reference": "Investing.com Crude Oil WTI"},
    "MCXNATURALGAS": {"ticker": "NG=F", "interval": 5, "currency": "₹", "category": "MCX", "reference": "Investing.com Natural Gas"},
}

if get_upstox_available_indices:
    try:
        discovered_indices = get_upstox_available_indices()
        for exchange in ("NSE", "BSE"):
            for row in discovered_indices.get(exchange, []):
                trading_symbol = str(row.get("symbol") or "").strip().upper()
                name = str(row.get("name") or trading_symbol).strip()
                symbol_key = "".join(ch for ch in trading_symbol if ch.isalnum())
                if not symbol_key:
                    continue
                interval = 100 if exchange == "BSE" or "50" in trading_symbol else 50
                if any(term in name.upper() for term in ("MICRO", "SMALL", "MID", "REALTY", "BANK", "PSU")):
                    interval = min(interval, 25)
                ASSETS.setdefault(symbol_key, {
                    "ticker": trading_symbol,
                    "interval": interval,
                    "currency": "₹",
                    "category": exchange,
                    "name": name,
                    "instrument_key": row.get("instrument_key"),
                })
    except Exception as exc:
        print(f"Could not discover Upstox indices: {exc}")


def safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def load_training_metadata():
    meta_path = os.path.join(PROJECT_DIR, "models", "training_meta.json")
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
            return metadata if metadata.get("training_scope") == "all_available" else {}
    except Exception:
        return {}


def retrain_index_ai_models(symbol=None):
    script_path = os.path.join(PROJECT_DIR, "train_index_models.py")
    if not os.path.isfile(script_path):
        raise RuntimeError(f"Training script not found: {script_path}")
    python_executable = sys.executable or "/usr/bin/python3"
    environment = os.environ.copy()
    environment["PYTHONWARNINGS"] = "ignore"
    result = subprocess.run(
        [python_executable, script_path], cwd=PROJECT_DIR, capture_output=True,
        text=True, timeout=1800, env=environment,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-800:] or "AI training failed")

    output = (result.stdout or "").strip()
    parsed = None
    if output:
        try:
            candidate = json.loads(output)
            if isinstance(candidate, dict):
                parsed = candidate
        except json.JSONDecodeError:
            pass

    if parsed is None:
        for line in reversed(output.splitlines()) if output else []:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
                if isinstance(candidate, dict):
                    parsed = candidate
                    break
            except json.JSONDecodeError:
                continue

    if parsed is None:
        detail = (result.stderr or output).strip().replace("\n", " ")
        raise RuntimeError(detail[-800:] or "AI training produced no valid JSON result")
    return parsed


@st.cache_data(ttl=60, show_spinner=False)
def fetch_history(symbol, period="6mo", interval="1h"):
    if ASSETS[symbol].get("category") == "MCX":
        return pd.DataFrame()

    backend_url = os.getenv("STOCK_AI_BACKEND_URL", "").rstrip("/")
    history_days = {"5d": 5, "1mo": 30, "60d": 75, "3mo": 90, "6mo": 180, "1y": 365}.get(period, 30)
    if backend_url:
        try:
            response = requests.get(
                f"{backend_url}/api/history/{symbol}",
                params={"interval": interval, "days": history_days}, timeout=8,
            )
            if response.status_code == 200:
                payload = response.json()
                records = payload.get("records") or []
                if records:
                    frame = pd.DataFrame(records)
                    frame["DateTime"] = pd.to_datetime(frame["timestamp"])
                    frame = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                    frame = frame.set_index("DateTime").sort_index()
                    frame.attrs["source"] = "Upstox V3 historical candles"
                    actual_interval = payload.get("interval") or infer_candle_interval(frame)
                    if actual_interval == interval and candle_interval_matches(frame, interval):
                        return frame
                    if actual_interval and interval_duration(interval) > interval_duration(actual_interval):
                        converted = resample_candles(frame, interval)
                        if candle_interval_matches(converted, interval):
                            converted.attrs["source"] = f"Upstox V3 {actual_interval} candles resampled to {interval}"
                            return converted
        except Exception:
            pass

    if get_nse_index_history:
        try:
            frame = get_nse_index_history(symbol, interval=interval, days=history_days)
            if frame is not None and not frame.empty and candle_interval_matches(frame, interval):
                return frame
        except Exception as exc:
            print(f"Direct Upstox history unavailable for {symbol}: {exc}")
    return pd.DataFrame()


def candle_interval_matches(frame, interval):
    """Reject mislabeled candle series instead of displaying them under the wrong interval."""
    expected_seconds = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}.get(interval)
    if expected_seconds is None or frame is None or len(frame.index) < 4:
        return frame is not None and not frame.empty
    try:
        deltas = pd.Series(pd.DatetimeIndex(frame.index)).diff().dt.total_seconds()
        deltas = deltas[(deltas > 0) & (deltas <= expected_seconds * 1.5)]
        if deltas.empty:
            return False
        return abs(float(deltas.median()) - expected_seconds) <= max(expected_seconds * 0.30, 30)
    except Exception:
        return False


def interval_duration(interval):
    return {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}.get(interval, 0)


def infer_candle_interval(frame):
    """Infer the source interval from observed bar timestamps for older backend versions."""
    if frame is None or len(frame.index) < 4:
        return None
    try:
        gaps = pd.Series(pd.DatetimeIndex(frame.index)).diff().dt.total_seconds()
        gaps = gaps[(gaps > 0) & (gaps <= 86400)]
        if gaps.empty:
            return None
        observed = float(gaps.median())
        candidates = {name: interval_duration(name) for name in ("1m", "5m", "15m", "30m", "1h", "1d")}
        closest = min(candidates, key=lambda name: abs(candidates[name] - observed))
        return closest if abs(candidates[closest] - observed) <= max(candidates[closest] * 0.30, 30) else None
    except Exception:
        return None


def resample_candles(frame, interval):
    """Aggregate finer Upstox candles into the requested exchange-time interval."""
    rule = {"5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "1d": "1D"}.get(interval)
    required = {"Open", "High", "Low", "Close"}
    if not rule or frame is None or frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame()
    result = frame.copy()
    try:
        index = pd.DatetimeIndex(result.index)
        index = index.tz_localize("Asia/Kolkata") if index.tz is None else index.tz_convert("Asia/Kolkata")
        result.index = index
        aggregation = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in result.columns:
            aggregation["Volume"] = "sum"
        result = result.resample(rule, origin="start_day", offset="9h15min", label="left", closed="left").agg(aggregation)
        return result.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()


def add_indicators(frame):
    frame = frame.copy()
    close = frame["Close"].astype(float)
    frame["sma20"] = close.rolling(20).mean()
    frame["sma50"] = close.rolling(50).mean()
    frame["ema9"] = close.ewm(span=9, adjust=False).mean()
    frame["ema21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    frame["rsi"] = 100 - (100 / (1 + rs))

    tr = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - close.shift()).abs(),
        (frame["Low"] - close.shift()).abs(),
    ], axis=1).max(axis=1)
    frame["atr"] = tr.rolling(14).mean()
    frame["return_1"] = close.pct_change()
    frame["volume_change"] = frame["Volume"].pct_change() if "Volume" in frame else 0
    return frame


@st.cache_data(ttl=15, show_spinner=False)
def live_quote(symbol):
    backend_url = os.getenv("STOCK_AI_BACKEND_URL", "").rstrip("/")
    if backend_url:
        try:
            response = requests.get(f"{backend_url}/api/quote/{symbol}", timeout=3)
            if response.status_code == 200:
                quote = response.json()
                if quote and safe_float(quote.get("price")) > 0:
                    normalized = dict(quote)
                    normalized["change_percent"] = safe_float(normalized.get("change_percent", normalized.get("change_pct", 0.0)))
                    normalized["source_type"] = "LIVE"
                    normalized["source"] = "Upstox Live V3 via market backend"
                    normalized["contract_type"] = "MCX futures" if ASSETS[symbol].get("category") == "MCX" else "index"
                    return normalized
        except Exception:
            pass

    if get_live_nse_quote:
        try:
            quote = get_live_nse_quote(symbol)
            if quote and safe_float(quote.get("price")) > 0:
                normalized = dict(quote)
                normalized["source_type"] = "LIVE"
                normalized["source"] = "Upstox Live V3 direct"
                normalized["contract_type"] = "index"
                return normalized
        except Exception as exc:
            print(f"Direct Upstox quote unavailable for {symbol}: {exc}")
    return None


def quote_age_seconds(timestamp):
    if timestamp is None:
        return float("inf")
    try:
        value = pd.Timestamp(timestamp)
        value = value.tz_localize("Asia/Kolkata") if value.tzinfo is None else value.tz_convert("Asia/Kolkata")
        return max(0.0, (pd.Timestamp.now(tz="Asia/Kolkata") - value).total_seconds())
    except Exception:
        return float("inf")


def quote_time_label(timestamp):
    if timestamp is None:
        return "time unavailable"
    try:
        value = pd.Timestamp(timestamp)
        value = value.tz_localize("Asia/Kolkata") if value.tzinfo is None else value.tz_convert("Asia/Kolkata")
        return value.strftime("%H:%M:%S IST")
    except Exception:
        return "time unavailable"


def nearest_strike(price, interval):
    return float(round(price / interval) * interval)


def market_session_status():
    now = datetime.now()
    weekday = now.weekday()
    minutes = now.hour * 60 + now.minute
    if weekday >= 5:
        return "MARKET CLOSED — WEEKEND", False
    if minutes < 9 * 60 + 15:
        return "PRE-MARKET — WAIT", False
    if minutes >= 15 * 60 + 30:
        return "MARKET CLOSED", False
    if 9 * 60 + 15 <= minutes < 9 * 60 + 45:
        return "MARKET OPEN — FIRST 30 MINUTES: REDUCE RISK", True
    if 12 * 60 + 30 <= minutes <= 13 * 60 + 30:
        return "MARKET OPEN — LUNCH SESSION", True
    if 14 * 60 + 45 <= minutes:
        return "MARKET OPEN — EXPIRY RISK: TIGHTEN EXITS", True
    return "MARKET OPEN — NORMAL TRADING", True


def nse_market_is_live():
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    minutes = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 15 <= minutes < 15 * 60 + 30


def analyze_direction(symbol):
    frames = {}
    interval_map = [("15m", "60d", "15m"), ("1h", "60d", "1h"), ("daily", "1y", "1d")]
    for name, period, interval in interval_map:
        raw = fetch_history(symbol, period, interval)
        if not raw.empty:
            frames[name] = add_indicators(raw)

    if not frames:
        return {"signal": "WAIT", "confidence": 0, "reasons": ["No market data available"], "spot": 0, "frames": frames}

    quote = live_quote(symbol)
    spot = safe_float((quote or {}).get("price"))
    news_context = {"status": "UNAVAILABLE", "headline_count": 0}
    try:
        if get_market_news_context:
            news_context = get_market_news_context(symbol)
        if learn_and_score_news and spot > 0 and nse_market_is_live():
            news_context = learn_and_score_news(symbol, spot, news_context)
    except Exception as exc:
        news_context = {"status": "UNAVAILABLE", "headline_count": 0, "errors": [str(exc)[:160]]}
    scores = {"UP": 0.0, "DOWN": 0.0}
    reasons = []

    for name, frame in frames.items():
        if len(frame) < 20:
            continue
        row = frame.iloc[-1]
        close = safe_float(row["Close"])
        ema9 = safe_float(row["ema9"])
        ema21 = safe_float(row["ema21"])
        sma20 = safe_float(row["sma20"])
        rsi = safe_float(row["rsi"], 50)
        ret = safe_float(row["return_1"])
        weight = {"15m": 0.35, "1h": 0.40, "daily": 0.25}.get(name, 0.25)

        if close > ema9 and ema9 > ema21 and close > sma20:
            scores["UP"] += weight
            reasons.append(f"{name}: bullish EMA trend")
        elif close < ema9 and ema9 < ema21 and close < sma20:
            scores["DOWN"] += weight
            reasons.append(f"{name}: bearish EMA trend")

        if rsi >= 55:
            scores["UP"] += weight * 0.25
        elif rsi <= 45:
            scores["DOWN"] += weight * 0.25

        if ret > 0:
            scores["UP"] += weight * 0.15
        elif ret < 0:
            scores["DOWN"] += weight * 0.15

    max_score = max(scores.values())
    total = sum(scores.values())
    direction = "UP" if scores["UP"] > scores["DOWN"] else "DOWN" if scores["DOWN"] > scores["UP"] else "NEUTRAL"
    confidence = 0 if direction == "NEUTRAL" else min(92, max(20, 50 + ((max_score - total / 2) / max(total, 1)) * 42))

    if quote:
        change_pct = safe_float(quote.get("change_percent"))
        if change_pct > 0.08:
            scores["UP"] += 0.08
        elif change_pct < -0.08:
            scores["DOWN"] += 0.08

    session_status, open_now = market_session_status()

    if get_market_intelligence:
        timestamp = (quote or {}).get("timestamp")
        intelligence = get_market_intelligence(frames, spot, timestamp, symbol=symbol, news_context=news_context)
        signal = intelligence["signal"] if open_now else "WAIT"
        reasons = intelligence["reasons"] if intelligence["reasons"] else reasons
        return {
            "signal": signal,
            "confidence": intelligence["confidence"],
            "reasons": reasons[:10],
            "spot": spot,
            "frames": frames,
            "quote": quote,
            "session": session_status,
            "scores": scores,
            "intelligence": intelligence,
            "news_context": news_context,
        }

    if not open_now:
        return {"signal": "WAIT", "confidence": 0, "reasons": [session_status, *reasons], "spot": spot, "frames": frames, "quote": quote, "session": session_status}

    dominant = "UP" if scores["UP"] > scores["DOWN"] else "DOWN" if scores["DOWN"] > scores["UP"] else "NEUTRAL"
    signal = "BUY_CALL" if dominant == "UP" and confidence >= 58 else "BUY_PUT" if dominant == "DOWN" and confidence >= 58 else "WAIT"

    return {"signal": signal, "confidence": round(confidence), "reasons": reasons[:6], "spot": spot, "frames": frames, "quote": quote, "session": session_status,
            "news_context": news_context,
            "scores": scores}


def build_trade(symbol, analysis):
    spot = safe_float(analysis.get("spot"))
    interval = ASSETS[symbol]["interval"]
    if spot <= 0:
        return None

    atm = nearest_strike(spot, interval)
    signal = analysis["signal"]
    if signal == "WAIT":
        return None

    frames = analysis.get("frames", {})
    atr = 0
    for name in ("15m", "1h", "daily"):
        if name in frames and len(frames[name]):
            atr = safe_float(frames[name].iloc[-1].get("atr", 0))
            if atr:
                break
    atr = atr if atr > 0 else spot * 0.002

    if ASSETS[symbol].get("category") == "MCX":
        if signal == "BUY_CALL":
            target = spot + max(atr * 1.8, spot * 0.002)
            stop = spot - max(atr * 1.0, spot * 0.001)
        else:
            target = spot - max(atr * 1.8, spot * 0.002)
            stop = spot + max(atr * 1.0, spot * 0.001)

        reward = abs(target - spot)
        risk = abs(spot - stop)
        return {
            "symbol": symbol,
            "option": "FUTURE",
            "strike": spot,
            "underlying_entry": spot,
            "underlying_target": target,
            "underlying_stop": stop,
            "premium_entry": None,
            "premium_target": None,
            "premium_stop": None,
            "risk_reward": reward / max(risk, 0.01),
            "confidence": analysis["confidence"],
        }

    if signal == "BUY_CALL":
        strike = atm if analysis["confidence"] >= 68 else atm + interval
        underlying_entry = spot
        target = spot + max(atr * 1.8, spot * 0.002)
        stop = spot - max(atr * 1.0, spot * 0.001)
        option_type = "CE"
    else:
        strike = atm if analysis["confidence"] >= 68 else atm - interval
        underlying_entry = spot
        target = spot - max(atr * 1.8, spot * 0.002)
        stop = spot + max(atr * 1.0, spot * 0.001)
        option_type = "PE"

    rr = abs(target - spot) / max(abs(spot - stop), 0.01)

    return {
        "symbol": symbol,
        "option": option_type,
        "strike": strike,
        "underlying_entry": underlying_entry,
        "underlying_target": target,
        "underlying_stop": stop,
        "premium_entry": None,
        "premium_target": None,
        "premium_stop": None,
        "risk_reward": rr,
        "confidence": analysis["confidence"],
    }


@st.fragment(run_every="2s")
def render_index_cards():
    selected = st.session_state.get("selected_index_symbol", "NIFTY")
    with st.container(key="market-index-cards"):
        columns = st.columns(3, gap="small")
        for card, card_symbol in zip(columns, ("NIFTY", "BANKNIFTY", "SENSEX")):
            spot_key = upstox_client.get_instrument_key(card_symbol) if upstox_client else None
            tick = (get_live_ticks([spot_key]).get(spot_key) if get_live_ticks and spot_key else None) or {}
            tick_age = quote_age_seconds(tick.get("timestamp"))
            fallback = live_quote(card_symbol) or {}
            quote_age = quote_age_seconds(fallback.get("timestamp"))

            if safe_float(tick.get("price")) > 0 and tick_age <= 10:
                price = safe_float(tick.get("price"))
                change = safe_float(tick.get("change_percent"))
                state = f"STREAM · {quote_time_label(tick.get('timestamp'))[:5]}"
            elif safe_float(fallback.get("price")) > 0 and quote_age <= 45:
                price = safe_float(fallback.get("price"))
                change = safe_float(fallback.get("change_percent"))
                state = f"QUOTE · {quote_time_label(fallback.get('timestamp'))[:5]}"
            elif safe_float(fallback.get("price")) > 0 and not nse_market_is_live() and quote_age <= 36 * 3600:
                price = safe_float(fallback.get("price"))
                change = safe_float(fallback.get("change_percent"))
                state = f"LAST · {quote_time_label(fallback.get('timestamp'))[:5]}"
            else:
                price = 0.0
                change = 0.0
                state = "WAITING"

            label = (
                f"**{card_symbol}**\n\n"
                f"{'₹' + format(price, ',.2f') if price else '₹—'}\n\n"
                f"{change:+.2f}%\n\n{state}" if price else
                f"**{card_symbol}**\n\n₹—\n\n{state}"
            )
            if card.button(label, key=f"market_index_{card_symbol}", width="stretch",
                           type="primary" if card_symbol == selected else "secondary",
                           help=f"Open {card_symbol} market view"):
                st.session_state.selected_index_symbol = card_symbol
                st.session_state.upstox_mobile_instrument_selector = card_symbol
                st.rerun()


@st.fragment(run_every="2s")
def render_streaming_chain(symbol, base_chain, spot, spot_key, strike_interval):
    """Refresh the selected quote and option rows from the process WebSocket snapshot."""
    if not get_live_ticks:
        st.info("Live tick display is unavailable in this installation.")
        return
    spot_tick = get_live_ticks([spot_key]).get(spot_key, {}) if spot_key else {}
    current_spot = safe_float(spot_tick.get("price")) or spot
    spot_time = spot_tick.get("timestamp")
    age = (datetime.now(ZoneInfo("Asia/Kolkata")) - spot_time).total_seconds() if spot_time else None
    state = "LIVE" if age is not None and age <= 10 else "WAITING FOR TICKS"
    live_at = spot_time.strftime("%H:%M:%S IST") if spot_time else "No tick received yet"
    st.markdown(f"**{state}** · spot ₹{current_spot:,.2f} · last tick {live_at}")

    atm = nearest_strike(current_spot, strike_interval)
    width = strike_interval * 3
    base_view = base_chain[(base_chain["Strike"] >= atm - width) & (base_chain["Strike"] <= atm + width)].sort_values(["Strike", "Option"])
    keys = [str(key) for key in base_view.get("InstrumentKey", pd.Series(dtype=str)).dropna().tolist() if key]
    ticks = get_live_ticks(keys)
    live_view = base_view.copy()
    for index, row in live_view.iterrows():
        tick = ticks.get(str(row.get("InstrumentKey") or ""))
        if not tick:
            continue
        for source, target in (("price", "LTP"), ("bid", "Bid"), ("ask", "Ask"), ("oi", "OpenInterest"), ("volume", "Volume")):
            value = safe_float(tick.get(source))
            if value > 0:
                live_view.at[index, target] = value
        live_view.at[index, "Tick time"] = tick["timestamp"].strftime("%H:%M:%S")
    visible = [name for name in ("LTP", "Bid", "Ask", "OpenInterest", "Volume", "Tick time") if name in live_view.columns]
    paired = []
    for option, label in (("CE", "Call"), ("PE", "Put")):
        side = live_view[live_view["Option"] == option].set_index("Strike")
        if side.empty:
            continue
        side = side[visible].rename(columns={column: f"{label} {column}" for column in visible})
        paired.append(side)
    if paired:
        paired_view = pd.concat(paired, axis=1).reset_index().sort_values("Strike")
        st.dataframe(paired_view, use_container_width=True, hide_index=True)
    else:
        st.info("No call/put contracts are available for this expiry.")
    st.caption("Calls and puts are paired by strike. Values update from Upstox WebSocket ticks; a blank tick time means the row is still showing the latest option-chain snapshot.")


def apply_recent_option_ticks(chain):
    """Overlay only recent WebSocket values; return the number of fresh contracts."""
    if chain is None or chain.empty or not get_live_ticks or "InstrumentKey" not in chain:
        return chain, 0, set()
    keys = [str(value) for value in chain["InstrumentKey"].dropna().tolist() if value]
    ticks = get_live_ticks(keys)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    updated = chain.copy()
    fresh_count = 0
    fresh_keys = set()
    fields = (("price", "LTP"), ("bid", "Bid"), ("ask", "Ask"), ("oi", "OpenInterest"), ("volume", "Volume"))
    for index, row in updated.iterrows():
        tick = ticks.get(str(row.get("InstrumentKey") or ""))
        if not tick or not tick.get("timestamp") or (now - tick["timestamp"]).total_seconds() > 10:
            continue
        fresh_count += 1
        fresh_keys.add(str(row.get("InstrumentKey") or ""))
        for source, target in fields:
            value = safe_float(tick.get(source))
            if value > 0:
                updated.at[index, target] = value
    return updated, fresh_count, fresh_keys


def chain_panel(symbol, analysis=None):
    if ASSETS[symbol].get("category") == "MCX":
        st.subheader("MCX futures plan")
        st.caption("This is a futures-direction setup. Use the broker's MCX option chain if that contract has listed options; verify margin and expiry directly with the broker.")
        return {"status": "NOT_APPLICABLE"}

    if not nse_market_is_live():
        st.info("Option-chain learning pauses outside NSE/BSE market hours (09:15–15:30 IST, weekdays). It resumes automatically while this app session is open.")
        return {"status": "MARKET_CLOSED"}

    if not get_nse_option_chain:
        st.caption("Live Upstox V3 option-chain module unavailable.")
        return {"status": "UNAVAILABLE"}
    result = get_nse_option_chain(symbol)
    if not result or result.get("chain") is None:
        st.warning("WAIT — Live Upstox V3 option chain unavailable. No exact strike or premium will be invented.")
        if result:
            st.caption(result.get("error", "No data"))
        return {"status": "UNAVAILABLE"}

    chain = result["chain"]
    spot = safe_float(result.get("spot"))
    expiry = result.get("expiry")
    expiry_dates = result.get("expiry_dates", [])
    if len(expiry_dates) > 1:
        expiry = st.selectbox("Option expiry", expiry_dates, index=0, key=f"expiry_{symbol}")
        if expiry != result.get("expiry"):
            result = get_nse_option_chain(symbol, expiry)
            if result.get("chain") is not None:
                chain = result["chain"]
                spot = safe_float(result.get("spot"))

    atm = nearest_strike(spot, ASSETS[symbol]["interval"])
    width = ASSETS[symbol]["interval"] * 3
    view = chain[(chain["Strike"] >= atm - width) & (chain["Strike"] <= atm + width)].sort_values(["Strike", "Option"])
    st.caption(f"Live spot: ₹{spot:,.2f} | Expiry: {expiry} | Source: Upstox V3")

    calls = chain[chain["Option"] == "CE"]
    puts = chain[chain["Option"] == "PE"]
    call_oi = safe_float(calls["OpenInterest"].sum())
    put_oi = safe_float(puts["OpenInterest"].sum())
    pcr = put_oi / call_oi if call_oi else 0
    oi_columns = st.columns(3)
    oi_columns[0].metric("Call open interest", f"{call_oi:,.0f}")
    oi_columns[1].metric("Put open interest", f"{put_oi:,.0f}")
    oi_columns[2].metric("Put / call OI", f"{pcr:.2f}" if call_oi else "Unavailable", "Above 1 = more put OI")
    if "PreviousOpenInterest" in chain and chain["PreviousOpenInterest"].sum() > 0:
        call_delta = call_oi - safe_float(calls["PreviousOpenInterest"].sum())
        put_delta = put_oi - safe_float(puts["PreviousOpenInterest"].sum())
        st.caption(f"Change vs Upstox's prior OI value: calls {call_delta:+,.0f} · puts {put_delta:+,.0f}. Put/call OI compares total put OI with call OI; it is positioning context, not a direction guarantee.")

    if go is not None and not view.empty:
        oi_by_strike = view.pivot_table(index="Strike", columns="Option", values="OpenInterest", aggfunc="sum", fill_value=0).reset_index()
        oi_figure = go.Figure()
        for option_type, color in (("CE", "#20a779"), ("PE", "#e05b63")):
            if option_type in oi_by_strike:
                oi_figure.add_bar(x=oi_by_strike["Strike"], y=oi_by_strike[option_type], name=f"{option_type} OI", marker_color=color)
        dark_mode = st.session_state.get("dark_mode", False)
        fg, grid = ("#d7e0ea", "#334155") if dark_mode else ("#475569", "#e8edf2")
        oi_figure.update_layout(barmode="group", height=235, margin=dict(l=4, r=4, t=8, b=4),
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(color=fg, size=10), legend=dict(orientation="h", y=1.12),
                                xaxis_title="Strike", yaxis_title="Open interest")
        oi_figure.update_yaxes(showgrid=True, gridcolor=grid)
        st.plotly_chart(oi_figure, use_container_width=True, config={"displayModeBar": False})

    stream = None
    if start_live_stream:
        stream = start_live_stream(symbol, expiry, spot, chain)
        if stream["status"] == "CONNECTED":
            st.caption(f"Upstox WebSocket subscribed to {stream['contracts']} instruments; displayed tick values refresh every 2 seconds.")
        else:
            st.warning(f"Upstox option tick stream unavailable: {stream.get('error', stream['status'])}")

    scored_chain, fresh_option_ticks, fresh_option_keys = apply_recent_option_ticks(chain)

    learning = None
    if train_and_score:
        try:
            learning = train_and_score(symbol, expiry, spot, scored_chain)
            label = f"{learning['labeled_rows']} labeled contracts"
            if learning["status"] == "READY":
                st.caption(
                    f"Tick-trained 15-minute model: {label} across {learning.get('training_sessions', 0)}/30 market sessions | time-ordered holdout accuracy "
                    f"{learning['holdout_accuracy']:.1%} vs {learning['baseline_accuracy']:.1%} baseline | "
                    f"Brier {learning['holdout_brier']:.3f} vs {learning['baseline_brier']:.3f} baseline."
                )
            elif learning["status"] == "NO_VALIDATED_EDGE":
                st.warning(
                    f"The option model has {label} from the latest {learning.get('training_sessions', 0)}/30 market sessions, but did not beat the time-ordered baselines. "
                    "Strike ordering remains liquidity-based; no learned edge is claimed."
                )
            else:
                st.info(f"Tick-driven model is collecting outcomes: {label} across {learning.get('training_sessions', 0)}/30 market sessions. It starts scoring after enough 15-minute labels mature; until then it uses live liquidity rules.")
        except Exception as exc:
            st.warning(f"Option-learning storage is unavailable: {exc}")

    if rank_live_option_chain:
        direction = "UP" if (analysis or {}).get("signal") == "BUY_CALL" else "DOWN" if (analysis or {}).get("signal") == "BUY_PUT" else "NEUTRAL"
        ranked = rank_live_option_chain(chain, spot, ASSETS[symbol]["interval"], direction)
        if ranked["status"] == "AVAILABLE":
            contracts = ranked["contracts"].copy()
            if learning and learning["status"] == "READY":
                probability_by_index = pd.Series(learning["scores"], index=chain.index)
                contracts["ai_probability"] = probability_by_index.reindex(contracts.index)
                contracts = contracts.sort_values(["ai_probability", "score"], ascending=[False, False], na_position="last")
            st.subheader("AI-ranked live option contract" if learning and learning["status"] == "READY" else "Live liquidity reference")
            contract = contracts.iloc[0]
            strike = safe_float(contract["Strike"])
            option_type = str(contract["Option"])
            bid = safe_float(contract["Bid"])
            ask = safe_float(contract["Ask"])
            ltp = safe_float(contract.get("LTP", (bid + ask) / 2))
            entry_limit = ask
            target_premium = max(entry_limit * 1.35, ltp * 1.30)
            stop_premium = max(entry_limit * 0.65, 0.05)
            spread_pct = safe_float(contract.get("spread_pct", 0))

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Candidate option", f"{symbol} {strike:,.0f} {option_type}")
            c2.metric("Entry limit", f"₹{entry_limit:,.2f}", f"Bid ₹{bid:,.2f} | Ask ₹{ask:,.2f}")
            c3.metric("Target premium", f"₹{target_premium:,.2f}")
            c4.metric("Stop premium", f"₹{stop_premium:,.2f}", f"Spread {spread_pct:.2f}%")
            if learning and learning["status"] == "READY":
                st.success(
                    f"Top model-ranked candidate: BUY {option_type} | Strike {strike:,.0f} | "
                    f"Expiry {expiry} | Ask ₹{entry_limit:,.2f}. Verify fills and risk with your broker."
                )
            else:
                st.warning("Liquidity-ranked candidate only. The option model has not validated a predictive edge; treat this as WAIT, not a strike recommendation.")
            if learning and learning["status"] == "READY":
                st.caption(f"Model-estimated chance of a ≥1% premium gain in 15 minutes: {safe_float(contract.get('ai_probability')):.1%}. This is a historical estimate, not a calibrated guarantee.")

            st.subheader("Ranked liquid contracts")
            ranked_columns = ["Strike", "Option", "Bid", "Ask", "LTP", "OpenInterest", "Volume", "spread_pct", "score", "ai_probability"]
            st.dataframe(contracts[[c for c in ranked_columns if c in contracts.columns]], use_container_width=True, hide_index=True)
        elif ranked["status"] in {"NO_LIQUID_CONTRACT", "INVALID_CHAIN", "UNAVAILABLE"}:
            st.warning("No exact contract can be recommended until live CE/PE bid, ask, OI and volume are available.")

    spot_key = upstox_client.get_instrument_key(symbol) if upstox_client else None
    render_streaming_chain(symbol, chain, spot, spot_key, ASSETS[symbol]["interval"])
    return {"status": "AVAILABLE", "learning": learning, "chain": scored_chain,
            "fresh_option_ticks": fresh_option_ticks, "fresh_option_keys": fresh_option_keys,
            "stream": stream, "expiry": expiry}


@st.fragment(run_every="2s")
def render_confirmation_reasons(analysis, stream_result, symbol):
    st.subheader("Confirmation reasons")
    spot_key = upstox_client.get_instrument_key(symbol) if upstox_client else None
    tick = get_live_ticks([spot_key]).get(spot_key) if get_live_ticks and spot_key else None
    tick_time = tick.get("timestamp") if tick else None
    fresh_spot = tick_time is not None and (datetime.now(ZoneInfo("Asia/Kolkata")) - tick_time).total_seconds() <= 10
    if fresh_spot:
        st.success(f"Live underlying tick: ₹{safe_float(tick.get('price')):,.2f} at {tick_time.strftime('%H:%M:%S')} IST.")
    else:
        quote = analysis.get("quote") or {}
        quote_time = quote.get("timestamp")
        quote_time_label = quote_time.strftime("%H:%M:%S") if hasattr(quote_time, "strftime") else str(quote_time or "time unavailable")
        st.caption(f"No fresh underlying WebSocket tick for this view. Quote source: {quote.get('source', 'unavailable')} at {quote_time_label}; the reasons below use the latest available candles.")

    news = analysis.get("news_context") or {}
    learning = news.get("learning") or {}
    st.markdown("**Global news and sentiment**")
    if news.get("status") == "LIVE":
        n1, n2, n3 = st.columns(3)
        n1.metric("Headline pulse", news.get("sentiment_label", "MIXED / NEUTRAL"), f"score {safe_float(news.get('sentiment_score')):+.2f}")
        n2.metric("Recent headlines", int(news.get("headline_count", 0)))
        n3.metric("Event-risk share", f"{safe_float(news.get('event_risk')):.0%}")
        if learning.get("status") == "READY" and learning.get("probability_up") is not None:
            st.success(f"Validated news-aware 15-minute model: P(up) {safe_float(learning.get('probability_up')):.1%} · holdout accuracy {safe_float(learning.get('holdout_accuracy')):.1%}.")
        elif learning.get("status") == "READY":
            st.info("The news-aware model has passed its holdout check; a fresh directional probability is shown during live market hours.")
        else:
            st.info(f"News sentiment is being collected with forward price outcomes ({learning.get('labeled_rows', 0)}/{learning.get('required_rows', 300)} labels, {learning.get('training_sessions', 0)}/{learning.get('required_sessions', 30)} sessions). It will affect direction only after it beats the price-only holdout by the required margins.")
        st.caption(f"Source: {news.get('source', 'news feed')} · as of {news.get('as_of', 'time unavailable')} · sentiment is a headline-keyword score, not an LLM probability.")
        headline_rows = [{"Time": item.get("published", ""), "Headline": item.get("title", ""),
                          "Source": item.get("source", ""), "Tone": item.get("tone", "NEUTRAL"),
                          "Article": item.get("link", "")}
                         for item in news.get("headlines", [])[:8]]
        if headline_rows:
            st.dataframe(pd.DataFrame(headline_rows), use_container_width=True, hide_index=True,
                         column_config={"Article": st.column_config.LinkColumn("Article", display_text="Open")})
    else:
        st.warning("Global news feed unavailable or stale; no headline sentiment is included in this view.")

    st.markdown("**Price and model context from candles**")
    intelligence = analysis.get("intelligence") or {}
    timeframes = intelligence.get("timeframes", {})
    if timeframes:
        for timeframe, result in timeframes.items():
            trend = result.get("direction", "NEUTRAL")
            accuracy = safe_float(result.get("model_accuracy"))
            model_note = f"walk-forward accuracy {accuracy:.1%}" if accuracy > 0 else "no validated walk-forward score"
            model_status = result.get("model_status", "UNKNOWN")
            probability_text = f"P(up) {safe_float(result.get('probability_up'), .5):.1%}" if model_status in {"SUCCESS", "SUCCESS_PRETRAINED"} else "model probability unavailable"
            st.write(f"• {timeframe} candles through {result.get('as_of', 'timestamp unavailable')}: {trend}; RSI {safe_float(result.get('rsi'), 50):.1f}; {probability_text}; {model_note}.")
            pattern = result.get("candlestick_details") or {}
            pattern_name = pattern.get("current_pattern", result.get("candlestick", "UNAVAILABLE"))
            if pattern_name not in {"NO_PATTERN", "INSUFFICIENT_DATA", "UNAVAILABLE", "INVALID_OHLC", "ERROR"}:
                st.caption(f"{timeframe} candlestick: {pattern_name} · {pattern.get('trend_context', 'unknown')} prior trend · {pattern.get('confidence', 0)}/100 heuristic strength (not probability) · {pattern.get('signal', 'WAIT')} · {pattern.get('candle_status', 'latest candle')}")
    else:
        for reason in analysis.get("reasons", []) or ["No candle-based confirmation available."]:
            st.write("• " + reason)

    st.markdown("**Option model trained from live ticks**")
    learning = (stream_result or {}).get("learning")
    fresh_options = 0
    current_chain = (stream_result or {}).get("chain")
    current_spot = safe_float(tick.get("price")) if fresh_spot else safe_float(analysis.get("spot"))
    if current_chain is not None:
        current_chain, fresh_options, fresh_keys = apply_recent_option_ticks(current_chain)
    else:
        fresh_keys = set()
    if not learning:
        status = (stream_result or {}).get("status", "UNAVAILABLE")
        st.info(f"No live-stream option confirmation is available ({status.lower().replace('_', ' ')}).")
    elif learning.get("status") == "READY" and fresh_options:
        scores = score_live_chain(symbol, current_spot, current_chain) if score_live_chain else []
        if current_chain is not None and len(scores) == len(current_chain):
            scored = current_chain.copy()
            scored["model_probability"] = scores
            if fresh_keys and "InstrumentKey" in scored:
                scored = scored[scored["InstrumentKey"].astype(str).isin(fresh_keys)]
            parts = []
            for option_type, label in (("CE", "Call"), ("PE", "Put")):
                side = scored[(scored["Option"] == option_type) & scored["model_probability"].notna()]
                if not side.empty:
                    candidate = side.loc[side["model_probability"].idxmax()]
                    parts.append(f"best {label} estimate {safe_float(candidate['model_probability']):.1%} at {safe_float(candidate['Strike']):,.0f} {option_type}")
            if parts:
                st.write("• Validated 15-minute tick-trained model, re-scored every 2 seconds from fresh option ticks: " + "; ".join(parts) + ".")
                st.caption("Estimates are for a ≥1% option-premium gain over 15 minutes. They describe contract outcomes, not guaranteed market direction.")
            else:
                st.info("The tick-trained model is validated, but it has no scorable call/put contracts in the current chain.")
        else:
            st.info("The tick-trained model is validated, but fresh contract scores are unavailable for this chain.")
    elif learning.get("status") == "NO_VALIDATED_EDGE":
        st.warning(f"{learning.get('labeled_rows', 0)} tick-labeled outcomes are available, but the model did not beat both holdout baselines. No AI option confirmation is shown.")
    else:
        st.info(f"The option model is collecting tick outcomes ({learning.get('labeled_rows', 0)} labeled across {learning.get('training_sessions', 0)}/30 market sessions). It will only provide confirmation after enough outcomes mature and it beats the holdout baselines.")
    if learning and learning.get("status") == "READY" and not fresh_options:
        st.caption("The trained model is validated, but no recent option WebSocket ticks were available to score this view.")


@st.fragment(run_every="2s")
def render_price_chart(symbol, analysis):
    frames = dict(analysis.get("frames", {}))
    labels = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "daily": "1D"}
    selected = st.radio(
        "Chart timeframe", list(labels), format_func=lambda value: labels[value],
        horizontal=True, label_visibility="collapsed", key=f"chart_tf_{symbol}",
    )
    if selected not in frames or frames[selected].empty:
        interval = "1d" if selected == "daily" else selected
        days = 365 if selected == "daily" else 5 if selected.endswith("m") else 90
        raw = fetch_history(symbol, "1y" if selected == "daily" else "5d" if days == 5 else "3mo", interval)
        if raw is not None and not raw.empty:
            frames[selected] = add_indicators(raw)
    source = frames.get(selected)
    if source is None or source.empty:
        st.info(f"{labels[selected]} candles are unavailable from Upstox for this instrument.")
        return

    frame = source.tail(180).copy()
    spot_key = upstox_client.get_instrument_key(symbol) if upstox_client else None
    tick = get_live_ticks([spot_key]).get(spot_key) if get_live_ticks and spot_key else None
    tick_time = tick.get("timestamp") if tick else None
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    live_tick = tick_time is not None and (now - tick_time).total_seconds() <= 10
    candle_seconds = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "daily": 86400}[selected]
    try:
        latest_time = pd.Timestamp(frame.index[-1])
        latest_time = latest_time.tz_localize("Asia/Kolkata") if latest_time.tzinfo is None else latest_time.tz_convert("Asia/Kolkata")
        candle_is_current = (now - latest_time.to_pydatetime()).total_seconds() <= candle_seconds + 60
        if selected == "daily":
            candle_is_current = latest_time.date() == now.date()
    except Exception:
        candle_is_current = False
    live_overlay = bool(live_tick and candle_is_current)
    if live_overlay:
        last_index = frame.index[-1]
        live_price = safe_float(tick.get("price"))
        frame.at[last_index, "Close"] = live_price
        frame.at[last_index, "High"] = max(safe_float(frame.at[last_index, "High"]), live_price)
        frame.at[last_index, "Low"] = min(safe_float(frame.at[last_index, "Low"]), live_price)
        frame = add_indicators(frame)

    last = frame.iloc[-1]
    dark_mode = st.session_state.get("dark_mode", True)
    with st.container(key=f"chart-controls-{symbol}"):
        controls = st.columns(4, gap="small")
        show_ema9 = controls[0].checkbox("EMA 9", value=True, key=f"chart_ema9_{symbol}")
        show_ema21 = controls[1].checkbox("EMA 21", value=True, key=f"chart_ema21_{symbol}")
        show_volume = controls[2].checkbox("Volume", value=True, key=f"chart_volume_{symbol}")
        show_rsi = controls[3].checkbox("RSI", value=False, key=f"chart_rsi_{symbol}")

    support = resistance = None
    if calculate_support_resistance and {"High", "Low", "Close"}.issubset(frame.columns):
        levels = calculate_support_resistance(frame, window=min(20, len(frame)))
        support = safe_float(levels.get("support"))
        resistance = safe_float(levels.get("resistance"))
    quote = analysis.get("quote") or {}
    current_price = safe_float(tick.get("price")) if live_tick else safe_float(analysis.get("spot"))
    if current_price <= 0:
        current_price = safe_float(last["Close"])
    price_source = "LIVE STREAM" if live_tick else "LATEST QUOTE" if safe_float(analysis.get("spot")) > 0 else f"{labels[selected]} CLOSE"
    with st.container(border=True, key=f"last-price-{symbol}"):
        st.metric(f"{symbol} · Last price", f"₹{current_price:,.2f}" if current_price else "Unavailable", price_source)
        if live_tick:
            st.caption(f"Upstox tick received at {tick_time.strftime('%H:%M:%S')} IST")
        elif quote.get("timestamp"):
            quote_time = quote["timestamp"]
            st.caption(f"Latest quote from {quote.get('source', 'Upstox')} · {quote_time.strftime('%H:%M:%S') if hasattr(quote_time, 'strftime') else quote_time}")

    context = st.columns(3)
    context[0].metric("Support", f"₹{support:,.2f}" if support else "—", f"{(safe_float(last['Close']) / support - 1) * 100:+.2f}% from candle close" if support else None)
    context[1].metric("Resistance", f"₹{resistance:,.2f}" if resistance else "—", f"{(resistance / safe_float(last['Close']) - 1) * 100:+.2f}% above candle close" if resistance and safe_float(last['Close']) else None)
    context[2].metric("RSI (14)", f"{safe_float(last.get('rsi')):.1f}" if pd.notna(last.get("rsi")) else "—", "70 / 30 reference")
    st.caption(f"{labels[selected]} candles · {len(frame)} visible bars · {frame.index[0]} to {frame.index[-1]} · {source.attrs.get('source', 'Upstox candle history')}")
    if live_overlay:
        st.caption(f"● Live Upstox tick overlay · {tick_time.strftime('%H:%M:%S')} IST · latest candle {labels[selected]}")
    elif live_tick:
        st.caption(f"Live quote {tick_time.strftime('%H:%M:%S')} IST · candle data ends at {frame.index[-1]}, so the old candle was left unchanged")
    else:
        bar_time = frame.index[-1]
        st.caption(f"Latest {labels[selected]} candle: {bar_time} · waiting for a fresh tick to overlay")

    if go is None or make_subplots is None:
        st.line_chart(frame["Close"], height=360, color="#00a86b")
        return

    panel_rows = 1 + int(show_volume) + int(show_rsi)
    proportions = [0.66] + ([0.20] if show_volume else []) + ([0.14] if show_rsi else [])
    figure = make_subplots(rows=panel_rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                           row_heights=proportions, subplot_titles=("Price", *( (["Volume"] if show_volume else []) + (["RSI (14)"] if show_rsi else []) )))
    candle_colors = ["#20a779" if close >= open_ else "#e05b63" for open_, close in zip(frame["Open"], frame["Close"])]
    figure.add_trace(go.Candlestick(
        x=frame.index, open=frame["Open"], high=frame["High"], low=frame["Low"], close=frame["Close"],
        increasing_line_color="#20a779", decreasing_line_color="#e05b63", name=symbol,
    ), row=1, col=1)
    if show_ema9 and "ema9" in frame:
        figure.add_trace(go.Scatter(x=frame.index, y=frame["ema9"], name="EMA 9", mode="lines", line=dict(color="#f0aa45", width=1.3)), row=1, col=1)
    if show_ema21 and "ema21" in frame:
        figure.add_trace(go.Scatter(x=frame.index, y=frame["ema21"], name="EMA 21", mode="lines", line=dict(color="#4f9bfa", width=1.3)), row=1, col=1)
    if support:
        figure.add_hline(y=support, line_dash="dot", line_color="#20a779", annotation_text="Support", row=1, col=1)
    if resistance:
        figure.add_hline(y=resistance, line_dash="dot", line_color="#e0a443", annotation_text="Resistance", row=1, col=1)
    if live_tick:
        figure.add_hline(y=safe_float(tick.get("price")), line_dash="dash", line_color="#9b7bdb", annotation_text="LIVE PRICE", row=1, col=1)

    row_number = 2
    if show_volume:
        volume_values = frame["Volume"] if "Volume" in frame else pd.Series(0, index=frame.index)
        figure.add_trace(go.Bar(x=frame.index, y=volume_values, name="Volume", marker_color=candle_colors, opacity=0.72), row=row_number, col=1)
        row_number += 1
    if show_rsi:
        figure.add_trace(go.Scatter(x=frame.index, y=frame["rsi"], name="RSI 14", mode="lines", line=dict(color="#b783e6", width=1.4)), row=row_number, col=1)
        figure.add_hline(y=70, line_dash="dot", line_color="#e05b63", row=row_number, col=1)
        figure.add_hline(y=30, line_dash="dot", line_color="#20a779", row=row_number, col=1)
        figure.update_yaxes(range=[0, 100], row=row_number, col=1)

    fg, grid = ("#d7e0ea", "#334155") if dark_mode else ("#64748b", "#edf1f5")
    figure.update_layout(
        height=560 if show_volume and show_rsi else 480 if show_volume or show_rsi else 410,
        margin=dict(l=8, r=12, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=fg, size=11), hovermode="x unified", legend=dict(orientation="h", y=1.04),
        xaxis_rangeslider_visible=False,
    )
    figure.update_xaxes(showgrid=False, zeroline=False, showspikes=True, spikemode="across", spikesnap="cursor", rangeslider_visible=False)
    figure.update_yaxes(showgrid=True, gridcolor=grid, side="right", zeroline=False, showspikes=True, spikemode="across")
    figure.update_layout(xaxis=dict(rangeselector=dict(buttons=[
        dict(count=1, label="1D", step="day", stepmode="backward"),
        dict(count=5, label="5D", step="day", stepmode="backward"),
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=3, label="3M", step="month", stepmode="backward"),
        dict(step="all", label="All"),
    ], bgcolor="rgba(0,0,0,0)")))
    st.plotly_chart(figure, use_container_width=True, config={
        "displayModeBar": True, "displaylogo": False, "scrollZoom": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    })


st.markdown('<div class="upstox-header"><div class="upstox-title">India Market Decision Desk</div><div class="upstox-live">● LIVE WORKSPACE</div></div>', unsafe_allow_html=True)
st.caption("Market overview · AI signals · live option contracts")

index_names = list(ASSETS.keys())
if "selected_index_symbol" not in st.session_state or st.session_state.selected_index_symbol not in index_names:
    st.session_state.selected_index_symbol = "NIFTY"
if "upstox_mobile_instrument_selector" not in st.session_state:
    st.session_state.upstox_mobile_instrument_selector = st.session_state.selected_index_symbol

st.markdown("#### Market indices")
st.caption("Tap an index card to open it · swipe the row horizontally on mobile")
render_index_cards()

def index_label(name):
    asset = ASSETS[name]
    display_name = asset.get("name")
    if display_name:
        return f"{display_name} ({name})"
    return name

selected_index = st.selectbox(
    "Index / commodity",
    options=index_names,
    format_func=index_label,
    key="upstox_mobile_instrument_selector",
)
st.session_state.selected_index_symbol = selected_index
symbol = selected_index
asset_details = ASSETS[symbol]
st.markdown(f"### {asset_details.get('name', symbol)}")
st.caption(f"Category: {asset_details.get('category', 'NSE')} | Ticker: {asset_details['ticker']} | Strike step: ₹{asset_details['interval']}")
with st.sidebar:
    st.subheader("Appearance")
    st.toggle("Dark mode", key="dark_mode", help="Turn on the dark color theme")
    st.caption("Dark theme is on" if st.session_state.get("dark_mode", False) else "Light theme is on")
    st.divider()
    st.subheader("Market watch")
    st.caption("Use Index / commodity above to change the selected instrument.")

    if st.button("Refresh analysis", type="primary", key="refresh_india_analysis"):
        st.cache_data.clear()
        st.rerun()

    if st.button("Train / validate models (all Upstox history)", type="secondary", key="retrain_india_ai_models"):
        with st.spinner("Loading all available Upstox candle history and validating index models..."):
            try:
                retrain_result = retrain_index_ai_models(symbol)
                st.cache_data.clear()
                training_rows = []
                for trained_symbol, timeframes in retrain_result.get("indexes", {}).items():
                    for timeframe, metrics in timeframes.items():
                        training_rows.append({
                            "Index": trained_symbol,
                            "Timeframe": timeframe,
                            "Status": metrics.get("status", "UNKNOWN"),
                            "Market sessions": metrics.get("training_sessions", 0),
                            "Bars": metrics.get("rows", 0),
                            "Holdout": "—" if metrics.get("accuracy") is None else f"{metrics['accuracy']:.1f}%",
                            "Baseline": "—" if metrics.get("baseline_accuracy") is None else f"{metrics['baseline_accuracy']:.1f}%",
                            "Accuracy edge": "—" if metrics.get("accuracy_edge") is None else f"+{metrics['accuracy_edge']:.2f} pp",
                            "Brier": "—" if metrics.get("brier") is None else f"{metrics['brier']:.3f}",
                            "Baseline Brier": "—" if metrics.get("baseline_brier") is None else f"{metrics['baseline_brier']:.3f}",
                            "Brier gain": "—" if metrics.get("brier_gain") is None else f"{metrics['brier_gain']:.4f}",
                        })
                validated_count = sum(row["Status"] == "SUCCESS" for row in training_rows)
                if validated_count:
                    st.success(f"{validated_count} timeframe model(s) passed holdout validation")
                else:
                    st.warning("No model passed holdout validation. The app will not present an unvalidated model as predictive.")
                st.caption(f"Training window: all history available through Upstox V3 · source: {retrain_result.get('data_source', 'Upstox V3')} · completed {retrain_result.get('trained_at', 'just now')}")
                st.caption("A model is enabled only when it beats the strongest baseline by at least 1 percentage point in accuracy and 0.005 in Brier score.")
                if training_rows:
                    st.dataframe(pd.DataFrame(training_rows), use_container_width=True, hide_index=True)
            except subprocess.TimeoutExpired:
                st.error("AI retraining timed out. No live model was replaced automatically.")
            except Exception as exc:
                st.error(f"AI retraining failed: {str(exc)}")

    st.caption("AI is probabilistic. No model can guarantee 100% accuracy; signals require live bid/ask and risk controls.")

session_status, _ = market_session_status()
st.info(f"**Session:** {session_status}")

if ASSETS[symbol].get("category") == "MCX" and get_live_mcx_quote:
    mcx_quote_check = live_quote(symbol)
    if mcx_quote_check is None:
        st.error("Upstox V3 MCX commodity quote unavailable. Verify token permissions and the selected contract.")

analysis = analyze_direction(symbol)
trade = build_trade(symbol, analysis)

quote = analysis.get("quote") or {}
spot = safe_float(analysis.get("spot"))
source_label = str(quote.get("source", "Unavailable"))
source_type = str(quote.get("source_type", "UNKNOWN"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Live / latest spot", f"₹{spot:,.2f}" if spot else "Unavailable", f"{source_type}" if spot else None)
st.caption(f"Quote source: {source_label}")
c2.metric("Direction", analysis["signal"].replace("BUY_", ""))
c3.metric("Confidence", f"{analysis['confidence']}%")
c4.metric("Risk/Reward", f"{trade['risk_reward']:.2f}" if trade else "N/A")

with st.container(border=True, key="chart-and-ai-panel"):
    chart_left, chart_right = st.columns([3, 1])
    with chart_left:
        st.subheader("Price chart")
        render_price_chart(symbol, analysis)
    with chart_right:
        st.subheader("AI view")
        st.metric("Signal", analysis["signal"].replace("BUY_", ""))
        st.metric("Model confidence", f"{analysis['confidence']}%")
        if intelligence := analysis.get("intelligence"):
            st.caption(f"Data quality {intelligence['data_quality']['score']:.0f}% · {intelligence['agreement_count']} timeframe confirmations")

if analysis["signal"] == "BUY_CALL":
    st.success("**BULLISH SETUP — CONSIDER CALL**")
elif analysis["signal"] == "BUY_PUT":
    st.warning("**BEARISH SETUP — CONSIDER PUT**")
else:
    st.info("**WAIT — No sufficiently confirmed setup**")

if trade:
    p1, p2, p3 = st.columns(3)
    with p1:
        st.subheader("Contract")
        if ASSETS[symbol].get("category") == "MCX":
            st.metric("Instrument", f"{symbol} {trade['option']}")
        else:
            st.metric("Option", f"{symbol} {trade['strike']:,.0f} {trade['option']}")
        st.write(f"**Preferred underlying entry zone:** ₹{trade['underlying_entry']:,.2f}")
        st.write(f"**Time to enter:** after a 5-minute candle closes through confirmation, between {datetime.now().strftime('%H:%M')} and 14:45")
    with p2:
        st.subheader("Exit plan")
        st.write(f"**Underlying target:** ₹{trade['underlying_target']:,.2f}")
        st.write(f"**Underlying stop:** ₹{trade['underlying_stop']:,.2f}")
        if ASSETS[symbol].get("category") == "MCX":
            st.write("**Exit:** 25–35% of planned futures move, or immediately on trend reversal")
        else:
            st.write("**Premium exit:** 25–35% profit, or immediately on trend reversal")
    with p3:
        if ASSETS[symbol].get("category") == "MCX":
            st.subheader("MCX guidance")
            st.write("Use broker margin and contract expiry")
            st.write("Confirm lot size and exchange contract")
            st.write("Verify live bid/ask before entry")
        else:
            st.subheader("Premium estimate")
            st.write("Estimate unavailable — use broker bid/ask")
else:
    st.markdown("### No trade entry recommended")

st.divider()
st.subheader("AI option strike")
stream_result = chain_panel(symbol, analysis)

st.divider()
render_confirmation_reasons(analysis, stream_result, symbol)

intelligence = analysis.get("intelligence")
if intelligence:
    st.subheader("Decision intelligence")
    data_quality = intelligence["data_quality"]
    q1, q2, q3 = st.columns(3)
    q1.metric("Data quality", f"{data_quality['score']:.0f}%")
    q2.metric("Timeframe agreement", intelligence["agreement_count"])

    model_scores = [
        frame["model_accuracy"] * 100
        for frame in intelligence["timeframes"].values()
        if frame["model_accuracy"] > 0
    ]
    q3.metric("Holdout directional accuracy", f"{np.mean(model_scores):.1f}%" if model_scores else "Unavailable")

    timeframe_rows = []
    for name, frame in intelligence["timeframes"].items():
        timeframe_rows.append({
            "Timeframe": name,
            "Trend": frame["direction"],
            "RSI": round(frame["rsi"], 1),
            "Candlestick pattern": frame.get("candlestick", "UNAVAILABLE"),
            "CALL probability": f"{frame['probability_up'] * 100:.1f}%" if frame.get("model_status") in {"SUCCESS", "SUCCESS_PRETRAINED"} else "Unavailable",
            "Walk-forward accuracy": "Unavailable" if frame["model_accuracy"] <= 0 else f"{frame['model_accuracy'] * 100:.1f}%",
        })
    if timeframe_rows:
        st.dataframe(pd.DataFrame(timeframe_rows), use_container_width=True, hide_index=True)

    training_meta = load_training_metadata()
    trained_asset = training_meta.get("indexes", {}).get(symbol)
    if trained_asset:
        ai_trained_at = training_meta.get("trained_at", "Unavailable")
        st.caption(f"Last AI training: {ai_trained_at} · all available Upstox V3 history · {training_meta.get('data_source', 'Upstox V3')}")
        validated_timeframes = sum(metrics.get("status") == "SUCCESS" for metrics in trained_asset.values())
        if not validated_timeframes:
            st.warning("No all-history index model passed validation for this instrument. Model probabilities are withheld and the signal stays conservative.")
        metadata_rows = []
        for timeframe, metrics in trained_asset.items():
            metadata_rows.append({
                "Timeframe": timeframe,
                "Training status": metrics.get("status", "UNKNOWN"),
                "Market sessions": metrics.get("training_sessions", 0),
                "Holdout accuracy": "Unavailable" if metrics.get("accuracy") is None else f"{metrics['accuracy']:.2f}%",
                "Baseline accuracy": "Unavailable" if metrics.get("baseline_accuracy") is None else f"{metrics['baseline_accuracy']:.2f}%",
                "Accuracy edge": "Unavailable" if metrics.get("accuracy_edge") is None else f"+{metrics['accuracy_edge']:.2f} pp",
                "Brier / baseline": "Unavailable" if metrics.get("brier") is None else f"{metrics['brier']:.3f} / {metrics.get('baseline_brier', 0):.3f}",
                "Brier gain": "Unavailable" if metrics.get("brier_gain") is None else f"{metrics['brier_gain']:.4f}",
                "Training rows": metrics.get("rows", 0),
                "Training end": metrics.get("training_end", "Unavailable"),
            })
        if metadata_rows:
            st.dataframe(pd.DataFrame(metadata_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No saved rolling holdout metadata is available for this symbol.")


def calculate_move_trigger(analysis: dict):
    frames = analysis.get("frames", {})
    frame = frames.get("15m")
    if frame is None or len(frame) < 2:
        return {"status": "WAIT", "reason": "No 15-minute candle confirmation available"}

    latest = frame.iloc[-1]
    previous = frame.iloc[-2]
    close = safe_float(latest["Close"])
    prior_close = safe_float(previous["Close"])
    atr = safe_float(latest.get("atr", 0.0))
    move = close - prior_close
    threshold = max(atr * 0.25, abs(prior_close) * 0.0005)

    direction = "UP" if move > threshold else "DOWN" if move < -threshold else "WAIT"
    if direction == "WAIT":
        return {"status": "WAIT", "reason": f"15-minute move ₹{move:.2f} is below ₹{threshold:.2f} confirmation threshold", "move": move, "threshold": threshold}

    expected = "UP" if analysis.get("signal") == "BUY_CALL" else "DOWN" if analysis.get("signal") == "BUY_PUT" else "WAIT"
    if direction != expected:
        return {"status": "WAIT", "reason": "Latest 15-minute candle contradicts the higher-timeframe direction", "move": move, "threshold": threshold}

    return {"status": "ARMED", "reason": f"15-minute candle confirmed {direction} move of ₹{move:.2f}", "move": move, "threshold": threshold}

move_trigger = calculate_move_trigger(analysis)
if move_trigger["status"] == "ARMED":
    st.success(f"🟢 ENTRY TRIGGER ARMED — {move_trigger['reason']}")
else:
    st.warning(f"🟡 WAIT FOR CONFIRMATION — {move_trigger['reason']}")

dark_mode = st.session_state.get("dark_mode", False)
page_bg, card_bg, text_fg, muted_fg, border_color, header_bg = (
    ("#0b1220", "#111c2c", "#e5edf6", "#a9b7c8", "#263447", "rgba(11,18,32,.94)")
    if dark_mode else
    ("#f5f7f8", "#ffffff", "#18212f", "#687584", "#e7ebef", "rgba(245,247,248,.92)")
)
st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{ background:{page_bg}; color:{text_fg}; }}
[data-testid="stHeader"] {{ background:{header_bg}; }}
[data-testid="stToolbar"], div.stDeployButton {{ display:none !important; }}
[data-testid="stSidebar"] {{ background:{card_bg}; border-right:1px solid {border_color}; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color:{muted_fg}; }}
.block-container {{ max-width:1280px; padding-top:1.1rem; padding-bottom:3rem; }}
.upstox-header {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:.55rem; }}
.upstox-title {{ color:{text_fg}; font-size:1.55rem; font-weight:750; letter-spacing:-.03em; }}
.upstox-live {{ color:#008f68; font-size:.76rem; font-weight:700; border:1px solid #b9e8d6; background:#e8f8f0; border-radius:999px; padding:.3rem .7rem; }}
[data-testid="stMetric"] {{ background:{card_bg}; border:1px solid {border_color}; border-radius:14px; padding:14px 16px; box-shadow:0 3px 12px rgba(20,32,43,.035); }}
[data-testid="stMetricLabel"] {{ color:{muted_fg} !important; }}
[data-testid="stMetricValue"] {{ color:{text_fg} !important; font-weight:700; }}
[class*="st-key-last-price-"] [data-testid="stMetricValue"] {{ font-size:clamp(1.65rem, 5vw, 2.5rem) !important; line-height:1.15; white-space:normal; overflow-wrap:anywhere; }}
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {{ white-space:normal; overflow-wrap:anywhere; line-height:1.3; }}
[data-testid="stMetric"] {{ min-width:0; }}
[data-testid="stDataFrame"] {{ border:1px solid {border_color}; border-radius:12px; overflow:hidden; background:{card_bg}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:{border_color} !important; border-radius:16px !important; background:{card_bg}; padding:1rem; }}
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{ border-radius:10px; border-color:{border_color}; color:{text_fg}; background:{card_bg}; }}
div.stButton > button:hover {{ border-color:#00a86b; color:#008f68; }}
section[data-testid="stSidebar"] .block-container {{ padding-top:1.25rem; }}
h1, h2, h3, h4 {{ color:{text_fg} !important; letter-spacing:-.025em; }}
[data-testid="stCaptionContainer"] {{ color:{muted_fg}; }}
[data-testid="stSelectbox"] label, [data-testid="stRadio"] label, [data-testid="stCheckbox"] label {{ color:{muted_fg} !important; }}
[class*="st-key-market-index-cards"] button {{
  min-height:116px; height:100%; padding:14px; text-align:left !important; justify-content:flex-start; align-items:flex-start;
  white-space:normal; overflow-wrap:anywhere; border-radius:14px; scroll-snap-align:start;
  background:{card_bg} !important; color:{text_fg} !important; border-color:{border_color} !important;
}}
[class*="st-key-market-index-cards"] button[kind="primary"] {{ border:2px solid #00a86b !important; }}
[class*="st-key-market-index-cards"] button p {{ color:{text_fg} !important; }}
[class*="st-key-market-index-cards"] button p {{ width:100%; line-height:1.25; margin:.12rem 0; text-align:left !important; }}
[class*="st-key-market-index-cards"] button p:first-child {{ font-size:.86rem; font-weight:700; }}
[class*="st-key-market-index-cards"] button p:nth-child(2) {{ font-size:1.12rem; font-weight:750; letter-spacing:-.02em; }}
[class*="st-key-market-index-cards"] button p:nth-child(4) {{ font-size:.68rem; color:{muted_fg} !important; }}
@media (max-width: 768px) {{
  .block-container {{ width:100%; max-width:100%; padding:0.65rem 0.6rem 2rem; }}
  [data-testid="stHeader"] {{ display:none !important; }}
  [data-testid="stToolbar"], div.stDeployButton {{ display:none !important; }}
  .upstox-header {{ flex-wrap:wrap; gap:.35rem; }}
  .upstox-title {{ font-size:clamp(1.12rem, 5vw, 1.25rem); line-height:1.2; }}
  .upstox-live {{ font-size:.7rem; padding:.28rem .55rem; }}
  h1 {{ font-size:1.6rem !important; line-height:1.18; }}
  h2 {{ font-size:1.4rem !important; line-height:1.2; }}
  h3 {{ font-size:1.25rem !important; line-height:1.22; }}
  h4 {{ font-size:1.12rem !important; line-height:1.25; }}
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ font-size:.82rem !important; line-height:1.4; }}
  [data-testid="stMetricLabel"] {{ font-size:.8rem !important; }}
  [data-testid="stMetricDelta"] {{ font-size:.76rem !important; }}
  [data-testid="stSelectbox"] {{ width:100%; }}
  [data-testid="stSelectbox"] label, [data-testid="stSelectbox"] [data-baseweb="select"] {{ font-size:1rem !important; }}
  [data-testid="stSelectbox"] [data-baseweb="select"] > div {{ min-height:46px; }}
  div[data-testid="stHorizontalBlock"] {{ display:flex !important; flex-wrap:wrap !important; }}
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{ width:calc(50% - .5rem) !important; max-width:calc(50% - .5rem) !important; flex:1 1 calc(50% - .5rem) !important; min-width:calc(50% - .5rem) !important; }}
  [class*="st-key-market-index-cards"] [data-testid="stHorizontalBlock"] {{
    display:flex !important; flex-wrap:nowrap !important; overflow-x:auto !important; overflow-y:hidden !important;
    gap:.55rem; padding:0 .05rem .55rem; -webkit-overflow-scrolling:touch; overscroll-behavior-x:contain;
    scroll-snap-type:x mandatory; touch-action:pan-x;
  }}
  [class*="st-key-market-index-cards"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    width:clamp(104px, 29vw, 145px) !important; min-width:clamp(104px, 29vw, 145px) !important;
    max-width:clamp(104px, 29vw, 145px) !important; flex:0 0 clamp(104px, 29vw, 145px) !important;
  }}
  [class*="st-key-market-index-cards"] button {{ min-height:104px; padding:9px 8px; }}
  [class*="st-key-market-index-cards"] button p {{ margin:.08rem 0; }}
  [class*="st-key-market-index-cards"] button p:first-child {{ font-size:.8rem; }}
  [class*="st-key-market-index-cards"] button p:nth-child(2) {{ font-size:.9rem; }}
  [class*="st-key-market-index-cards"] button p:nth-child(3) {{ font-size:.74rem; }}
  [class*="st-key-market-index-cards"] button p:nth-child(4) {{ font-size:.72rem; }}
  [class*="st-key-market-index-cards"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar {{ height:3px; }}
  [class*="st-key-market-index-cards"] [data-testid="stHorizontalBlock"]::-webkit-scrollbar-thumb {{ background:{border_color}; border-radius:99px; }}
  [class*="st-key-chart-and-ai-panel"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"] {{ width:100% !important; flex:1 1 100% !important; min-width:100% !important; }}
  [class*="st-key-chart-controls-"] div[data-testid="stHorizontalBlock"] {{ flex-wrap:nowrap !important; gap:.2rem !important; }}
  [class*="st-key-chart-controls-"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{ width:25% !important; max-width:25% !important; min-width:0 !important; flex:0 0 25% !important; }}
  [data-testid="stMetric"] {{ padding:10px 11px; }}
  [data-testid="stMetricValue"] {{ font-size:clamp(1.1rem, 5vw, 1.35rem); white-space:normal; overflow-wrap:anywhere; line-height:1.2; }}
  [data-testid="stRadio"] [role="radiogroup"] {{ flex-wrap:nowrap !important; gap:.2rem; overflow-x:auto; overflow-y:hidden; justify-content:flex-start; -webkit-overflow-scrolling:touch; scrollbar-width:none; }}
  [data-testid="stRadio"] [role="radiogroup"]::-webkit-scrollbar {{ display:none; }}
  [data-testid="stRadio"] label {{ white-space:nowrap; flex:0 0 auto; min-height:44px; padding:0 .25rem; }}
  [data-testid="stRadio"] label p {{ color:{text_fg} !important; font-size:.85rem; font-weight:650; }}
  [data-testid="stRadio"] input, [data-testid="stCheckbox"] input {{ accent-color:#00a86b; }}
  [data-testid="stCheckbox"] label {{ min-height:42px; }}
  [data-testid="stCheckbox"] label p {{ color:{muted_fg} !important; font-size:.82rem; }}
  [data-testid="stDataFrame"] {{ max-width:100%; overflow-x:auto; }}
}}
</style>
""", unsafe_allow_html=True)
