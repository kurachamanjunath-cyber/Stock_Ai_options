import os
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import requests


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
    from analytics.greeks import calculate_greeks
except Exception:
    calculate_greeks = None

try:
    from analytics.intelligence import get_market_intelligence, rank_live_option_chain
except Exception:
    get_market_intelligence = None
    rank_live_option_chain = None

try:
    from analytics.live_global import get_live_investing_commodities_quote, get_live_global_quote
except Exception:
    get_live_investing_commodities_quote = None
    get_live_global_quote = None

try:
    from analytics.upstox_integration import get_upstox_available_indices
except Exception:
    get_upstox_available_indices = None

st.set_page_config(page_title="India NSE & MCX Decision Desk", layout="wide")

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


@st.cache_data(ttl=60, show_spinner=False)
def load_training_metadata():
    meta_path = os.path.join(PROJECT_DIR, "models", "training_meta.json")
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def retrain_index_ai_models(symbol=None):
    script_path = os.path.join(PROJECT_DIR, "train_index_models.py")
    if not os.path.isfile(script_path):
        raise RuntimeError(f"Training script not found: {script_path}")

    snapshot_path = None
    try:
        if symbol:
            live_analysis = analyze_direction(symbol)
            live_frames = {}
            for timeframe, frame in (live_analysis.get("frames") or {}).items():
                if frame is None or frame.empty:
                    continue
                rows = []
                for _, row in frame.tail(300).iterrows():
                    rows.append({
                        "Open": safe_float(row.get("Open", row.get("open"))),
                        "High": safe_float(row.get("High", row.get("high"))),
                        "Low": safe_float(row.get("Low", row.get("low"))),
                        "Close": safe_float(row.get("Close", row.get("close"))),
                        "Volume": safe_float(row.get("Volume", row.get("volume", 0))),
                    })
                if rows:
                    live_frames[timeframe] = rows

            if live_frames:
                snapshot = {
                    "symbol": symbol,
                    "quote": {
                        "price": safe_float((live_analysis.get("quote") or {}).get("price")),
                        "change_percent": safe_float((live_analysis.get("quote") or {}).get("change_percent")),
                        "source": str((live_analysis.get("quote") or {}).get("source", "Live/latest")),
                    },
                    "captured_at": datetime.now().isoformat(),
                    "frames": live_frames,
                }
                snapshot_file = tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", prefix="live_ai_", dir=PROJECT_DIR, delete=False,
                    encoding="utf-8",
                )
                json.dump(snapshot, snapshot_file)
                snapshot_file.close()
                snapshot_path = snapshot_file.name
    except Exception:
        snapshot_path = None

    python_executable = sys.executable or "/usr/bin/python3"
    environment = os.environ.copy()
    environment["PYTHONWARNINGS"] = "ignore"
    command = [python_executable, script_path]
    if snapshot_path:
        command.extend(["--live-snapshot", snapshot_path])

    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=600,
            env=environment,
        )
    finally:
        if snapshot_path:
            try:
                os.remove(snapshot_path)
            except Exception:
                pass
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
    if backend_url:
        try:
            response = requests.get(f"{backend_url}/api/history/{symbol}", timeout=5)
            if response.status_code == 200:
                payload = response.json()
                records = payload.get("records") or []
                if records:
                    frame = pd.DataFrame(records)
                    frame["DateTime"] = pd.to_datetime(frame["timestamp"])
                    frame = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                    frame = frame.set_index("DateTime").sort_index()
                    frame.attrs["source"] = "Upstox V3 historical candles"
                    return frame
        except Exception:
            pass

    if get_nse_index_history:
        try:
            frame = get_nse_index_history(symbol)
            if frame is not None and not frame.empty:
                return frame
        except Exception as exc:
            print(f"Direct Upstox history unavailable for {symbol}: {exc}")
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


def analyze_direction(symbol):
    frames = {}
    interval_map = [("15m", "5d", "15m"), ("1h", "3mo", "1h"), ("daily", "1y", "1d")]
    for name, period, interval in interval_map:
        raw = fetch_history(symbol, period, interval)
        if not raw.empty:
            frames[name] = add_indicators(raw)

    if not frames:
        return {"signal": "WAIT", "confidence": 0, "reasons": ["No market data available"], "spot": 0, "frames": frames}

    quote = live_quote(symbol)
    spot = safe_float((quote or {}).get("price"))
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

    session, open_now = market_session_status()

    if get_market_intelligence:
        timestamp = (quote or {}).get("timestamp")
        intelligence = get_market_intelligence(frames, spot, timestamp, symbol=symbol)
        signal = intelligence["signal"] if open_now else "WAIT"
        reasons = intelligence["reasons"] if intelligence["reasons"] else reasons
        return {
            "signal": signal,
            "confidence": intelligence["confidence"],
            "reasons": reasons[:10],
            "spot": spot,
            "frames": frames,
            "quote": quote,
            "session": session,
            "scores": scores,
            "intelligence": intelligence,
        }

    if not open_now:
        return {"signal": "WAIT", "confidence": 0, "reasons": [session, *reasons], "spot": spot, "frames": frames, "quote": quote, "session": session}

    dominant = "UP" if scores["UP"] > scores["DOWN"] else "DOWN" if scores["DOWN"] > scores["UP"] else "NEUTRAL"
    signal = "BUY_CALL" if dominant == "UP" and confidence >= 58 else "BUY_PUT" if dominant == "DOWN" and confidence >= 58 else "WAIT"

    return {"signal": signal, "confidence": round(confidence), "reasons": reasons[:6], "spot": spot, "frames": frames, "quote": quote, "session": session,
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

    premium_entry = premium_target = premium_stop = None
    if calculate_greeks:
        try:
            iv = 0.18
            years = 1 / 365
            g_entry = calculate_greeks(spot, strike, years, sigma=iv, option_type="call" if option_type == "CE" else "put")
            g_target = calculate_greeks(target, strike, years, sigma=iv, option_type="call" if option_type == "CE" else "put")
            g_stop = calculate_greeks(stop, strike, years, sigma=iv, option_type="call" if option_type == "CE" else "put")
            premium_entry = max(safe_float(g_entry.get("premium")), 0.05)
            premium_target = max(safe_float(g_target.get("premium")), premium_entry * 1.30)
            premium_stop = min(premium_entry * 0.70, max(safe_float(g_stop.get("premium")), premium_entry * 0.30))
        except Exception:
            pass

    if premium_entry is not None and premium_target is not None and premium_stop is not None:
        rr = (premium_target - premium_entry) / max(premium_entry - premium_stop, 0.01)
    else:
        rr = (target - spot) / max(spot - stop, 0.01)

    return {
        "symbol": symbol,
        "option": option_type,
        "strike": strike,
        "underlying_entry": underlying_entry,
        "underlying_target": target,
        "underlying_stop": stop,
        "premium_entry": premium_entry,
        "premium_target": premium_target,
        "premium_stop": premium_stop,
        "risk_reward": rr,
        "confidence": analysis["confidence"],
    }


def chain_panel(symbol, analysis=None):
    if ASSETS[symbol].get("category") == "MCX":
        st.subheader("MCX futures plan")
        st.caption("This is a futures-direction setup. Use the broker's MCX option chain if that contract has listed options; verify margin and expiry directly with the broker.")
        return

    if not get_nse_option_chain:
        st.caption("Live NSE option-chain module unavailable.")
        return
    result = get_nse_option_chain(symbol)
    if not result or result.get("chain") is None:
        st.info("Live NSE option chain unavailable. Using technical strike and premium estimates — verify in your broker before placing an order.")
        if result:
            st.caption(result.get("error", "No data"))
        return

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
    st.caption(f"Live spot: ₹{spot:,.2f} | Expiry: {expiry} | Source: NSE")

    if rank_live_option_chain:
        direction = "UP" if (analysis or {}).get("signal") == "BUY_CALL" else "DOWN" if (analysis or {}).get("signal") == "BUY_PUT" else "NEUTRAL"
        ranked = rank_live_option_chain(chain, spot, ASSETS[symbol]["interval"], direction)
        if ranked["status"] == "AVAILABLE":
            st.subheader("Exact live option contract")
            contract = ranked["contracts"].iloc[0]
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
            c1.metric("Take this option", f"{symbol} {strike:,.0f} {option_type}")
            c2.metric("Entry limit", f"₹{entry_limit:,.2f}", f"Bid ₹{bid:,.2f} | Ask ₹{ask:,.2f}")
            c3.metric("Target premium", f"₹{target_premium:,.2f}")
            c4.metric("Stop premium", f"₹{stop_premium:,.2f}", f"Spread {spread_pct:.2f}%")
            st.success(
                f"Recommended order: BUY {option_type} | Strike {strike:,.0f} | "
                f"Expiry {expiry} | Enter near ₹{entry_limit:,.2f} | "
                f"Target ₹{target_premium:,.2f} | Stop ₹{stop_premium:,.2f}."
            )

            st.subheader("Ranked liquid contracts")
            ranked_columns = ["Strike", "Option", "Bid", "Ask", "LTP", "OpenInterest", "Volume", "spread_pct", "score"]
            st.dataframe(ranked["contracts"][[c for c in ranked_columns if c in ranked["contracts"].columns]], use_container_width=True, hide_index=True)
        elif ranked["status"] in {"NO_LIQUID_CONTRACT", "INVALID_CHAIN", "UNAVAILABLE"}:
            st.warning("No exact contract can be recommended until live CE/PE bid, ask, OI and volume are available.")

    st.dataframe(view, use_container_width=True, hide_index=True)


st.markdown('<div class="upstox-header"><div class="upstox-title">India Market Decision Desk</div><div class="upstox-live">● LIVE WORKSPACE</div></div>', unsafe_allow_html=True)
st.caption("NSE/BSE indices and MCX futures • broker execution remains manual")

if "selected_index_symbol" not in st.session_state:
    st.session_state.selected_index_symbol = "NIFTY"

index_names = list(ASSETS.keys())
if st.session_state.selected_index_symbol not in index_names:
    st.session_state.selected_index_symbol = "NIFTY"

with st.sidebar:
    st.subheader("Market watch")
    category_filter = st.selectbox("Exchange", options=["All", "NSE", "BSE", "MCX"], index=0)
    filtered_names = [
        name for name in index_names
        if category_filter == "All" or ASSETS[name].get("category", "NSE") == category_filter
    ]
    if not filtered_names:
        filtered_names = index_names

    def index_label(name):
        asset = ASSETS[name]
        display_name = asset.get("name")
        if display_name:
            return f"{display_name} ({name})"
        return name

    current_index = st.session_state.selected_index_symbol
    if current_index not in filtered_names:
        current_index = filtered_names[0]
    selected_index = st.selectbox(
        "Search / select instrument",
        options=filtered_names,
        index=filtered_names.index(current_index),
        format_func=index_label,
        key="upstox_market_watch_selector",
    )
st.session_state.selected_index_symbol = selected_index
symbol = selected_index
st.success(f"Selected: **{symbol}**")

with st.sidebar:
    st.header("Index Details")
    st.write(f"**Selected:** {symbol}")
    instrument_category = ASSETS[symbol].get("category", "NSE")
    st.caption(f"Category: {instrument_category} | Ticker: {ASSETS[symbol]['ticker']} | Strike step: ₹{ASSETS[symbol]['interval']}")

    dhan_configured = bool(os.getenv("DHAN_API_KEY") and os.getenv("DHAN_CLIENT_ID"))
    st.subheader("Live stream")
    backend_url = os.getenv("STOCK_AI_BACKEND_URL", "").rstrip("/")
    if backend_url:
        st.success("Upstox V3 market backend configured")
    else:
        st.error("Upstox V3 market backend is not configured")

    if st.button("Refresh analysis", type="primary", key="refresh_india_analysis"):
        st.cache_data.clear()
        st.rerun()

    if st.button("Train / refresh AI models (live data)", type="secondary", key="retrain_india_ai_models"):
        with st.spinner("Collecting live frames and retraining rolling index models..."):
            try:
                retrain_result = retrain_index_ai_models(symbol)
                st.cache_data.clear()
                live_status = "Live data integrated" if retrain_result.get("live_data_integrated") else "Historical data only"
                st.success("AI models retrained successfully")
                st.caption(f"Completed: {retrain_result.get('trained_at', 'just now')} | {live_status}")
                st.rerun()
            except subprocess.TimeoutExpired:
                st.error("AI retraining timed out. No live model was replaced automatically.")
            except Exception as exc:
                st.error(f"AI retraining failed: {str(exc)}")

    st.caption("AI is probabilistic. No model can guarantee 100% accuracy; signals require live bid/ask and risk controls.")

session_status, is_open = market_session_status()
st.info(f"**Session:** {session_status}")

if ASSETS[symbol].get("category") == "MCX" and get_live_mcx_quote:
    mcx_quote_check = live_quote(symbol)
    if mcx_quote_check is None:
        st.error("Upstox V3 MCX commodity quote unavailable. Verify token permissions and the selected contract.")

analysis = analyze_direction(symbol)
trade = build_trade(symbol, analysis)

quote = analysis.get("quote") or {}
spot = safe_float(analysis.get("spot"))
change = safe_float(quote.get("change"))
change_pct = safe_float(quote.get("change_percent"))
source_label = str(quote.get("source", "Unavailable"))
source_type = str(quote.get("source_type", "UNKNOWN"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Live / latest spot", f"₹{spot:,.2f}" if spot else "Unavailable", f"{change_pct:+.2f}% | {source_type}" if spot else None)
st.caption(f"Quote source: {source_label}")
c2.metric("Direction", analysis["signal"].replace("BUY_", ""))
c3.metric("Confidence", f"{analysis['confidence']}%")
c4.metric("Risk/Reward", f"{trade['risk_reward']:.2f}" if trade else "N/A")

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
            if trade["premium_entry"]:
                st.write(f"Entry estimate: ₹{trade['premium_entry']:,.2f}")
                st.write(f"Target estimate: ₹{trade['premium_target']:,.2f}")
                st.write(f"Stop estimate: ₹{trade['premium_stop']:,.2f}")
            else:
                st.write("Estimate unavailable — use broker bid/ask")
else:
    st.markdown("### No trade entry recommended")

st.divider()
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Confirmation reasons")
    for reason in analysis.get("reasons", []) or ["No reason available"]:
        st.write("• " + reason)
with col_b:
    st.subheader("Mandatory risk rules")
    st.write("• Risk no more than 1% of capital on this trade")
    st.write("• Enter only inside market hours and with liquid bid/ask")
    st.write("• Avoid entries in the final 30 minutes unless specifically expiry trading")
    st.write("• Exit same day; do not promise or hold through uncertain overnight risk")

st.divider()
chain_panel(symbol, analysis)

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
            "CALL probability": f"{frame['probability_up'] * 100:.1f}%",
            "Walk-forward accuracy": "Unavailable" if frame["model_accuracy"] <= 0 else f"{frame['model_accuracy'] * 100:.1f}%",
        })
    if timeframe_rows:
        st.dataframe(pd.DataFrame(timeframe_rows), use_container_width=True, hide_index=True)

    training_meta = load_training_metadata()
    trained_asset = training_meta.get("indexes", {}).get(symbol)
    if trained_asset:
        ai_trained_at = training_meta.get("trained_at", "Unavailable")
        st.caption(f"Last AI training: {ai_trained_at}")
        metadata_rows = []
        for timeframe, metrics in trained_asset.items():
            metadata_rows.append({
                "Timeframe": timeframe,
                "Training status": metrics.get("status", "UNKNOWN"),
                "Rolling holdout accuracy": "Unavailable" if metrics.get("accuracy") is None else f"{metrics['accuracy']:.2f}%",
                "Training rows": metrics.get("rows", 0),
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

st.markdown("""
<style>
:root { --upstox-blue:#387ed1; --upstox-green:#00a991; --upstox-red:#df514b; --surface:#111827; --card:#18212f; }
[data-testid="stAppViewContainer"] { background: linear-gradient(180deg,#0b1220 0%,#101827 100%); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#121927; border-right:1px solid #263244; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#cbd5e1; }
.block-container { max-width:1450px; padding-top:1.5rem; padding-bottom:3rem; }
.upstox-header { display:flex; align-items:center; justify-content:space-between; margin-bottom:.55rem; }
.upstox-title { color:#f8fafc; font-size:1.55rem; font-weight:750; letter-spacing:-.02em; }
.upstox-live { color:#67d7c7; font-size:.78rem; font-weight:700; border:1px solid #24685f; background:#102820; border-radius:999px; padding:.28rem .65rem; }
[data-testid="stMetric"] { background:var(--card); border:1px solid #263244; border-radius:12px; padding:14px 16px; box-shadow:0 8px 24px rgba(0,0,0,.12); }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#f8fafc !important; }
[data-testid="stDataFrame"] { border:1px solid #263244; border-radius:10px; overflow:hidden; }
.stTabs [data-baseweb="tab"] { color:#a9b4c2; }
.stTabs [aria-selected="true"] { color:#69a4ff; border-bottom-color:#387ed1; }
div.stButton > button, div[data-testid="stFormSubmitButton"] > button { border-radius:8px; }
section[data-testid="stSidebar"] .block-container { padding-top:1.25rem; }
@media (max-width: 768px) {
  .block-container { padding:0.75rem 0.75rem 2rem 0.75rem; }
  .upstox-title { font-size:1.25rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
  [data-testid="stHorizontalBlock"] [data-testid="column"] { width:50% !important; flex:1 1 50% !important; min-width:50% !important; }
  [data-testid="stMetric"] { padding:10px; }
  [data-testid="stMetricValue"] { font-size:1.25rem; }
}
@media (max-width: 430px) {
  [data-testid="stHorizontalBlock"] [data-testid="column"] { width:100% !important; flex:1 1 100% !important; min-width:100% !important; }
}
</style>
""", unsafe_allow_html=True)
