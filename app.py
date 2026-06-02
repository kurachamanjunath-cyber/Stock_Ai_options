import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import ta
from typing import Dict, Iterable, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import warnings
import json
import queue
import threading
import os

try:
    import websocket
except ImportError:
    websocket = None

warnings.filterwarnings('ignore')

# Import analytics modules
try:
    from analytics.greeks import calculate_greeks, estimate_atm_strike, calculate_breakeven_points
    from analytics.sentiment import analyze_news_sentiment, sentiment_to_signal
    from analytics.volume_detector import detect_volume_anomaly
    from analytics.predictor import predict_options_entry_target, calculate_multi_factor_score
    from analytics.candlestick_patterns import detect_candlestick_patterns, calculate_support_resistance
    from analytics.intraday_options import recommend_intraday_options, get_intraday_price_targets
    from analytics.mcx_live import get_live_mcx_quote
    from analytics.live_nse import get_live_nse_quote, get_nse_index_history
    from analytics.live_global import get_live_global_quote
    from analytics.target_price_forecast import FORECAST_INTERVALS, build_target_price_forecast
    from analytics.online_correction import (
        train_corrections_from_csv,
        load_corrections,
        apply_correction,
    )
    from analytics.retrainer import train_residual_models, load_residual_model
    import joblib
except ImportError as e:
    st.error(f"Analytics module error: {e}. Please ensure all files in analytics/ directory are created.")
    st.stop()

st.set_page_config(page_title="Advanced Intraday Options Predictor", layout="wide")

# ============ CONFIGURATION ============

st.title("📊 Advanced INTRADAY Options Predictor")
st.markdown("**INTRADAY CALL/PUT Signals → Today's Entry & Target Prices for MCX Commodities, NSE Indices & Global Futures**")
st.markdown(
    """
    <style>
    /* Keep live forecast values visible while Streamlit refreshes fragments. */
    [data-testid="stApp"][data-test-script-state="running"] [data-testid="stElementContainer"],
    [data-testid="stApp"][data-test-script-state="running"] [data-testid="stVerticalBlock"],
    [data-testid="stApp"][data-test-script-state="running"] [data-testid="stDataFrame"],
    [data-testid="stApp"] [class*="stale"],
    [data-testid="stApp"] [class*="Stale"],
    .stale-element {
        opacity: 1 !important;
        filter: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ASSETS = {
    "🇮🇳 MCX Commodities": {
        "MCXGOLD": ("Gold (MCX India)", "₹", "GC=F"),
        "MCXSILVER": ("Silver (MCX India)", "₹", "SI=F"),
        "MCXNATURALGAS": ("Natural Gas (MCX India)", "₹", "NG=F"),
        "MCXCRUDE": ("Crude Oil (MCX India)", "₹", "CL=F"),
        "MCXCOPPER": ("Copper (MCX India)", "₹", "HG=F"),
        "MCXZINC": ("Zinc (MCX India)", "₹", "ZW=F"),
        "MCXLEAD": ("Lead (MCX India)", "₹", "LD=F"),
    },
    "📊 NSE Index Options": {
        "NIFTY": ("NIFTY 50 Index", "₹", "^NSEI"),
        "SENSEX": ("SENSEX Index", "₹", "^BSESN"),
        "BANKNIFTY": ("BANK NIFTY Index", "₹", "^NSEBANK"),
    },
    "🌍 Global Futures": {
        "GC=F": ("Gold Futures (Global)", "$", "GC=F"),
        "CL=F": ("Crude Oil Futures (Global)", "$", "CL=F"),
        "SI=F": ("Silver Futures (Global)", "$", "SI=F"),
        "NG=F": ("Natural Gas Futures (Global)", "$", "NG=F"),
    }
}

INDEX_OPTION_ASSETS = ["NIFTY", "SENSEX", "BANKNIFTY"]

STRIKE_INTERVALS = {
    "MCXGOLD": 100.0,
    "MCXSILVER": 100.0,
    "MCXNATURALGAS": 5.0,
    "MCXCRUDE": 50.0,
    "MCXCOPPER": 5.0,
    "MCXZINC": 1.0,
    "MCXLEAD": 1.0,
    "NIFTY": 50.0,
    "SENSEX": 100.0,
    "BANKNIFTY": 100.0,
    "GC=F": 10.0,
    "CL=F": 1.0,
    "SI=F": 0.5,
    "NG=F": 0.05,
    "HG=F": 0.05,
}


def get_default_strike_interval(asset_key: str, current_price: float = None) -> float:
    """Return an asset-appropriate strike step for options estimates."""
    if asset_key in STRIKE_INTERVALS:
        return STRIKE_INTERVALS[asset_key]
    if current_price and current_price < 10:
        return 0.05
    if current_price and current_price < 100:
        return 1.0
    return 100.0


def get_strike_input_step(strike_interval_value: float) -> float:
    if strike_interval_value < 1:
        return 0.01
    if strike_interval_value < 10:
        return 0.5
    return 50.0


def format_strike_value(value: float, currency_symbol: str) -> str:
    try:
        precision = 2 if abs(float(value)) < 100 else 0
        return f"{currency_symbol}{float(value):,.{precision}f}"
    except Exception:
        return f"{currency_symbol}0.00"


def _initialize_ws_client(asset_name: str, yf_ticker: str):
    if websocket is None:
        return

    if "wsq" not in st.session_state:
        st.session_state.wsq = queue.Queue()
        st.session_state.ws_live_data = {}

    if "ws_thread" in st.session_state and st.session_state.ws_thread is not None:
        if st.session_state.ws_thread.is_alive():
            return

    def on_message(ws, message):
        try:
            payload = json.loads(message)
            st.session_state.wsq.put(payload)
        except Exception:
            st.session_state.wsq.put({"raw": message})

    def on_open(ws):
        # Subscribe to the selected instrument for live streaming
        if asset_name.startswith("MCX"):
            subscribe = [f"mcx:{asset_name}"]
        elif asset_name in ["NIFTY", "SENSEX", "BANKNIFTY"]:
            subscribe = [f"nse:{asset_name}"]
        else:
            subscribe = [f"global:{yf_ticker}"]

        ws.send(json.dumps({"subscribe": subscribe, "interval": 1.0}))

    def run_ws():
        while True:
            try:
                ws = websocket.WebSocketApp(
                    "ws://127.0.0.1:8000/ws",
                    on_message=on_message,
                    on_open=on_open,
                )
                ws.run_forever()
            except Exception:
                time.sleep(5)

    st.session_state.ws_thread = threading.Thread(target=run_ws, daemon=True)
    st.session_state.ws_thread.start()


def _drain_ws_queue():
    if "wsq" not in st.session_state:
        return
    while True:
        try:
            item = st.session_state.wsq.get_nowait()
            if isinstance(item, dict) and item.get("type") == "update":
                st.session_state.ws_live_data.update(item.get("data", {}))
            elif isinstance(item, dict):
                st.session_state.ws_live_data.update(item)
        except queue.Empty:
            break


def _residual_model_path(asset_key: str) -> str:
    return os.path.join('.', 'models', f"{asset_key}_residual.joblib")


def _initialize_retrain_worker() -> None:
    if "retrain_queue" not in st.session_state:
        st.session_state.retrain_queue = queue.Queue(maxsize=1)
        st.session_state.retrain_status = "idle"
        st.session_state.last_retrain_time = None

    if "retrain_thread" in st.session_state and st.session_state.retrain_thread is not None:
        if st.session_state.retrain_thread.is_alive():
            return

    def _retrain_worker():
        while True:
            job = None
            try:
                job = st.session_state.retrain_queue.get()
                if not job:
                    continue
                st.session_state.retrain_status = "running"
                st.session_state.last_retrain_time = datetime.now().isoformat()
                completed_file = job.get("completed_file")
                asset_map = job.get("asset_map")
                fetch_fn = job.get("fetch_fn")

                trained = train_residual_models(
                    completed_file,
                    asset_map,
                    fetch_fn,
                    out_dir='models',
                )

                if trained:
                    st.session_state.retrain_status = f"trained {len(trained)} model(s)"
                else:
                    st.session_state.retrain_status = "no retrain completed"
            except Exception:
                st.session_state.retrain_status = "retrain failed"
                time.sleep(5)
            finally:
                if job is not None:
                    try:
                        st.session_state.retrain_queue.task_done()
                    except Exception:
                        pass

    st.session_state.retrain_thread = threading.Thread(target=_retrain_worker, daemon=True)
    st.session_state.retrain_thread.start()


def _enqueue_retrain_request(completed_file: str, asset_map: dict, fetch_fn) -> None:
    if not st.session_state.get('enable_retrain'):
        return
    _initialize_retrain_worker()
    queue_obj = st.session_state.retrain_queue
    if queue_obj.full():
        return
    try:
        queue_obj.put_nowait({
            'completed_file': completed_file,
            'asset_map': asset_map,
            'fetch_fn': fetch_fn,
        })
    except queue.Full:
        pass


def _enqueue_retrain_for_trade_signal(
    completed_file: str,
    asset_map: dict,
    fetch_fn,
    intraday_rec: Optional[dict] = None,
) -> None:
    if not st.session_state.get('enable_retrain'):
        return
    if not st.session_state.get('enable_signal_retrain'):
        return
    if not intraday_rec:
        return
    if intraday_rec.get('today_trades') or intraday_rec.get('signal') in ["BUY_CALL", "BUY_PUT"]:
        _enqueue_retrain_request(completed_file, asset_map, fetch_fn)


def _apply_saved_residual_bias(
    asset_key: str,
    forecast_history: pd.DataFrame,
    close_col: str,
    forecast_result: dict,
    raw_model_base_price: float,
) -> None:
    model_path = _residual_model_path(asset_key)
    model = load_residual_model(model_path)
    if model is None:
        return
    try:
        from analytics.target_price_forecast import _feature_frame
        feats = _feature_frame(forecast_history, close_col).iloc[-1].fillna(0.0).values
        last_forecast = float(forecast_result['rows'][-1].get('Forecast Expected Price', 0.0))
        X = np.concatenate([feats, [last_forecast]])
        pred_res = float(model.predict([X])[0])
        if raw_model_base_price > 0:
            st.session_state['forecast_bias'][asset_key] = pred_res / raw_model_base_price
            save_forecast_bias(st.session_state['forecast_bias'])
    except Exception:
        pass


def _get_ws_quote(kind: str, symbol: str):
    if "ws_live_data" not in st.session_state:
        return None
    return st.session_state.ws_live_data.get(f"{kind.upper()}:{symbol}")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    st.markdown("---")
    
    # Asset category selector
    category = st.selectbox("📂 Select Asset Category", list(ASSETS.keys()), key="asset_category")
    asset_name = st.selectbox(
        "🎯 Select Asset",
        list(ASSETS[category].keys()),
        format_func=lambda x: ASSETS[category][x][0],
        key="selected_asset",
    )
    
    display_name, currency, yf_ticker = ASSETS[category][asset_name]
    
    st.markdown("---")
    period = "3mo"  # Fixed historical window for AI background forecasting
    
    st.markdown("---")
    st.info("📊 **Mode**: INTRADAY OPTIONS ONLY\nFocused on today's trading signals based on live candlestick patterns.")
    st.markdown(f"**Display Name:** {display_name}")
    st.markdown(f"**Currency:** {currency}")
    st.markdown(f"**Yahoo Ticker:** {yf_ticker}")

    target_forecast_refresh = st.toggle(
        "🎯 Refresh target forecasts every 1s",
        value=True,
        help="Refreshes the separate target-price forecast tab every second for all commodities.",
        key="refresh_target_forecast",
    )
    
    if asset_name.startswith("MCX"):
        mcx_live_refresh = st.toggle(
            "🔄 Refresh MCX live data every 1s",
            value=True,
            help="Polls the official MCX market-watch source every second while an MCX commodity is selected."
        )
        nse_live_refresh = False
        global_live_refresh = False
        st.info("📌 **MCX DATA**: Using official MCX market-watch prices first; yfinance is fallback/history.")
    elif asset_name in ["NIFTY", "SENSEX", "BANKNIFTY"]:
        nse_live_refresh = st.toggle(
            "🔄 Refresh NSE live data every 1s",
            value=True,
            help="Polls NSE live data every second for real-time Indian index prices."
        )
        mcx_live_refresh = False
        global_live_refresh = False
        st.info("📌 **NSE DATA**: Using NSE live API with yfinance fallback for real-time index data.")
    elif asset_name in ["GC=F", "CL=F", "SI=F", "NG=F", "HG=F", "ZW=F", "ZS=F"]:
        global_live_refresh = st.toggle(
            "🔄 Refresh Global live data every 1s",
            value=True,
            help="Polls global futures data every second for real-time international prices."
        )
        mcx_live_refresh = False
        nse_live_refresh = False
        st.info("📌 **GLOBAL DATA**: Using Investing.com commodities first with yfinance fallback.")
    else:
        mcx_live_refresh = False
        nse_live_refresh = False
        global_live_refresh = False

    # Per-asset online bias correction (updated from completed forecast validation)
    FORECAST_BIAS_FILE = os.path.join('.', '.forecast_bias.json')

    def load_forecast_bias() -> dict:
        try:
            if os.path.exists(FORECAST_BIAS_FILE):
                with open(FORECAST_BIAS_FILE, 'r') as f:
                    return json.load(f) or {}
        except Exception:
            pass
        return {}

    def save_forecast_bias(bias: dict) -> None:
        try:
            with open(FORECAST_BIAS_FILE, 'w') as f:
                json.dump(bias, f)
        except Exception:
            pass

    if "forecast_bias" not in st.session_state:
        st.session_state["forecast_bias"] = load_forecast_bias()

    COMPLETED_OUTCOMES_FILE = os.path.join('.', '.completed_outcomes.csv')

    enable_retrain = st.checkbox(
        "Enable incremental retraining (opt-in)",
        value=True,
        help="Collect completed outcomes and train per-asset residual models periodically for live option setups.",
        key="enable_retrain",
    )
    enable_signal_retrain = st.checkbox(
        "Auto train when intraday trade signal appears",
        value=True,
        help="Only enqueue background model retraining after a new intraday BUY/SELL signal is generated.",
        key="enable_signal_retrain",
    )
    if enable_retrain:
        _initialize_retrain_worker()

    retrain_status = st.session_state.get("retrain_status", "idle")
    last_retrain_time = st.session_state.get("last_retrain_time")
    status_text = f"Background retrain: {retrain_status}"
    if last_retrain_time:
        status_text += f" (last updated {last_retrain_time})"
    st.caption(status_text)
    
    # Option pricing parameters
    st.markdown("---")
    st.subheader("⚡ Options Parameters")
    default_strike_interval = get_default_strike_interval(asset_name)
    strike_interval = default_strike_interval
    st.markdown(
        f"Strike interval is fixed for the selected asset at {default_strike_interval} and is used internally for option level estimates."
    )
    
    # Fixed for intraday trading
    days_to_expiry = 1  # Intraday expiry (same day)

    # Start WebSocket live streaming for selected instrument
    _initialize_ws_client(asset_name, yf_ticker)

    # Live refresh is handled through Streamlit reruns and refresh fragments.

# ============ DATA FETCHING & PROCESSING ============

@st.cache_data(ttl=300)
def fetch_data(ticker, period):
    """
    Fetch historical data from yfinance.
    
    Args:
        ticker: Symbol ticker
        period: Time period
    
    Returns:
        DataFrame with OHLCV data
    """
    try:
        data = yf.download(ticker, period=period, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data.columns = data.columns.str.strip().str.title()
        return data
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None


def fetch_live_mcx_quote(asset_name: str):
    """Fetch a fresh MCX quote from the official market-watch source."""
    _drain_ws_queue()
    ws_quote = _get_ws_quote("mcx", asset_name)
    if ws_quote and ws_quote.get("price") is not None:
        return ws_quote

    try:
        return get_live_mcx_quote(asset_name)
    except Exception as e:
        return {"error": str(e), "source": "MCX market watch"}


def apply_live_mcx_quote(data: pd.DataFrame, quote: dict) -> pd.DataFrame:
    """Patch the latest candle with the latest MCX market-watch quote."""
    if not quote or quote.get("price") is None:
        return data

    updated = data.copy()
    last_idx = updated.index[-1]
    price = float(quote["price"])

    updated.at[last_idx, "Close"] = price
    if "Open" in updated.columns and quote.get("open") is not None:
        updated.at[last_idx, "Open"] = float(quote["open"])
    if "High" in updated.columns:
        quote_high = float(quote["high"]) if quote.get("high") is not None else price
        updated.at[last_idx, "High"] = max(quote_high, price)
    if "Low" in updated.columns:
        quote_low = float(quote["low"]) if quote.get("low") is not None else price
        updated.at[last_idx, "Low"] = min(quote_low, price)
    if "Volume" in updated.columns and quote.get("volume") is not None:
        updated.at[last_idx, "Volume"] = float(quote["volume"])

    return updated


def fetch_live_nse_quote(asset_name: str):
    """Fetch a fresh NSE index quote."""
    _drain_ws_queue()
    ws_quote = _get_ws_quote("nse", asset_name)
    if ws_quote and ws_quote.get("price") is not None:
        return ws_quote

    try:
        return get_live_nse_quote(asset_name)
    except Exception as e:
        return {"error": str(e), "source": "NSE API"}

def fetch_live_global_quote(asset_name: str):
    """Fetch a fresh global futures quote."""
    _drain_ws_queue()
    ws_quote = _get_ws_quote("global", asset_name)
    if ws_quote and ws_quote.get("price") is not None:
        return ws_quote

    try:
        return get_live_global_quote(asset_name)
    except Exception as e:
        return {"error": str(e), "source": "Global API"}


def apply_live_nse_quote(data: pd.DataFrame, quote: dict) -> pd.DataFrame:
    """Patch the latest candle with the latest NSE live quote."""
    if not quote or quote.get("price") is None:
        return data

    updated = data.copy()
    last_idx = updated.index[-1]
    price = float(quote["price"])

    updated.at[last_idx, "Close"] = price
    if "Open" in updated.columns and quote.get("open") is not None:
        updated.at[last_idx, "Open"] = float(quote["open"])
    if "High" in updated.columns:
        quote_high = float(quote["high"]) if quote.get("high") is not None else price
        updated.at[last_idx, "High"] = max(quote_high, price)
    if "Low" in updated.columns:
        quote_low = float(quote["low"]) if quote.get("low") is not None else price
        updated.at[last_idx, "Low"] = min(quote_low, price)
    if "Volume" in updated.columns and quote.get("volume") is not None:
        updated.at[last_idx, "Volume"] = float(quote["volume"])

    return updated

def apply_live_global_quote(data: pd.DataFrame, quote: dict) -> pd.DataFrame:
    """Patch the latest candle with the latest global futures quote."""
    if not quote or quote.get("price") is None:
        return data

    updated = data.copy()
    last_idx = updated.index[-1]
    price = float(quote["price"])

    updated.at[last_idx, "Close"] = price
    if "Open" in updated.columns and quote.get("open") is not None:
        updated.at[last_idx, "Open"] = float(quote["open"])
    if "High" in updated.columns:
        quote_high = float(quote["high"]) if quote.get("high") is not None else price
        updated.at[last_idx, "High"] = max(quote_high, price)
    if "Low" in updated.columns:
        quote_low = float(quote["low"]) if quote.get("low") is not None else price
        updated.at[last_idx, "Low"] = min(quote_low, price)
    if "Volume" in updated.columns and quote.get("volume") is not None:
        updated.at[last_idx, "Volume"] = float(quote["volume"])

    return updated


TARGET_FORECAST_ASSETS = {
    **ASSETS["🇮🇳 MCX Commodities"],
    **ASSETS["📊 NSE Index Options"],
    **ASSETS["🌍 Global Futures"],
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_forecast_history(yf_ticker: str, asset_key: str) -> pd.DataFrame:
    """Fetch short intraday candles for the fixed target-price forecast tab."""
    try:
        if yf_ticker == "LD=F":
            return pd.DataFrame()

        if asset_key in ["NIFTY", "BANKNIFTY"]:
            nse_history = get_nse_index_history(asset_key)
            if nse_history is not None and not nse_history.empty:
                return nse_history.tail(240)

        history = yf.download(
            yf_ticker,
            period="5d",
            interval="5m",
            progress=False,
            threads=False,
        )
        if history.empty:
            history = yf.download(
                yf_ticker,
                period="2d",
                interval="5m",
                progress=False,
                threads=False,
            )
        if history.empty:
            history = yf.download(
                yf_ticker,
                period="1mo",
                interval="15m",
                progress=False,
                threads=False,
            )

        if isinstance(history.columns, pd.MultiIndex):
            history.columns = history.columns.get_level_values(0)
        history.columns = history.columns.str.strip().str.title()

        return history.tail(240)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def add_forecast_indicators(history: pd.DataFrame, close_col_name: str = "Close") -> pd.DataFrame:
    """Add the indicators used by the target-price forecast engine."""
    if history.empty or close_col_name not in history.columns:
        return history

    enriched = history.copy()
    try:
        enriched["SMA_10"] = ta.trend.sma_indicator(enriched[close_col_name], window=10)
        enriched["SMA_20"] = ta.trend.sma_indicator(enriched[close_col_name], window=20)
        enriched["RSI_14"] = ta.momentum.rsi(enriched[close_col_name], window=14)
        macd_calc = ta.trend.MACD(enriched[close_col_name])
        enriched["MACD"] = macd_calc.macd()
        enriched["MACD_Signal"] = macd_calc.macd_signal()
        enriched["ATR"] = ta.volatility.average_true_range(
            enriched["High"],
            enriched["Low"],
            enriched[close_col_name],
        )
        if "Volume" in enriched.columns:
            enriched["Volume_SMA"] = enriched["Volume"].rolling(window=20).mean()
            enriched["Volume_Trend"] = (
                (enriched["Volume"] - enriched["Volume_SMA"]) / enriched["Volume_SMA"] * 100
            )
    except Exception:
        pass

    return enriched


@st.cache_data(ttl=60, show_spinner=False)
def cached_build_target_price_forecast(
    data: pd.DataFrame,
    current_price: float,
    close_col: str = "Close",
    volume_col: Optional[str] = "Volume",
    sentiment_data: Optional[Dict] = None,
    intervals: Iterable[Tuple[str, int]] = FORECAST_INTERVALS,
    external_bias: float = 0.0,
) -> dict:
    """Cached wrapper around the target price forecast engine."""
    return build_target_price_forecast(
        data,
        current_price,
        close_col=close_col,
        volume_col=volume_col,
        sentiment_data=sentiment_data,
        intervals=intervals,
        external_bias=external_bias,
    )


def rebase_history_to_live_price(
    history: pd.DataFrame,
    live_price: float,
    close_col_name: str = "Close"
) -> pd.DataFrame:
    """
    Rebase a related futures history to the selected live instrument price.

    MCX forecast rows use global futures candles for direction, but the displayed
    target must stay on the live MCX price scale. This keeps paired MCX/global
    forecasts directionally aligned without using USD/INR conversion logic.
    """
    if history.empty or close_col_name not in history.columns:
        return history

    latest_close = history[close_col_name].dropna().iloc[-1]
    if latest_close <= 0 or live_price <= 0:
        return history

    rebased = history.copy()
    factor = live_price / float(latest_close)
    for col in ["Open", "High", "Low", "Close", "Adj Close"]:
        if col in rebased.columns:
            rebased[col] = rebased[col] * factor

    return rebased


def scale_forecast_result_prices(
    forecast_result: dict,
    scale_factor: float,
    display_current_price: float,
) -> dict:
    """Scale model forecast prices to a display contract price scale."""
    if not forecast_result or scale_factor <= 0:
        return forecast_result

    scaled = forecast_result.copy()
    scaled_rows = []
    for row in forecast_result.get("rows", []):
        scaled_row = row.copy()
        if row.get("Forecast Expected Price") is not None:
            scaled_row["Forecast Expected Price"] = float(row["Forecast Expected Price"]) * scale_factor
        if row.get("Model Base Price") is not None:
            scaled_row["Model Base Price"] = float(row["Model Base Price"]) * scale_factor
        scaled_row["Current Price"] = float(display_current_price)
        scaled_rows.append(scaled_row)

    scaled["rows"] = scaled_rows

    completed_outcomes = []
    for outcome in forecast_result.get("completed_outcomes", []):
        scaled_outcome = outcome.copy()
        if outcome.get("Forecast Price") is not None:
            scaled_outcome["Forecast Price"] = float(outcome["Forecast Price"]) * scale_factor
        if outcome.get("Actual Price") is not None:
            scaled_outcome["Actual Price"] = float(outcome["Actual Price"]) * scale_factor
        if outcome.get("Model Base") is not None:
            scaled_outcome["Model Base"] = float(outcome["Model Base"]) * scale_factor
        completed_outcomes.append(scaled_outcome)

    if completed_outcomes:
        scaled["completed_outcomes"] = completed_outcomes

    return scaled


@st.cache_data(ttl=60, show_spinner=False)
def get_forecast_sentiment(asset_label: str) -> dict:
    """Refresh commodity-news sentiment, caching results briefly to avoid repeated requests."""
    query = (
        asset_label.replace("(MCX India)", "")
        .replace("(Global)", "")
        .replace("Futures", "")
        .strip()
    )
    return analyze_news_sentiment(query.upper(), num_articles=5)


@st.cache_data(ttl=1, show_spinner=False)
def get_live_news_sentiment(asset_key: str, num_articles: int = 8) -> dict:
    """Fetch impact news for the sentiment tab on the same 1-second cadence."""
    return analyze_news_sentiment(asset_key, num_articles=num_articles)


def get_forecast_live_quote(asset_key: str, yf_ticker: str) -> dict:
    """Fetch the live quote source appropriate for the target forecast table."""
    if asset_key.startswith("MCX"):
        return fetch_live_mcx_quote(asset_key) or {}
    if asset_key in ["NIFTY", "SENSEX", "BANKNIFTY"]:
        return fetch_live_nse_quote(asset_key) or {}
    return fetch_live_global_quote(yf_ticker) or {}


def apply_live_forecast_quote(history: pd.DataFrame, asset_key: str, quote: dict) -> pd.DataFrame:
    """Patch the latest forecast candle with live price data for NSE/global assets."""
    if history.empty or quote is None or quote.get("price") is None:
        return history
    if asset_key.startswith("MCX"):
        return history
    if asset_key in ["NIFTY", "SENSEX", "BANKNIFTY"]:
        return apply_live_nse_quote(history, quote)
    return apply_live_global_quote(history, quote)


@st.cache_data(ttl=15, show_spinner=False)
def get_live_forecast_sentiment(asset_key: str, asset_label: str, num_articles: int = 8) -> dict:
    """Get live news sentiment for forecast impact; fallback to the cached asset sentiment if needed."""
    sentiment = get_live_news_sentiment(asset_key, num_articles=num_articles)
    if not sentiment or sentiment.get("num_articles_analyzed", 0) == 0:
        return get_forecast_sentiment(asset_label)
    return sentiment


def format_forecast_price(value: float, currency_symbol: str) -> str:
    """Format forecast prices consistently inside dataframe rows."""
    try:
        return f"{currency_symbol}{float(value):,.2f}"
    except Exception:
        return f"{currency_symbol}0.00"


def build_option_premium_forecast(
    history: pd.DataFrame,
    current_price: float,
    strike_interval: float,
    forecast_result: dict,
    close_col: str = "Close",
) -> dict:
    """Estimate option premium levels for the selected instrument based on forecasted move."""
    if history.empty or current_price <= 0 or not forecast_result.get("rows"):
        return {}

    predicted_row = next(
        (row for row in forecast_result["rows"] if row["Interval"] == "1 hr"),
        forecast_result["rows"][-1],
    )
    predicted_price = float(predicted_row.get("Forecast Expected Price", current_price))
    expected_move_pct = ((predicted_price - current_price) / current_price) if current_price else 0.0
    signal = "BUY_CALL" if expected_move_pct > 0 else "BUY_PUT" if expected_move_pct < 0 else "WAIT"
    atm_strike = estimate_atm_strike(current_price, strike_interval)

    historical_returns = history[close_col].astype(float).pct_change().dropna()
    volatility = float(
        np.clip(
            historical_returns.std() * np.sqrt(252) if not historical_returns.empty else 0.22,
            0.18,
            1.2,
        )
    )
    time_to_expiry = max(1 / 365.0, 1 / 365.0)

    call_greeks = calculate_greeks(
        current_price,
        atm_strike,
        time_to_expiry,
        sigma=volatility,
        option_type="call",
    )
    put_greeks = calculate_greeks(
        current_price,
        atm_strike,
        time_to_expiry,
        sigma=volatility,
        option_type="put",
    )

    call_breakeven = calculate_breakeven_points(call_greeks.get("premium", 0.0), atm_strike, "call")
    put_breakeven = calculate_breakeven_points(put_greeks.get("premium", 0.0), atm_strike, "put")

    expected_move = abs(predicted_price - current_price)
    target_underlying = current_price + expected_move if signal == "BUY_CALL" else current_price - expected_move
    stop_underlying = current_price - expected_move * 0.35 if signal == "BUY_CALL" else current_price + expected_move * 0.35
    option_type = "call" if signal == "BUY_CALL" else "put"

    greeks_target = calculate_greeks(
        target_underlying,
        atm_strike,
        time_to_expiry,
        sigma=volatility,
        option_type=option_type,
    )
    greeks_stop = calculate_greeks(
        stop_underlying,
        atm_strike,
        time_to_expiry,
        sigma=volatility,
        option_type=option_type,
    )

    entry_price = max(
        call_greeks["premium"] if option_type == "call" else put_greeks["premium"],
        current_price * 0.005,
    )
    target_price = max(greeks_target.get("premium", 0.0), entry_price * 1.35)
    stop_price = min(entry_price * 0.65, max(greeks_stop.get("premium", 0.0), entry_price * 0.35))
    risk_reward = (target_price - entry_price) / max(entry_price - stop_price, 1e-9)

    return {
        "signal": signal,
        "forecast_confidence": float(forecast_result.get("confidence", 0.0)),
        "forecast_move_pct": float(expected_move_pct * 100.0),
        "atm_strike": float(atm_strike),
        "volatility": float(volatility * 100.0),
        "recommended_trade": {
            "entry_price": float(entry_price),
            "target_price": float(target_price),
            "stop_loss": float(stop_price),
            "risk_reward_ratio": float(risk_reward),
            "option_type": option_type.upper(),
        },
        "call": {
            "premium": float(call_greeks.get("premium", 0.0)),
            "delta": float(call_greeks.get("delta", 0.0)),
            "gamma": float(call_greeks.get("gamma", 0.0)),
            "theta": float(call_greeks.get("theta", 0.0)),
            "vega": float(call_greeks.get("vega", 0.0)),
            "breakeven": float(call_breakeven.get("breakeven", 0.0)),
        },
        "put": {
            "premium": float(put_greeks.get("premium", 0.0)),
            "delta": float(put_greeks.get("delta", 0.0)),
            "gamma": float(put_greeks.get("gamma", 0.0)),
            "theta": float(put_greeks.get("theta", 0.0)),
            "vega": float(put_greeks.get("vega", 0.0)),
            "breakeven": float(put_breakeven.get("breakeven", 0.0)),
        },
    }


def format_price_dynamic(value: float, currency_symbol: str) -> str:
    """Format prices with higher precision for small-dollar instruments.

    - If price < 10, show 3 decimal places (e.g., 2.994)
    - Otherwise show 2 decimal places
    """
    try:
        v = float(value)
        if abs(v) < 10:
            return f"{currency_symbol}{v:,.3f}"
        return f"{currency_symbol}{v:,.2f}"
    except Exception:
        return f"{currency_symbol}0.00"


# Fetch data
data = fetch_data(yf_ticker, period)

if data is None or data.empty:
    st.error("No data available for the selected ticker.")
    st.stop()

# Standardize column names
close_col = "Close" if "Close" in data.columns else "Adj Close"
volume_col = "Volume" if "Volume" in data.columns else None

data = data.dropna(subset=[close_col])
if volume_col and volume_col in data.columns:
    data = data.dropna(subset=[volume_col])

mcx_quote = {}
nse_quote = {}
global_quote = {}

if asset_name.startswith("MCX"):
    mcx_quote = fetch_live_mcx_quote(asset_name) or {}
    if mcx_quote.get("price") is not None:
        data = rebase_history_to_live_price(data, float(mcx_quote["price"]), close_col)
    data = apply_live_mcx_quote(data, mcx_quote)
elif asset_name in ["NIFTY", "SENSEX", "BANKNIFTY"]:
    nse_quote = fetch_live_nse_quote(asset_name) or {}
    data = apply_live_nse_quote(data, nse_quote)
elif asset_name in ["GC=F", "CL=F", "SI=F", "NG=F", "HG=F", "ZW=F", "ZS=F"]:
    global_quote = fetch_live_global_quote(asset_name) or {}
    data = apply_live_global_quote(data, global_quote)

# ============ TECHNICAL INDICATORS ============

# Add technical indicators
data["SMA_10"] = ta.trend.sma_indicator(data[close_col], window=10)
data["SMA_20"] = ta.trend.sma_indicator(data[close_col], window=20)
data["EMA_12"] = ta.trend.ema_indicator(data[close_col], window=12)
data["RSI_14"] = ta.momentum.rsi(data[close_col], window=14)
macd = ta.trend.MACD(data[close_col])
data["MACD"] = macd.macd()
data["MACD_Signal"] = macd.macd_signal()
data["MACD_Diff"] = macd.macd_diff()
bb = ta.volatility.BollingerBands(data[close_col], window=20, window_dev=2)
data["BB_High"] = bb.bollinger_hband()
data["BB_Low"] = bb.bollinger_lband()
data["BB_Mid"] = bb.bollinger_mavg()
data["ATR"] = ta.volatility.average_true_range(data["High"], data["Low"], data[close_col])

# Calculate volume trend
if volume_col and volume_col in data.columns:
    data["Volume_SMA"] = data[volume_col].rolling(window=20).mean()
    data["Volume_Trend"] = (data[volume_col] - data["Volume_SMA"]) / data["Volume_SMA"] * 100
else:
    data["Volume_Trend"] = 0

data["Daily Change"] = data[close_col].pct_change() * 100

# Current metrics
current_price_raw = data[close_col].iloc[-1]
current_price = float(current_price_raw)
display_currency = currency

last_change = data["Daily Change"].iloc[-1]
sma_10 = data["SMA_10"].iloc[-1]
sma_20 = data["SMA_20"].iloc[-1]
rsi = data["RSI_14"].iloc[-1]
macd_val = data["MACD"].iloc[-1]
macd_signal = data["MACD_Signal"].iloc[-1]
volume_trend = data["Volume_Trend"].iloc[-1] if "Volume_Trend" in data.columns else 0

# ============ MAIN DISPLAY ============

# Current metrics
st.subheader(f"📊 {display_name} | Current Price: {format_price_dynamic(current_price, display_currency)}")
if asset_name.startswith("MCX"):
    if mcx_quote.get("price") is not None:
        quote_time = mcx_quote.get("timestamp") or datetime.now()
        expiry_text = f" | Expiry: {mcx_quote['expiry']}" if mcx_quote.get("expiry") else ""
        st.success(
            f"📡 Official MCX market-watch quote: {display_currency}{mcx_quote['price']:.2f}"
            f" | refreshed {quote_time.strftime('%H:%M:%S')}{expiry_text}"
        )
    elif mcx_quote.get("error"):
        st.warning(f"📡 MCX market-watch unavailable: {mcx_quote['error']}. Showing yfinance fallback/history.")
    else:
        st.warning("📡 MCX market-watch did not return a quote. Showing yfinance fallback/history.")
elif asset_name in ["NIFTY", "SENSEX", "BANKNIFTY"]:
    if nse_quote.get("price") is not None:
        quote_time = nse_quote.get("timestamp") or datetime.now()
        change_text = f" | Change: {nse_quote['change']:.2f} ({nse_quote['change_percent']:.2f}%)"
        st.success(
            f"📡 NSE Live quote: {format_price_dynamic(nse_quote['price'], display_currency)}{change_text}"
            f" | refreshed {quote_time.strftime('%H:%M:%S')} | Source: {nse_quote.get('source', 'NSE')}"
        )
    elif nse_quote.get("error"):
        st.warning(f"📡 NSE live data unavailable: {nse_quote['error']}. Showing yfinance fallback.")
    else:
        st.warning("📡 NSE live data not available. Showing yfinance fallback.")
elif asset_name in ["GC=F", "CL=F", "SI=F", "NG=F", "HG=F", "ZW=F", "ZS=F"]:
    if global_quote.get("price") is not None:
        quote_time = global_quote.get("timestamp") or datetime.now()
        change_text = f" | Change: {global_quote['change']:.2f} ({global_quote['change_percent']:.2f}%)"
        st.success(
            f"📡 Global Live quote: {format_price_dynamic(global_quote['price'], display_currency)}{change_text}"
            f" | refreshed {quote_time.strftime('%H:%M:%S')} | Source: {global_quote.get('source', 'Global')}"
        )
    elif global_quote.get("error"):
        st.warning(f"📡 Global live data unavailable: {global_quote['error']}. Showing yfinance fallback.")
    else:
        st.warning("📡 Global live data not available. Showing yfinance fallback.")
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Price Change", f"{last_change:.2f}%", delta=last_change)
col2.metric("RSI (14)", f"{rsi:.1f}", "Overbought ↑" if rsi > 70 else "Oversold ↓" if rsi < 30 else "Neutral →")
col3.metric("SMA 10/20", f"{sma_10:.0f}/{sma_20:.0f}", "↑ Bullish" if sma_10 > sma_20 else "↓ Bearish")
col4.metric("MACD", f"{macd_val:.6f}", "↑" if macd_val > macd_signal else "↓")
col5.metric("ATR", f"{data['ATR'].iloc[-1]:.2f}", "Volatility")
col6.metric("Volume Trend", f"{volume_trend:.1f}%", "High ↑" if volume_trend > 20 else "Low ↓")

# ============ TABS ============

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🎯 OPTIONS SIGNAL", 
    "📈 Price & Volume", 
    "📊 Technical Indicators",
    "📰 News Sentiment",
    "💰 INTRADAY OPTIONS",
    "🔧 Analysis Details",
    "🎯 Target Price Forecast"
])

# ============ TAB 1: OPTIONS SIGNAL (MAIN FEATURE) ============

with tab1:
    st.markdown("## 🎯 INTRADAY OPTIONS SIGNAL - TODAY'S TRADE")
    st.info("⏰ Real-time signals based on current candlestick patterns and technical setup")
    
    # Get candlestick patterns (intraday focus)
    pattern_result = detect_candlestick_patterns(data, close_col)
    
    # Get support/resistance (intraday levels)
    sr_levels = calculate_support_resistance(data, close_col)
    
    # Get intraday options recommendation
    intraday_rec = recommend_intraday_options(data, current_price, strike_interval, close_col) or {}
    ai_model = intraday_rec.get("ai_model", {})
    _enqueue_retrain_for_trade_signal(
        COMPLETED_OUTCOMES_FILE,
        TARGET_FORECAST_ASSETS,
        fetch_forecast_history,
        intraday_rec,
    )
    
    # Get volume anomaly
    volume_anomaly = detect_volume_anomaly(data[volume_col] if volume_col else data["Close"], window=20)

    # Get sentiment
    sentiment_data = analyze_news_sentiment(asset_name.replace("MCX", "").upper(), num_articles=5)
    
    # Calculate technical signal
    technical_signal = "BULLISH" if (sma_10 > sma_20 and rsi < 70) else "BEARISH" if (sma_10 < sma_20 and rsi > 30) else "NEUTRAL"
    
    # Multi-factor score
    multi_score = calculate_multi_factor_score(
        price_trend_signal="BULLISH" if pattern_result["signal"] == "BUY_CALL" else "BEARISH" if pattern_result["signal"] == "BUY_PUT" else "NEUTRAL",
        technical_signal=technical_signal,
        volume_score=volume_anomaly.get("anomaly_score", 0),
        sentiment_score=sentiment_data.get("overall_sentiment", 0),
        greeks_signal=technical_signal
    )
    
    # Display main signal
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        st.markdown("### SIGNAL")
        if pattern_result["signal"] == "BUY_CALL":
            st.success(f"🟢 BUY CALL\n\n{multi_score['bullish_score']:.0f}% Bullish")
        elif pattern_result["signal"] == "BUY_PUT":
            st.warning(f"🔴 BUY PUT\n\n{multi_score['bearish_score']:.0f}% Bearish")
        else:
            st.info(f"🟡 WAIT\n\nNo Clear Setup")
    
    with col2:
        st.markdown("### INTRADAY LEVELS")
        
        col_levels_l, col_levels_r = st.columns(2)
        
        with col_levels_l:
            st.markdown(f"**Current Price**\n# {format_price_dynamic(current_price, display_currency)}")
            st.markdown(f"**Support Level**\n# {display_currency}{sr_levels['support']:.2f}")
        
        with col_levels_r:
            st.markdown(f"**Resistance Level**\n# {display_currency}{sr_levels['resistance']:.2f}")
            st.markdown(f"**Pivot Point**\n# {display_currency}{sr_levels['pivot']:.2f}")
        
        st.divider()
        
        # Show distance to support/resistance
        dist_to_support = ((current_price - sr_levels['support']) / sr_levels['support']) * 100
        dist_to_resistance = ((sr_levels['resistance'] - current_price) / current_price) * 100
        
        col_dist_l, col_dist_r = st.columns(2)
        
        with col_dist_l:
            st.caption(f"📉 To Support: {dist_to_support:.1f}%")
        
        with col_dist_r:
            st.caption(f"📈 To Resistance: {dist_to_resistance:.1f}%")
    
    with col3:
        st.markdown("### PATTERN")
        
        pattern_name = pattern_result.get("current_pattern", "No Pattern")
        pattern_conf = pattern_result.get("confidence", 0)
        
        color = "green" if pattern_conf > 70 else "orange" if pattern_conf > 50 else "red"
        
        st.markdown(f"<h4 style='text-align: center;'>{pattern_name}</h4>", unsafe_allow_html=True)
        st.markdown(f"<h1 style='text-align: center; color: {color};'>{pattern_conf:.0f}%</h1>", unsafe_allow_html=True)
        
        st.markdown("**Confidence**")
        if pattern_conf > 70:
            st.markdown("✅ Strong setup\n✅ High probability")
        elif pattern_conf > 50:
            st.markdown("⚠️ Moderate setup\n⚠️ Proceed with caution")
        else:
            st.markdown("❌ Weak signal\n❌ Wait for clarity")
    
    st.divider()
    
    # Multi-factor breakdown
    st.markdown("### 📊 Multi-Factor Analysis")
    
    col_factors = st.columns(5)
    factors = multi_score["factors"]
    
    factor_names = ["Price Trend", "Technical", "Volume", "Sentiment", "Greeks"]
    factor_keys = ["price_trend", "technical", "volume", "sentiment", "greeks"]
    
    for i, (col, name, key) in enumerate(zip(col_factors, factor_names, factor_keys)):
        score = factors[key]
        with col:
            color = "green" if score > 60 else "orange" if score > 40 else "red"
            st.markdown(f"""
            <div style='text-align: center; padding: 10px; border-radius: 5px; background-color: {color}20;'>
            <h4>{name}</h4>
            <h2 style='color: {color};'>{score:.0f}%</h2>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Actionable recommendation
    st.markdown("### 💡 TODAY'S TRADE SETUP")
    
    trade_count = intraday_rec.get("option_candidates", 0)
    today_trades = intraday_rec.get("today_trades") or []
    best_trade = today_trades[0] if today_trades else None
    if best_trade:
        preferred_strike = format_strike_value(best_trade["strike"], display_currency)
        preferred_entry = format_price_dynamic(best_trade["entry_price"], display_currency)
        preferred_target = format_price_dynamic(best_trade["target_price"], display_currency)
        preferred_stop = format_price_dynamic(best_trade["stop_loss"], display_currency)
        underlying_target = format_price_dynamic(best_trade.get("target_underlying", current_price), display_currency)
        underlying_stop = format_price_dynamic(best_trade.get("stop_underlying", current_price), display_currency)
    else:
        preferred_strike = preferred_entry = preferred_target = preferred_stop = underlying_target = underlying_stop = "N/A"

    st.markdown(f"""
    **📌 Trade Summary:**
    - **Candidate Trades:** {trade_count}
    - **Preferred Setup:** {intraday_rec.get('signal', 'WAIT').replace('_', ' ')}
    - **Preferred Strike:** {preferred_strike}
    - **Option Entry:** {preferred_entry}
    - **Option Target:** {preferred_target}
    - **Option Stop:** {preferred_stop}
    - **Underlying Target:** {underlying_target}
    - **Underlying Stop:** {underlying_stop}
    """)

    if pattern_result["signal"] == "BUY_CALL":
        st.success(f"""
        **🟢 BUY CALL OPTION - BULLISH SETUP**
        
        **Current Technical Setup:**
        - Price is at **{format_price_dynamic(current_price, display_currency)}**
        - Support: **{display_currency}{sr_levels['support']:.2f}** | Resistance: **{display_currency}{sr_levels['resistance']:.2f}**
        - Pattern: **{pattern_name}** ({pattern_conf:.0f}% confidence)
        
        **RECOMMENDATION:**
        - **Strike Price**: {format_strike_value(estimate_atm_strike(current_price, strike_interval), display_currency)} (ATM) or {format_strike_value(estimate_atm_strike(current_price, strike_interval) + strike_interval, display_currency)} (OTM)
        - **Expected Target**: {display_currency}{sr_levels['resistance']:.2f}
        - **Stop Loss**: {display_currency}{sr_levels['support']:.2f}
        - **Trading Style**: Intraday only (same-day exit recommended)
        """)
    elif pattern_result["signal"] == "BUY_PUT":
        st.warning(f"""
        **🔴 BUY PUT OPTION - BEARISH SETUP**
        
        **Current Technical Setup:**
        - Price is at **{format_price_dynamic(current_price, display_currency)}**
        - Support: **{display_currency}{sr_levels['support']:.2f}** | Resistance: **{display_currency}{sr_levels['resistance']:.2f}**
        - Pattern: **{pattern_name}** ({pattern_conf:.0f}% confidence)
        
        **RECOMMENDATION:**
        - **Strike Price**: {format_strike_value(estimate_atm_strike(current_price, strike_interval), display_currency)} (ATM) or {format_strike_value(max(strike_interval, estimate_atm_strike(current_price, strike_interval) - strike_interval), display_currency)} (OTM)
        - **Expected Target**: {display_currency}{sr_levels['support']:.2f}
        - **Stop Loss**: {display_currency}{sr_levels['resistance']:.2f}
        - **Trading Style**: Intraday only (same-day exit recommended)
        """)
    else:
        st.info(f"""
        **🟡 WAIT FOR CLEARER SETUP**
        - Current Pattern: **{pattern_name}**
        - No strong directional bias detected
        - Recommended: Monitor support ({display_currency}{sr_levels['support']:.2f}) and resistance ({display_currency}{sr_levels['resistance']:.2f}) levels
        - Action: Wait for breakout or pattern confirmation
        """)

    # Recommended option trade table
    if intraday_rec.get("today_trades"):
        st.markdown("### 🔢 Recommended Option Trades")
        trades_df = pd.DataFrame(intraday_rec["today_trades"]).copy()
        display_cols = [
            "trade_id", "option_type", "strike", "entry_price", "target", "stop",
            "confidence", "priority", "expected_move_pct", "underlying_direction",
            "target_underlying", "stop_underlying", "status"
        ]
        trades_df = trades_df[[col for col in display_cols if col in trades_df.columns]]
        trades_df = trades_df.rename(columns={
            "option_type": "Option",
            "strike": "Strike",
            "entry_price": "Entry",
            "target": "Target",
            "stop": "Stop",
            "confidence": "Confidence",
            "priority": "Priority",
            "expected_move_pct": "Expected Move (%)",
            "underlying_direction": "Underlying Dir",
            "target_underlying": "Underlying Target",
            "stop_underlying": "Underlying Stop",
            "status": "Signal Status",
        })
        st.dataframe(trades_df, use_container_width=True)
        st.caption(f"Generated {len(trades_df)} option candidate trade(s) for today.")
    else:
        st.info("No actionable option trades were generated for the current intraday setup.")

# ============ TAB 2: PRICE & VOLUME ============

with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Price Action with Moving Averages")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=data.index, y=data[close_col], name="Close", mode="lines"))
        fig1.add_trace(go.Scatter(x=data.index, y=data["SMA_10"], name="SMA 10", mode="lines"))
        fig1.add_trace(go.Scatter(x=data.index, y=data["SMA_20"], name="SMA 20", mode="lines"))
        fig1.add_trace(go.Scatter(x=data.index, y=data["BB_High"], name="BB Upper", mode="lines", line=dict(dash="dash")))
        fig1.add_trace(go.Scatter(x=data.index, y=data["BB_Low"], name="BB Lower", mode="lines", line=dict(dash="dash"), fill="tonexty"))
        fig1.update_layout(height=400, xaxis_title="Date", yaxis_title="Price", hovermode="x unified")
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.subheader("Volume Analysis")
        if volume_col and volume_col in data.columns:
            fig2 = go.Figure()
            colors = ['red' if data[close_col].iloc[i] < data[close_col].iloc[i-1] else 'green' for i in range(1, len(data))]
            fig2.add_trace(go.Bar(x=data.index[1:], y=data[volume_col].iloc[1:], marker_color=colors, name="Volume"))
            fig2.add_trace(go.Scatter(x=data.index, y=data["Volume_SMA"], name="Volume SMA", mode="lines"))
            fig2.update_layout(height=400, xaxis_title="Date", yaxis_title="Volume")
            st.plotly_chart(fig2, use_container_width=True)

# ============ TAB 3: TECHNICAL INDICATORS ============

with tab3:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("RSI (Relative Strength Index)")
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=data.index, y=data["RSI_14"], name="RSI 14", fill="tozeroy"))
        fig3.add_hline(y=70, line_dash="dash", line_color="red")
        fig3.add_hline(y=30, line_dash="dash", line_color="green")
        fig3.update_layout(height=350, yaxis_range=[0, 100], xaxis_title="Date", yaxis_title="RSI")
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        st.subheader("MACD")
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", mode="lines"))
        fig4.add_trace(go.Scatter(x=data.index, y=data["MACD_Signal"], name="Signal", mode="lines"))
        fig4.add_trace(go.Bar(x=data.index, y=data["MACD_Diff"], name="Histogram"))
        fig4.update_layout(height=350, xaxis_title="Date", yaxis_title="MACD")
        st.plotly_chart(fig4, use_container_width=True)

# ============ TAB 4: NEWS SENTIMENT ============

def _sentiment_color(sentiment_scale: int) -> str:
    return "green" if sentiment_scale > 60 else "orange" if sentiment_scale > 40 else "red"


def _sentiment_icon(score: float) -> str:
    if score > 0.2:
        return "📈"
    if score < -0.2:
        return "📉"
    return "➡️"


def render_news_sentiment_panel():
    symbols_to_render = INDEX_OPTION_ASSETS if asset_name in INDEX_OPTION_ASSETS else [asset_name.replace("MCX", "").upper()]
    title = "All NSE Index Options" if symbols_to_render == INDEX_OPTION_ASSETS else asset_name
    st.subheader(f"📰 Market Sentiment for {title}")
    st.caption("Auto-refreshing every 1 second with index-specific news that can impact CALL/PUT bias.")

    sentiment_by_symbol = {
        symbol: get_live_news_sentiment(symbol, num_articles=8)
        for symbol in symbols_to_render
    }

    summary_rows = []
    for symbol, sentiment_data in sentiment_by_symbol.items():
        article_count = sentiment_data.get("num_articles_analyzed", 0)
        summary_rows.append({
            "Index Option": symbol,
            "Sentiment": sentiment_data.get("sentiment_label", "NEUTRAL"),
            "Score": f"{sentiment_data.get('sentiment_scale_100', 50):.0f}/100",
            "Confidence": f"{sentiment_data.get('confidence', 0):.0f}%",
            "Articles": article_count,
            "Latest Impact": (
                sentiment_data.get("top_articles", [{}])[0].get("impact", "No live article impact")
                if article_count
                else "No live article impact"
            ),
            "Updated": datetime.now().strftime("%H:%M:%S"),
        })

    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    for symbol, sentiment_data in sentiment_by_symbol.items():
        sentiment_scale = sentiment_data.get("sentiment_scale_100", 50)
        color = _sentiment_color(sentiment_scale)
        articles = sentiment_data.get("top_articles", [])

        with st.expander(f"{symbol} impact news", expanded=True):
            metric_col, news_col = st.columns([1, 2])

            with metric_col:
                st.markdown(f"""
                <div style='text-align: center; padding: 20px; border-radius: 8px; background-color: {color}20;'>
                <h3>Overall Sentiment</h3>
                <h1 style='color: {color};'>{sentiment_scale:.0f}/100</h1>
                <h4>{sentiment_data.get('sentiment_label', 'NEUTRAL')}</h4>
                <p>Confidence: {sentiment_data.get('confidence', 0):.0f}%</p>
                </div>
                """, unsafe_allow_html=True)
                st.caption(f"Query: {sentiment_data.get('query', symbol)}")

            with news_col:
                st.markdown("### Top Impact News")
                if articles:
                    for article in articles[:5]:
                        headline = article.get("headline", "Untitled news")
                        link = article.get("url", "")
                        headline_text = f"[{headline}]({link})" if link else headline
                        st.markdown(f"{_sentiment_icon(article.get('sentiment', 0))} **{headline_text}**")
                        st.caption(
                            f"Source: {article.get('source', 'Unknown')} | "
                            f"Sentiment: {article.get('sentiment', 0):.2f} | "
                            f"{article.get('impact', 'Mixed/neutral impact')}"
                        )
                else:
                    st.info("No live articles returned right now. Check internet/API access or try again after a moment.")


@st.fragment(run_every="1s")
def render_live_news_sentiment_panel():
    render_news_sentiment_panel()


with tab4:
    render_live_news_sentiment_panel()

# ============ TAB 5: INTRADAY OPTIONS WITH CANDLESTICK PATTERNS ============

with tab5:
    st.markdown("## 💰 INTRADAY OPTIONS - TODAY'S TRADES")
    st.markdown("Based on candlestick patterns and support/resistance levels")
    
    # Get candlestick pattern analysis
    pattern_result = detect_candlestick_patterns(data, close_col)
    
    # Get support/resistance
    sr_levels = calculate_support_resistance(data, close_col)
    
    # Get intraday options recommendation
    intraday_rec = recommend_intraday_options(data, current_price, strike_interval, close_col) or {}
    ai_model = intraday_rec.get("ai_model", {})
    
    # Display pattern analysis
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        pattern_emoji = "🔴" if pattern_result["signal"] == "BUY_PUT" else "🟢" if pattern_result["signal"] == "BUY_CALL" else "🟡"
        st.metric("Pattern", pattern_result["current_pattern"], delta=f"{pattern_result['confidence']:.0f}% {pattern_emoji}")
    
    with col2:
        signal_delta = "AI" if ai_model.get("status") == "SUCCESS" else "Rules"
        st.metric("Signal", intraday_rec.get("signal", "WAIT").replace("_", " "), delta=signal_delta)
    
    with col3:
        st.metric("Support", f"{display_currency}{sr_levels['support']:.2f}", delta=f"↓ {abs(sr_levels['support'] - current_price):.2f}")
    
    with col4:
        st.metric("Resistance", f"{display_currency}{sr_levels['resistance']:.2f}", delta=f"↑ {sr_levels['resistance'] - current_price:.2f}")

    if ai_model:
        ai_col1, ai_col2, ai_col3, ai_col4 = st.columns(4)
        with ai_col1:
            st.metric("AI Confidence", f"{ai_model.get('confidence', 0):.0f}%")
        with ai_col2:
            st.metric("CALL Probability", f"{ai_model.get('probability_up', 0) * 100:.1f}%")
        with ai_col3:
            st.metric("PUT Probability", f"{ai_model.get('probability_down', 0) * 100:.1f}%")
        with ai_col4:
            st.metric("Expected Move", f"{ai_model.get('expected_move_pct', 0):.2f}%")
    
    st.divider()
    
    # Display today's recommended trades
    if intraday_rec.get("today_trades"):
        st.subheader("📋 TODAY'S RECOMMENDED OPTIONS")
        
        for idx, trade in enumerate(intraday_rec["today_trades"], 1):
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col1:
                trade_type = trade["type"]
                priority = trade["priority"]
                
                if trade_type == "CALL":
                    st.success(f"🟢 {trade_type}\n**{priority}**")
                else:
                    st.error(f"🔴 {trade_type}\n**{priority}**")
            
            with col2:
                st.markdown(f"""
                **Strike Price:** {format_strike_value(trade['strike'], display_currency)}
                
                **Option Entry:** {format_price_dynamic(trade['entry_price'], display_currency)}
                
                **Option Target:** {format_price_dynamic(trade['target_price'], display_currency)} | **Option Stop:** {format_price_dynamic(trade['stop_loss'], display_currency)}

                **Underlying Target:** {format_price_dynamic(trade.get('target_underlying', current_price), display_currency)} | **Underlying Stop:** {format_price_dynamic(trade.get('stop_underlying', current_price), display_currency)}
                
                **Model:** {trade.get('technical_confirmation', 'AI + technicals')} | **Pattern:** {trade['pattern']}
                """)
            
            with col3:
                if "upside_potential" in trade:
                    potential = trade["upside_potential"]
                    st.metric("Potential", f"{potential:+.1f}%", delta=f"{potential:+.1f}%")
                else:
                    potential = trade["downside_potential"]
                    st.metric("Potential", f"{potential:+.1f}%", delta=f"{potential:+.1f}%")
                
                st.metric("Confidence", f"{trade['confidence']:.0f}%")
                if trade.get("risk_reward_ratio") is not None:
                    st.metric("R:R", f"{trade['risk_reward_ratio']:.2f}")
            
            st.divider()

        # Show the candidate trade table for easy review
        if len(intraday_rec["today_trades"]) > 1:
            trades_df = pd.DataFrame(intraday_rec["today_trades"]).copy()
            display_cols = [
                "type", "strike", "entry_price", "target_price", "stop_loss",
                "target_underlying", "stop_underlying", "confidence", "priority",
                "risk_reward_ratio", "expected_move_pct"
            ]
            trades_df = trades_df[[col for col in display_cols if col in trades_df.columns]]
            trades_df = trades_df.rename(columns={
                "type": "Option",
                "strike": "Strike",
                "entry_price": "Entry",
                "target_price": "Target",
                "stop_loss": "Stop",
                "target_underlying": "Underlying Target",
                "stop_underlying": "Underlying Stop",
                "confidence": "Confidence",
                "priority": "Priority",
                "risk_reward_ratio": "R:R",
                "expected_move_pct": "Expected Move (%)",
            })
            st.dataframe(trades_df, use_container_width=True)
            st.caption(f"Generated {len(trades_df)} option candidate trade(s) for the current intraday signal.")
    else:
        st.info(f"⚠️ {intraday_rec.get('message', 'No clear trading pattern detected for today.')}")
    
    # Display candlestick patterns found
    st.subheader("📊 Candlestick Patterns Detected")
    
    if pattern_result["patterns"]:
        for pattern, direction, confidence in pattern_result["patterns"]:
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.write(f"**{pattern}**")
            with col2:
                direction_emoji = "📈" if direction == "BULLISH" else "📉" if direction == "BEARISH" else "➡️"
                st.write(f"{direction_emoji} {direction}")
            with col3:
                st.write(f"**{confidence}%** Confidence")
    else:
        st.write("No recognized candlestick patterns detected in recent data.")
    
    # Intraday price targets
    st.subheader("🎯 Intraday Price Targets")
    targets = get_intraday_price_targets(current_price, intraday_rec["signal"])
    
    target_col1, target_col2, target_col3, target_col4, target_col5 = st.columns(5)
    
    with target_col1:
        st.metric("Very Bearish", f"{display_currency}{targets['very_bearish']:.2f}")
    with target_col2:
        st.metric("Bearish", f"{display_currency}{targets['bearish']:.2f}")
    with target_col3:
        st.metric("Current", f"{display_currency}{targets['current']:.2f}", delta="0")
    with target_col4:
        st.metric("Bullish", f"{display_currency}{targets['bullish']:.2f}")
    with target_col5:
        st.metric("Very Bullish", f"{display_currency}{targets['very_bullish']:.2f}")

# ============ TAB 6: ANALYSIS DETAILS ============

with tab6:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Volume Anomaly")
        vol_anom = volume_anomaly
        st.write(f"**Current Volume:** {vol_anom['current_volume']:,.0f}")
        st.write(f"**Average Volume:** {vol_anom['avg_volume']:,.0f}")
        st.write(f"**Anomaly Score:** {vol_anom['anomaly_score']:.0f}%")
        st.write(f"**Type:** {vol_anom['anomaly_type']}")
        st.write(f"**Trend:** {vol_anom['volume_trend']}")
    
    with col2:
        st.subheader("🎯 Options Metrics (Greeks)")
        T = days_to_expiry / 365
        atm_strike = estimate_atm_strike(current_price, strike_interval)
        greeks_call = calculate_greeks(current_price, atm_strike, T, sigma=0.2)
        
        if greeks_call.get("premium") and greeks_call.get("premium") > 0:
            st.write(f"**ATM Strike:** {display_currency}{atm_strike:.0f}")
            st.write(f"**Call Premium (ATM):** {display_currency}{greeks_call['premium']:.2f}")
            st.write(f"**Delta:** {greeks_call['delta']:.3f}")
            st.write(f"**Gamma:** {greeks_call['gamma']:.6f}")
            st.write(f"**Theta (per day):** {greeks_call['theta']:.4f}")
            st.write(f"**Vega:** {greeks_call['vega']:.3f}")
    
    st.divider()
    
    st.subheader("🔗 LIVE DATA INTEGRATION - MCX MARKET WATCH")

    st.markdown("""
    ### 🚀 Current MCX Source

    MCX commodities now use the official MCX market-watch data source first.
    The latest quote patches the current candle, while historical candles still use
    yfinance as a fallback/history source.

    ### 📊 Data Sources Comparison:
    """)
    
    data_sources = {
        "Data Type": ["MCX Commodities", "MCX History", "NSE/BSE Indices", "Global Futures", "Refresh", "Options Premiums"],
        "Primary Source": ["Official MCX market watch", "yfinance fallback", "Yahoo Finance", "Investing.com commodities", "1 second for live sources", "Estimated (Greeks)"],
        "Fallback": ["Global futures history", "Yahoo Finance", "Yahoo Finance", "Yahoo Finance", "Manual page refresh", "Estimated (Greeks)"]
    }
    
    st.dataframe(pd.DataFrame(data_sources), use_container_width=True)
    
    st.success("""
    ### ⚡ Benefits:
    - **📊 Official MCX commodity quotes** - Directly from MCX market watch
    - **🔐 No broker token required** - No Dhan client id or access token
    - **🔄 1-second polling** - Dashboard reruns while MCX refresh is enabled
    - **🛟 Fallback retained** - Global futures history is still available if MCX blocks the request
    """)
    
    st.warning("""
    ### ⚠️ Notes:
    - Official public web endpoints can change or rate-limit requests
    - Exchange-grade tick data still requires an authorized data-feed subscription
    - Option premiums estimated using model
    """)

# ============ TAB 7: TARGET PRICE FORECAST ============

def render_target_price_forecast(asset_keys=None):
    """Render target-price forecasts for the selected instrument(s)."""
    if asset_keys is None:
        asset_keys = [asset_name]

    forecast_rows = []
    status_rows = []
    option_forecast_rows = []

    with st.spinner("Refreshing target forecast..."):
        if len(asset_keys) > 1:
            st.info(
                "🎯 Forecasts use a combined AI model that ingests historical candles, live market prices, and live news sentiment to generate target price expectations for the selected instruments."
            )
        else:
            current_label = TARGET_FORECAST_ASSETS.get(asset_keys[0], (asset_keys[0], currency, yf_ticker))[0]
            st.info(
                f"🎯 Forecasts use a combined AI model that ingests historical candles, live market prices, and live news sentiment to generate a quick target price forecast for {current_label}."
            )

        for asset_key in asset_keys:
            if asset_key not in TARGET_FORECAST_ASSETS:
                status_rows.append({
                    "Instrument": asset_key,
                    "Status": "Asset not configured for forecast",
                })
                continue

            asset_label, asset_currency, asset_yf_ticker = TARGET_FORECAST_ASSETS[asset_key]
            forecast_history = fetch_forecast_history(asset_yf_ticker, asset_key)
            if forecast_history.empty:
                status_rows.append({
                    "Instrument": asset_label,
                    "Status": "No candle history available",
                })
                continue

            forecast_close_col = "Close" if "Close" in forecast_history.columns else "Adj Close"
            forecast_volume_col = "Volume" if "Volume" in forecast_history.columns else None
            raw_model_base_price = float(forecast_history[forecast_close_col].iloc[-1])

            live_quote = get_forecast_live_quote(asset_key, asset_yf_ticker)
            live_price = (
                float(live_quote["price"])
                if live_quote and live_quote.get("price") is not None
                else raw_model_base_price
            )
            model_base_price = raw_model_base_price

            if asset_key.startswith("MCX"):
                forecast_currency = "₹"
            elif asset_key in ["NIFTY", "SENSEX", "BANKNIFTY"]:
                forecast_currency = "₹"
            else:
                forecast_currency = asset_currency

            if asset_key.startswith("MCX") and live_quote and live_quote.get("price") is not None:
                forecast_history = rebase_history_to_live_price(
                    forecast_history,
                    live_price,
                    forecast_close_col,
                )
                forecast_history = apply_live_mcx_quote(forecast_history, live_quote)
                raw_model_base_price = float(forecast_history[forecast_close_col].iloc[-1])
                model_base_price = raw_model_base_price

            forecast_history = apply_live_forecast_quote(forecast_history, asset_key, live_quote)
            forecast_history = add_forecast_indicators(forecast_history, forecast_close_col)
            sentiment_for_forecast = get_live_forecast_sentiment(asset_key, asset_label)

            forecast_current_price = raw_model_base_price
            if live_quote and live_quote.get("price") is not None:
                forecast_current_price = live_price

            external_bias = float(st.session_state.get("forecast_bias", {}).get(asset_key, 0.0))
            forecast_result = cached_build_target_price_forecast(
                forecast_history,
                forecast_current_price,
                close_col=forecast_close_col,
                volume_col=forecast_volume_col,
                sentiment_data=sentiment_for_forecast,
                intervals=FORECAST_INTERVALS,
                external_bias=external_bias,
            )
            if asset_key.startswith("MCX") and live_quote and live_quote.get("price") is not None and raw_model_base_price > 0:
                forecast_current_price = live_price

            if len(asset_keys) == 1:
                option_forecast = build_option_premium_forecast(
                    forecast_history,
                    forecast_current_price,
                    strike_interval,
                    forecast_result,
                    close_col=forecast_close_col,
                )
                if option_forecast:
                    option_forecast_rows.append(option_forecast)

            if not forecast_result.get("rows"):
                status_rows.append({
                    "Instrument": asset_label,
                    "Status": forecast_result.get("message", "Forecast unavailable"),
                })
                continue

            # Update per-asset online bias from completed outcomes (exponential smoothing)
            if forecast_result.get("completed_bias_adjustment") is not None:
                new_bias = float(forecast_result.get("completed_bias_adjustment", 0.0))
                old_bias = float(st.session_state.get("forecast_bias", {}).get(asset_key, 0.0))
                updated_bias = old_bias * 0.7 + new_bias * 0.3
                st.session_state["forecast_bias"][asset_key] = float(updated_bias)
                try:
                    save_forecast_bias(st.session_state["forecast_bias"])
                except Exception:
                    pass
                # Append completed outcomes to persistent CSV for retraining
                completed_file = os.path.join('.', '.completed_outcomes.csv')
                try:
                    import csv
                    rows = forecast_result.get('completed_outcomes', [])
                    if rows:
                        header = [
                            'asset', 'timestamp', 'Interval', 'Forecast Price', 'Actual Price', 'Model Base', 'Target Met', 'Forecast Change %', 'Actual Change %', 'Confidence', 'Model'
                        ]
                        write_header = not os.path.exists(completed_file)
                        with open(completed_file, 'a', newline='') as cf:
                            writer = csv.DictWriter(cf, fieldnames=header)
                            if write_header:
                                writer.writeheader()
                            for o in rows:
                                writer.writerow({
                                    'asset': asset_key,
                                    'timestamp': datetime.now().isoformat(),
                                    'Interval': o.get('Interval'),
                                    'Forecast Price': o.get('Forecast Price'),
                                    'Actual Price': o.get('Actual Price'),
                                    'Model Base': o.get('Model Base'),
                                    'Target Met': o.get('Target Met'),
                                    'Forecast Change %': o.get('Forecast Change %'),
                                    'Actual Change %': o.get('Actual Change %'),
                                    'Confidence': o.get('Confidence'),
                                    'Model': o.get('Model'),
                                })
                        # Retrain simple linear corrections and save
                        corrections_file = os.path.join('.', '.forecast_corrections.json')
                        try:
                            train_corrections_from_csv(completed_file, corrections_file)
                            corrections = load_corrections(corrections_file)
                            # update forecast_bias from corrections if available
                            c = corrections.get(asset_key)
                            if c:
                                # bias approx = multiplier - 1
                                m = float(c.get('m', 1.0))
                                st.session_state['forecast_bias'][asset_key] = m - 1.0
                                save_forecast_bias(st.session_state['forecast_bias'])

                            # If incremental retraining is enabled, enqueue residual retraining in the background
                            if st.session_state.get('enable_retrain'):
                                try:
                                    _enqueue_retrain_request(
                                        completed_file,
                                        TARGET_FORECAST_ASSETS,
                                        fetch_forecast_history,
                                    )
                                except Exception:
                                    pass

                            # If a previously trained residual model exists, apply it without blocking the UI.
                            try:
                                _apply_saved_residual_bias(
                                    asset_key,
                                    forecast_history,
                                    forecast_close_col,
                                    forecast_result,
                                    raw_model_base_price,
                                )
                            except Exception:
                                pass
                        except Exception:
                            pass
                except Exception:
                    pass

            summary_row = {
                "Instrument": asset_label,
                "Live Price": format_forecast_price(live_price, forecast_currency),
                "Model Base": format_forecast_price(model_base_price, forecast_currency),
                "Bias": forecast_result.get("signal", "NEUTRAL"),
                "Confidence": f"{forecast_result.get('confidence', 0):.0f}%",
                "Validation": f"{forecast_result.get('validation', {}).get('average_direction_accuracy', 0.0) * 100:.0f}%",
                "AI Model": forecast_result.get("model", "AI ensemble"),
                "Price Scale": "MCX INR" if asset_key.startswith("MCX") else forecast_currency,
                "Pattern": forecast_result.get("pattern", {}).get("current_pattern", "NO_PATTERN"),
                "Volume": forecast_result.get("volume", {}).get("anomaly_type", "UNAVAILABLE"),
                "Open Interest": forecast_result.get("open_interest", {}).get("oi_trend", "UNAVAILABLE"),
                "News": forecast_result.get("sentiment", {}).get("sentiment_label", "NEUTRAL"),
                "Updated": datetime.now().strftime("%H:%M:%S"),
            }

            for row in forecast_result["rows"]:
                interval_label = row["Interval"]
                summary_row[f"{interval_label} Forecast"] = format_forecast_price(
                    row["Forecast Expected Price"],
                    forecast_currency,
                )

            completed_outcomes = forecast_result.get("completed_outcomes", [])
            if completed_outcomes and len(asset_keys) == 1:
                st.subheader("📈 Completed Forecast Validation")
                st.caption("Historic completed forecasts are shown with the original prediction time and realized result.")
                completed_df = pd.DataFrame(completed_outcomes)
                completed_df["Target Met"] = completed_df["Target Met"].map({True: "YES", False: "NO"})
                completed_df["Model Base"] = completed_df["Model Base"].apply(lambda x: format_forecast_price(x, forecast_currency))
                completed_df["Forecast Price"] = completed_df["Forecast Price"].apply(lambda x: format_forecast_price(x, forecast_currency))
                completed_df["Actual Price"] = completed_df["Actual Price"].apply(lambda x: format_forecast_price(x, forecast_currency))
                completed_df["Forecast Change %"] = completed_df["Forecast Change %"].map(lambda x: f"{x:.2f}%")
                completed_df["Actual Change %"] = completed_df["Actual Change %"].map(lambda x: f"{x:.2f}%")
                completed_df["Confidence"] = completed_df["Confidence"].map(lambda x: f"{x:.0f}%")
                interval_order = {"15 mins": 1, "30 mins": 2, "45 mins": 3, "1 hr": 4, "2 hr": 5, "3 hr": 6, "4 hr": 7, "5 hr": 8}
                if "Interval" in completed_df.columns:
                    completed_df["_interval_rank"] = completed_df["Interval"].map(interval_order).fillna(999)
                    completed_df = completed_df.sort_values("_interval_rank").drop(columns=["_interval_rank"])
                display_cols = [
                    "Forecasted At",
                    "Interval",
                    "Model Base",
                    "Forecast Price",
                    "Actual Price",
                    "Target Met",
                    "Forecast Change %",
                    "Actual Change %",
                    "Confidence",
                    "Model",
                ]
                st.dataframe(completed_df[display_cols], width="stretch", hide_index=True)

            forecast_rows.append(summary_row)

    if forecast_rows:
        grid_title = "All Instruments Forecast Grid" if len(asset_keys) > 1 else f"Forecast for {TARGET_FORECAST_ASSETS[asset_keys[0]][0]}"
        st.subheader(grid_title)
        interval_columns = [f"{label} Forecast" for label, _ in FORECAST_INTERVALS]
        base_columns = [
            "Instrument",
            "Live Price",
            "Model Base",
            *interval_columns,
            "Bias",
            "Confidence",
            "Validation",
            "AI Model",
            "Price Scale",
            "Pattern",
            "Volume",
            "Open Interest",
            "News",
            "Updated",
        ]
        forecast_df = pd.DataFrame(forecast_rows)
        display_columns = [col for col in base_columns if col in forecast_df.columns]
        st.dataframe(forecast_df[display_columns], width="stretch", hide_index=True)
        st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")

    if option_forecast_rows:
        option_forecast = option_forecast_rows[0]
        st.subheader("💵 Estimated Option Premium Forecast")
        st.markdown(
            f"Based on the forecasted move for {option_forecast.get('signal', 'WAIT')} and ATM strike {format_price_dynamic(option_forecast['atm_strike'], forecast_currency)}, "
            f"the model estimates option premiums, Greeks, and a recommended premium entry/target setup."
        )
        option_df = pd.DataFrame([
            {
                "Option": "CALL",
                "ATM Strike": format_price_dynamic(option_forecast["atm_strike"], forecast_currency),
                "Premium": format_forecast_price(option_forecast["call"]["premium"], forecast_currency),
                "Delta": f"{option_forecast['call']['delta']:.3f}",
                "Gamma": f"{option_forecast['call']['gamma']:.5f}",
                "Theta": f"{option_forecast['call']['theta']:.5f}",
                "Vega": f"{option_forecast['call']['vega']:.3f}",
                "Breakeven": format_price_dynamic(option_forecast['call']['breakeven'], forecast_currency),
            },
            {
                "Option": "PUT",
                "ATM Strike": format_price_dynamic(option_forecast["atm_strike"], forecast_currency),
                "Premium": format_forecast_price(option_forecast["put"]["premium"], forecast_currency),
                "Delta": f"{option_forecast['put']['delta']:.3f}",
                "Gamma": f"{option_forecast['put']['gamma']:.5f}",
                "Theta": f"{option_forecast['put']['theta']:.5f}",
                "Vega": f"{option_forecast['put']['vega']:.3f}",
                "Breakeven": format_price_dynamic(option_forecast['put']['breakeven'], forecast_currency),
            },
        ])
        st.dataframe(option_df, width="stretch", hide_index=True)

        st.markdown(
            f"**Recommended Option Trade:** {option_forecast['recommended_trade']['option_type']} | "
            f"Entry Premium: {format_forecast_price(option_forecast['recommended_trade']['entry_price'], forecast_currency)} | "
            f"Target Premium: {format_forecast_price(option_forecast['recommended_trade']['target_price'], forecast_currency)} | "
            f"Stop Loss: {format_forecast_price(option_forecast['recommended_trade']['stop_loss'], forecast_currency)} | "
            f"R:R: {option_forecast['recommended_trade']['risk_reward_ratio']:.2f}"
        )
        st.info(
            f"Forecast confidence: {option_forecast['forecast_confidence']:.0f}% | "
            f"Expected move: {option_forecast['forecast_move_pct']:.2f}% | "
            f"Volatility: {option_forecast['volatility']:.2f}%"
        )

    if status_rows:
        st.warning("Some instrument forecasts could not be generated from the current data source.")
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

    st.info(
        "Forecast columns are generated by a local AI ensemble trained on each instrument's candle history "
        "(Random Forest, Extra Trees, Gradient Boosting, Ridge, and ElasticNet). The model also validates recent completed interval forecasts "
        "and uses that backtest feedback to calibrate future predictions. MCX commodity forecasts are shown on the "
        "official MCX rupee contract scale; the model still predicts from candle movement rather than copying the live price."
    )


def render_live_target_price_forecast(asset_keys=None):
    """Refresh only the target forecast section when requested."""
    render_target_price_forecast(asset_keys=asset_keys)


with tab7:
    st.markdown("## 🎯 Fixed-Interval Target Price Forecast")
    st.caption(
        "AI-predicted target prices for 15, 30, 45 minutes, 1 hour, and 2-5 hours. "
        "Live price is shown beside the model base price for comparison."
    )

    show_all_forecasts = st.checkbox(
        "Show all instrument forecasts",
        value=False,
        help="Enable the full forecast grid for all configured instruments. Disable for a faster load focused on the selected asset.",
        key="show_all_forecasts",
    )
    selected_forecast_assets = list(TARGET_FORECAST_ASSETS.keys()) if show_all_forecasts else [asset_name]

    if target_forecast_refresh:
        render_live_target_price_forecast(asset_keys=selected_forecast_assets)
    else:
        render_target_price_forecast(asset_keys=selected_forecast_assets)

st.markdown("---")
st.markdown("*⚠️ **DISCLAIMER**: This is an educational tool for analysis. Not financial advice. Always consult a professional advisor before trading. Past performance doesn't guarantee future results.*")

if (
    target_forecast_refresh or
    (asset_name.startswith("MCX") and mcx_live_refresh) or
    (asset_name in ["NIFTY", "SENSEX", "BANKNIFTY"] and nse_live_refresh) or
    (asset_name in ["GC=F", "CL=F", "SI=F", "NG=F", "HG=F", "ZW=F", "ZS=F"] and global_live_refresh)
):
    time.sleep(1)
    st.rerun()
