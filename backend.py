"""FastAPI live-market backend for the Streamlit dashboard.

The backend reads only server-side Upstox credentials, caches V3 quotes, and
broadcasts normalized updates to dashboard WebSocket clients.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, Set, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from analytics.upstox_integration import UpstoxClient

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


SYMBOLS = (
    "NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY", "NIFTYIT",
    "MCXGOLD", "MCXSILVER", "MCXCRUDE", "MCXNATURALGAS",
)
quote_cache: Dict[str, Dict] = {}
websocket_clients: Set[WebSocket] = set()
upstox_status: Dict[str, object] = {
    "configured": False,
    "authenticated": False,
    "last_error": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(poll_upstox_quotes())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Stock AI Options Market Backend", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "OPTIONS", "POST"],
    allow_headers=["*"],
)


def configured_access_token() -> str:
    return os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN") or ""


async def poll_upstox_quotes():
    """Poll the Upstox V3 quote API and broadcast cached normalized prices."""
    client = UpstoxClient(access_token=configured_access_token())
    interval = max(float(os.getenv("MARKET_POLL_INTERVAL_SECONDS", "10.0")), 10.0)
    invalid_token_cooldown = max(float(os.getenv("INVALID_TOKEN_COOLDOWN_SECONDS", "60")), 10.0)
    authentication_failed = False

    upstox_status["configured"] = bool(configured_access_token())

    while True:
        if authentication_failed:
            await asyncio.sleep(invalid_token_cooldown)
            authentication_failed = False

        received_quote = False
        for symbol in SYMBOLS:
            try:
                quote = await asyncio.to_thread(client.get_live_quote, symbol)
                if quote:
                    received_quote = True
                    quote_cache[symbol] = quote
                    upstox_status["authenticated"] = True
                    upstox_status["last_error"] = None
                    payload = dict(quote)
                    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
                    disconnected = []
                    for connection in websocket_clients.copy():
                        try:
                            await connection.send_json(payload)
                        except Exception:
                            disconnected.append(connection)
                    for connection in disconnected:
                        websocket_clients.discard(connection)
            except Exception as e:
                authentication_failed = True
                upstox_status["authenticated"] = False
                upstox_status["last_error"] = str(e)
                continue
        if not received_quote:
            authentication_failed = True
            upstox_status["authenticated"] = False
        await asyncio.sleep(interval)


@app.get("/api/health")
def health():
    token = configured_access_token()
    return {
        "status": "ok",
        "upstox_configured": bool(token),
        "upstox_authenticated": bool(upstox_status["authenticated"]),
        "last_error": upstox_status["last_error"],
        "api_version": "v3",
        "symbols_cached": sorted(quote_cache),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/quote/{symbol}")
def get_quote(symbol: str):
    symbol = symbol.upper()
    quote = quote_cache.get(symbol)
    if quote:
        return quote

    client = UpstoxClient(access_token=configured_access_token())
    quote = client.get_live_quote(symbol)
    if quote:
        quote_cache[symbol] = quote
        return quote

    return {"error": "Live quote unavailable", "symbol": symbol, "api_version": "v3"}


@app.get("/api/history/{symbol}")
def get_history(symbol: str, interval: str = "1m", days: int = 5):
    symbol = symbol.upper()
    if interval not in {"1m", "5m", "15m", "30m", "1h", "1d"}:
        return {"error": "Unsupported candle interval", "interval": interval}
    days = min(max(int(days), 1), 365)
    client = UpstoxClient(access_token=configured_access_token())
    frame = client.get_history(symbol, interval=interval, days=days)
    if frame is None or frame.empty:
        return {"error": "Upstox V3 history unavailable", "symbol": symbol}

    records = []
    for timestamp, row in frame.reset_index().iterrows():
        records.append({
            "timestamp": str(row.iloc[0]),
            "open": float(row.get("Open", 0)),
            "high": float(row.get("High", 0)),
            "low": float(row.get("Low", 0)),
            "close": float(row.get("Close", 0)),
            "volume": int(row.get("Volume", 0)),
        })
    return {"symbol": symbol, "source": "Upstox V3 historical candles", "interval": interval, "days": days, "records": records}


@app.get("/api/option-chain/{symbol}")
def get_option_chain(symbol: str, expiry_date: Optional[str] = None):
    client = UpstoxClient(access_token=configured_access_token())
    return client.get_option_chain(symbol.upper(), expiry_date)


@app.websocket("/ws/market")
async def market_stream(websocket: WebSocket):
    await websocket.accept()
    websocket_clients.add(websocket)
    try:
        for symbol in sorted(quote_cache):
            await websocket.send_json(quote_cache[symbol])
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        websocket_clients.discard(websocket)
