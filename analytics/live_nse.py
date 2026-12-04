"""Live NSE data fetching for Indian indices."""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional
import time
import json

try:
    from .upstox_integration import (
        get_upstox_live_quote,
        get_upstox_index_history,
        get_upstox_option_chain,
    )
except Exception:
    get_upstox_live_quote = None
    get_upstox_index_history = None
    get_upstox_option_chain = None


class NSELiveData:
    """Fetch live NSE index data."""

    BASE_URL = "https://www.nseindia.com/api"
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9',
        'Referer': 'https://www.nseindia.com/',
    }

    INDEX_MAPPING = {
        "NIFTY": "NIFTY 50",
        "SENSEX": "SENSEX",
        "BANKNIFTY": "NIFTY BANK",
        "FINNIFTY": "NIFTY FIN SERVICE",
        "MIDCPNIFTY": "NIFTY MID SELECT",
        "NIFTYNEXT50": "NIFTY NEXT 50",
        "INDIAVIX": "INDIA VIX",
        "NIFTYIT": "NIFTY IT",
        "NIFTYAUTO": "NIFTY AUTO",
        "NIFTYPHARMA": "NIFTY PHARMA",
        "NIFTYMETAL": "NIFTY METAL",
        "NIFTYPSUBANK": "NIFTY PSU BANK",
        "NIFTYREALTY": "NIFTY REALTY",
        "NIFTYFMCG": "NIFTY FMCG",
        "NIFTYENERGY": "NIFTY ENERGY",
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self._cache = {}
        self._cache_time = {}
        # Initialize session with NSE
        self._init_session()

    def _init_session(self):
        """Initialize session with NSE website."""
        try:
            # Visit main page to set cookies
            self.session.get("https://www.nseindia.com", timeout=10)
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"NSE session init failed: {e}")

    def get_live_index_quote(self, index_symbol: str) -> Optional[Dict]:
        """
        Get live quote for NSE index.

        Args:
            index_symbol: NIFTY, SENSEX, or BANKNIFTY

        Returns:
            Dict with live price data or None if failed
        """
        now = datetime.now()
        cached = self._cache.get(index_symbol)
        cached_at = self._cache_time.get(index_symbol)
        if cached and cached_at and (now - cached_at).total_seconds() < 1:
            return cached

        if not get_upstox_live_quote:
            return None
        try:
            quote = get_upstox_live_quote(index_symbol)
            if quote and float(quote.get("price") or 0) > 0:
                return self._cache_quote(index_symbol, quote)
        except Exception as exc:
            print(f"Upstox V3 quote unavailable for {index_symbol}: {exc}")
        return None

    def _parse_index_data(self, data: Dict) -> Optional[Dict]:
        """Parse NSE API response."""
        try:
            price = data.get("lastPrice", data.get("last", 0))
            change = data.get("change", data.get("variation", 0))
            change_percent = data.get("pChange", data.get("percentChange", 0))
            open_price = data.get("openPrice", data.get("open", 0))
            high = data.get("dayHigh", data.get("high", 0))
            low = data.get("dayLow", data.get("low", 0))
            volume = data.get("totalTradedVolume", data.get("volume", 0))

            return {
                "symbol": data.get("indexName", data.get("index", "")),
                "price": float(price),
                "change": float(change),
                "change_percent": float(change_percent),
                "open": float(open_price),
                "high": float(high),
                "low": float(low),
                "volume": int(float(volume or 0)),
                "timestamp": datetime.now(),
                "source": "NSE Live"
            }
        except Exception as e:
            return None

    def get_index_history(self, index_symbol: str) -> Optional[pd.DataFrame]:
        """Get Upstox V3 candle history for an index."""
        if not get_upstox_index_history:
            return None
        try:
            history = get_upstox_index_history(index_symbol, interval="1m", days=5)
            if history is not None and not history.empty:
                history.attrs["source"] = "Upstox V3 historical candles"
                return history
        except Exception as exc:
            print(f"Upstox V3 history unavailable for {index_symbol}: {exc}")
        return None

    def get_index_option_chain(self, index_symbol: str, expiry_date: Optional[str] = None) -> Dict:
        """Fetch the index option chain only from Upstox V3."""
        if not get_upstox_option_chain:
            return {"error": "Upstox V3 option-chain integration unavailable"}
        try:
            result = get_upstox_option_chain(index_symbol, expiry_date)
            if result and not result.get("error"):
                result["source"] = "Upstox V3 option/chain"
                return result
            return result or {"error": "Upstox V3 option chain unavailable"}
        except Exception as exc:
            return {"error": f"Upstox V3 option-chain fetch failed: {exc}"}

    def _cache_quote(self, index_symbol: str, quote: Optional[Dict]) -> Optional[Dict]:
        if quote:
            self._cache[index_symbol] = quote
            self._cache_time[index_symbol] = datetime.now()
        return quote

# Global instance
nse_client = NSELiveData()

def get_live_nse_quote(index_symbol: str) -> Optional[Dict]:
    """
    Get live NSE index quote.

    Args:
        index_symbol: NIFTY, SENSEX, or BANKNIFTY

    Returns:
        Dict with live data or None
    """
    return nse_client.get_live_index_quote(index_symbol)

def get_nse_index_history(index_symbol: str) -> Optional[pd.DataFrame]:
    """
    Get NSE index history points from nseindia.com.

    Args:
        index_symbol: NIFTY or BANKNIFTY

    Returns:
        DataFrame with OHLCV data or None
    """
    return nse_client.get_index_history(index_symbol)

def get_nse_option_chain(index_symbol: str, expiry_date: Optional[str] = None) -> Dict:
    """Get a validated NSE index option chain for a supported index symbol."""
    return nse_client.get_index_option_chain(index_symbol, expiry_date)
