"""Live NSE data fetching for Indian indices."""
import pandas as pd
from datetime import datetime
from typing import Dict, Optional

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
    """Provide live index data exclusively through Upstox V3."""

    def __init__(self):
        self._cache = {}
        self._cache_time = {}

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

    def get_index_history(self, index_symbol: str, interval: str = "1m", days: int = 5) -> Optional[pd.DataFrame]:
        """Get Upstox V3 candle history for an index."""
        if not get_upstox_index_history:
            return None
        try:
            history = get_upstox_index_history(index_symbol, interval=interval, days=days)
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

def get_nse_index_history(index_symbol: str, interval: str = "1m", days: int = 5) -> Optional[pd.DataFrame]:
    """
    Get NSE index history points from nseindia.com.

    Args:
        index_symbol: NIFTY or BANKNIFTY

    Returns:
        DataFrame with OHLCV data or None
    """
    return nse_client.get_index_history(index_symbol, interval=interval, days=days)

def get_nse_option_chain(index_symbol: str, expiry_date: Optional[str] = None) -> Dict:
    """Get a validated NSE index option chain for a supported index symbol."""
    return nse_client.get_index_option_chain(index_symbol, expiry_date)
