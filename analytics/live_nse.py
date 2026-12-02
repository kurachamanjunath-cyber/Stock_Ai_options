"""Live NSE data fetching for Indian indices."""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional
import time
import json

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

        try:
            # Map to NSE API format
            nse_index = self.INDEX_MAPPING.get(index_symbol, index_symbol)

            # Try different API endpoints
            endpoints = [
                f"{self.BASE_URL}/equity-stockIndices?index={nse_index.replace(' ', '%20')}",
                f"{self.BASE_URL}/allIndices",
            ]

            for endpoint in endpoints:
                try:
                    response = self.session.get(endpoint, timeout=5)
                    response.raise_for_status()

                    data = response.json()

                    # Parse based on endpoint
                    if "equity-stockIndices" in endpoint:
                        if data.get("data"):
                            for item in data["data"]:
                                if item.get("indexName") == nse_index:
                                    quote = self._parse_index_data(item)
                                    return self._cache_quote(index_symbol, quote)
                    elif "allIndices" in endpoint:
                        if data.get("data"):
                            for item in data["data"]:
                                if item.get("indexName") == nse_index or item.get("index") == nse_index:
                                    quote = self._parse_index_data(item)
                                    return self._cache_quote(index_symbol, quote)

                except Exception as e:
                    continue

            # Fallback to yfinance if NSE API fails
            quote = self._get_yfinance_fallback(index_symbol)
            return self._cache_quote(index_symbol, quote)

        except Exception as e:
            print(f"Error fetching NSE live data for {index_symbol}: {e}")
            quote = self._get_yfinance_fallback(index_symbol)
            return self._cache_quote(index_symbol, quote)

    def _parse_index_data(self, data: Dict) -> Dict:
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
        """
        Get NSE-provided index history points for forecast context.

        NSE's public allIndices endpoint provides current OHLC plus recent
        reference values. This is used as the primary NSE source; yfinance is
        only used by the caller when this endpoint is unavailable.
        """
        try:
            nse_index = self.INDEX_MAPPING.get(index_symbol, index_symbol)
            response = self.session.get(f"{self.BASE_URL}/allIndices", timeout=5)
            response.raise_for_status()
            payload = response.json()

            row = None
            for item in payload.get("data", []):
                if item.get("indexName") == nse_index or item.get("index") == nse_index:
                    row = item
                    break

            if not row:
                return None

            now = datetime.now()
            points = []
            dated_points = [
                ("date365dAgo", "oneYearAgoVal"),
                ("date30dAgo", "oneMonthAgoVal"),
                ("oneWeekAgo", "oneWeekAgoVal"),
                ("previousDay", "previousDayVal"),
            ]
            for date_key, value_key in dated_points:
                value = row.get(value_key)
                if value in (None, "", 0):
                    continue
                try:
                    date_value = pd.to_datetime(row.get(date_key), dayfirst=True, errors="coerce")
                    if pd.isna(date_value):
                        date_value = now - timedelta(days=len(dated_points) - len(points))
                    close = float(value)
                    points.append({
                        "DateTime": date_value,
                        "Open": close,
                        "High": close,
                        "Low": close,
                        "Close": close,
                        "Volume": 0,
                    })
                except Exception:
                    continue

            quote = self._parse_index_data(row)
            if quote and quote.get("price"):
                points.append({
                    "DateTime": now,
                    "Open": float(quote.get("open") or quote["price"]),
                    "High": float(quote.get("high") or quote["price"]),
                    "Low": float(quote.get("low") or quote["price"]),
                    "Close": float(quote["price"]),
                    "Volume": int(quote.get("volume") or 0),
                })

            if len(points) < 3:
                return None

            history = pd.DataFrame(points).drop_duplicates(subset=["DateTime"]).set_index("DateTime")
            history = history.sort_index()
            history.attrs["source"] = "NSE allIndices"
            return history
        except Exception:
            return None

    def get_index_option_chain(self, index_symbol: str, expiry_date: Optional[str] = None) -> Dict:
        """Fetch and validate an NSE index option chain.

        Returns a dictionary containing spot, expiry list, selected expiry,
        and normalized call/put rows. NSE-supported symbols include NIFTY,
        BANKNIFTY and other index products exposed by the public NSE API.
        """
        nse_symbol = {
            "NIFTY": "NIFTY",
            "SENSEX": "SENSEX",
            "BANKNIFTY": "BANKNIFTY",
            "FINNIFTY": "FINNIFTY",
            "MIDCPNIFTY": "MIDCPNIFTY",
            "NIFTYNEXT50": "NIFTYNXT50",
            "NIFTYIT": "NIFTY IT",
            "NIFTYAUTO": "NIFTY AUTO",
            "NIFTYPHARMA": "NIFTY PHARMA",
            "NIFTYMETAL": "NIFTY METAL",
            "NIFTYPSUBANK": "NIFTY PSU BANK",
            "NIFTYREALTY": "NIFTY REALTY",
            "NIFTYFMCG": "NIFTY FMCG",
            "NIFTYENERGY": "NIFTY ENERGY",
        }.get(index_symbol)
        if not nse_symbol:
            return {"error": f"Live NSE option chain unavailable for {index_symbol}"}

        try:
            response = self.session.get(
                f"{self.BASE_URL}/option-chain-indices",
                params={"symbol": nse_symbol},
                timeout=5,
            )
            response.raise_for_status()
            payload = response.json()
            records = payload.get("records", {})
            data = records.get("data", [])
            expiry_dates = list(records.get("expiryDates", []) or [])
            if not data:
                return {"error": "NSE option chain returned no contracts"}

            selected_expiry = expiry_date
            if selected_expiry not in expiry_dates:
                selected_expiry = expiry_dates[0] if expiry_dates else None

            spot = float(records.get("underlyingValue") or 0)
            if spot <= 0:
                quote = self.get_live_index_quote(index_symbol)
                spot = float((quote or {}).get("price") or 0)

            rows = []
            for record in data:
                if selected_expiry and record.get("expiryDate") != selected_expiry:
                    continue
                strike = float(record.get("strikePrice") or 0)
                if strike <= 0:
                    continue

                for option_type, key in (("CE", "CE"), ("PE", "PE")):
                    contract = record.get(key)
                    if not contract:
                        continue
                    bid = float(contract.get("bidprice") or 0)
                    ask = float(contract.get("askPrice") or 0)
                    ltp = float(contract.get("lastPrice") or 0)
                    iv = float(contract.get("impliedVolatility") or 0)
                    oi = int(float(contract.get("openInterest") or 0))
                    volume = int(float(contract.get("totalTradedVolume") or 0))

                    if bid > 0 and ask < bid:
                        continue

                    rows.append({
                        "Strike": strike,
                        "Option": option_type,
                        "LTP": ltp,
                        "Bid": bid,
                        "Ask": ask,
                        "IV": iv,
                        "OpenInterest": oi,
                        "Volume": volume,
                        "ChangeInOpenInterest": int(float(contract.get("changeinOpenInterest") or 0)),
                        "Expiry": record.get("expiryDate"),
                    })

            if spot <= 0:
                return {"error": "Could not determine option-chain spot price"}

            chain = pd.DataFrame(rows)
            if chain.empty:
                return {"error": "No contracts found for selected expiry"}

            return {
                "symbol": index_symbol,
                "spot": spot,
                "expiry": selected_expiry,
                "expiry_dates": expiry_dates,
                "chain": chain,
                "timestamp": datetime.now(),
                "source": "NSE option-chain-indices",
            }
        except Exception as e:
            return {"error": f"NSE option-chain fetch failed: {e}"}

    def _get_yfinance_fallback(self, index_symbol: str) -> Optional[Dict]:
        """Fallback to yfinance with a fresh intraday candle."""
        try:
            import yfinance as yf

            ticker_map = {
                "NIFTY": "^NSEI",
                "SENSEX": "^BSESN",
                "BANKNIFTY": "^NSEBANK",
                "FINNIFTY": "^NSEFIN",
                "MIDCPNIFTY": "^MIDCPNIFTY",
                "NIFTYNEXT50": "^CNXNXT50",
                "NIFTYIT": "^CNXIT",
                "NIFTYAUTO": "^CNXAUTO",
                "NIFTYPHARMA": "^CNXPHARMA",
                "NIFTYMETAL": "^CNXMETAL",
                "NIFTYPSUBANK": "^CNXPSUBANK",
                "NIFTYREALTY": "^CNXREALTY",
                "NIFTYFMCG": "^CNXFMCG",
                "NIFTYENERGY": "^CNXENERGY",
            }

            ticker = ticker_map.get(index_symbol)
            if not ticker:
                return None

            data = yf.download(ticker, period="5d", interval="1m", progress=False, threads=False)
            if data.empty:
                data = yf.download(ticker, period="1d", interval="5m", progress=False, threads=False)
            if data.empty:
                return None

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data = data.dropna(subset=["Close"])
            if data.empty:
                return None

            latest = data.iloc[-1]
            prev_close = data.iloc[-2]["Close"] if len(data) > 1 else latest["Close"]
            price = float(latest["Close"])
            change = float(price - prev_close)

            timestamp = datetime.now()
            try:
                if hasattr(data.index[-1], "to_pydatetime"):
                    timestamp = data.index[-1].to_pydatetime()
            except Exception:
                pass

            return {
                "symbol": index_symbol,
                "price": price,
                "change": change,
                "change_percent": float(change / prev_close * 100) if prev_close else 0.0,
                "open": float(latest.get("Open", price)),
                "high": float(latest.get("High", price)),
                "low": float(latest.get("Low", price)),
                "volume": int(float(latest.get("Volume", 0) or 0)),
                "timestamp": timestamp,
                "source": "Yahoo Finance (intraday fallback)"
            }
        except Exception:
            return None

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
