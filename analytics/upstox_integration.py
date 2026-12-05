"""Upstox REST API v3 integration for live Indian market data.

Configure credentials with environment variables:
- UPSTOX_ACCESS_TOKEN: OAuth access token
- UPSTOX_API_KEY: optional app API key (used with UPSTOX_API_SECRET for status checks)

Instrument keys can be overridden for unsupported symbols:
- UPSTOX_NIFTY_KEY, UPSTOX_BANKNIFTY_KEY, UPSTOX_SENSEX_KEY,
  UPSTOX_FINNIFTY_KEY, UPSTOX_MIDCPNIFTY_KEY.
"""

import csv
import gzip
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from io import BytesIO
from typing import Dict, Optional

import pandas as pd
import requests


class UpstoxClient:
    BASE_URL = "https://api.upstox.com/v3"

    DEFAULT_INDEX_KEYS = {
        "NIFTY": "NSE_INDEX|Nifty 50",
        "BANKNIFTY": "NSE_INDEX|Nifty Bank",
        "SENSEX": "BSE_INDEX|SENSEX",
        "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
        "MIDCPNIFTY": "NSE_INDEX|Nifty Midcap Select",
        "NIFTYIT": "NSE_INDEX|Nifty IT",
        "NIFTYNEXT50": "NSE_INDEX|Nifty Next 50",
    }

    MCX_COMMODITY_NAMES = {
        "MCXGOLD": ("GOLD", "GOLD"),
        "MCXSILVER": ("SILVER", "SILVER"),
        "MCXCRUDE": ("CRUDE OIL", "CRUDEOIL"),
        "MCXNATURALGAS": ("NATURALGAS", "NATURALGAS"),
    }
    MCX_INSTRUMENT_URL = "https://assets.upstox.com/market-quote/instruments/exchange/MCX.csv.gz"
    INDEX_INSTRUMENT_URLS = {
        "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz",
        "BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.csv.gz",
    }
    _mcx_instrument_cache = {}
    _mcx_instrument_cache_at = None
    _index_instrument_cache = None
    _index_instrument_cache_at = None
    _resolved_index_keys = {}

    def __init__(self, access_token: Optional[str] = None):
        self.access_token = (
            access_token
            or os.getenv("UPSTOX_ANALYTICS_TOKEN")
            or os.getenv("UPSTOX_ACCESS_TOKEN")
        )
        self.headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}" if self.access_token else "",
            "api-version": "3.0",
        }

    def is_configured(self) -> bool:
        return bool(self.access_token)

    def get_available_indices(self) -> Dict:
        """Return live NSE/BSE index instruments published by Upstox."""
        now = datetime.now()
        if (
            self._index_instrument_cache is not None
            and self._index_instrument_cache_at
            and (now - self._index_instrument_cache_at).total_seconds() < 86400
        ):
            return self._index_instrument_cache

        discovered = {"NSE": [], "BSE": []}
        for exchange, url in self.INDEX_INSTRUMENT_URLS.items():
            try:
                response = requests.get(url, timeout=20)
                response.raise_for_status()
                text = gzip.decompress(response.content).decode("utf-8")
                for row in csv.DictReader(text.splitlines()):
                    if row.get("instrument_type") != "INDEX":
                        continue
                    if str(row.get("exchange") or "").upper() != f"{exchange}_INDEX":
                        continue
                    instrument_key = str(row.get("instrument_key") or "").strip()
                    trading_symbol = str(row.get("tradingsymbol") or "").strip()
                    name = str(row.get("name") or "").strip()
                    if instrument_key and trading_symbol:
                        discovered[exchange].append({
                            "symbol": trading_symbol,
                            "name": name,
                            "instrument_key": instrument_key,
                            "exchange": exchange,
                        })
            except Exception as exc:
                print(f"Upstox {exchange} index instrument master failed: {exc}")

        discovered["NSE"].sort(key=lambda item: item["name"])
        discovered["BSE"].sort(key=lambda item: item["name"])
        self._index_instrument_cache = discovered
        self._index_instrument_cache_at = now
        return discovered

    @staticmethod
    def _normalize_index_name(value: str) -> str:
        return "".join(ch for ch in str(value).upper() if ch.isalnum())

    def get_instrument_key(self, symbol: str) -> Optional[str]:
        override = os.getenv(f"UPSTOX_{symbol.upper()}_KEY")
        if override:
            return override
        if symbol.upper() in self.MCX_COMMODITY_NAMES:
            return self._resolve_mcx_instrument_key(symbol)

        key = self.DEFAULT_INDEX_KEYS.get(symbol.upper())
        if key:
            return key

        normalized_symbol = self._normalize_index_name(symbol)
        for rows in self.get_available_indices().values():
            for row in rows:
                candidates = (row["symbol"], row["name"])
                if normalized_symbol in {
                    self._normalize_index_name(candidate) for candidate in candidates
                }:
                    return row["instrument_key"]
        return None

    def get_live_quote(self, symbol: str) -> Optional[Dict]:
        if not self.is_configured():
            return None
        instrument_key = self.get_instrument_key(symbol)
        if not instrument_key:
            return None
        try:
            response = requests.get(
                f"{self.BASE_URL}/market-quote/quotes",
                headers=self.headers,
                params={"instrument_key": instrument_key},
                timeout=5,
            )
            if response.status_code != 200:
                print(f"Upstox quote error {response.status_code}: {response.text[:200]}")
                return None
            payload = response.json()
            quote = (payload.get("data") or {}).get(instrument_key)
            if not quote:
                # Some API responses are keyed by the exchange/instrument name.
                quote = next(iter((payload.get("data") or {}).values()), None)
            if not quote:
                return None

            ltp = float(quote.get("last_price") or quote.get("ltp") or 0)
            if ltp <= 0:
                return None
            ohlc = quote.get("ohlc") or {}
            open_price = float(ohlc.get("open") or quote.get("open") or ltp)
            high = float(ohlc.get("high") or quote.get("high") or ltp)
            low = float(ohlc.get("low") or quote.get("low") or ltp)
            prev_close = float(ohlc.get("close") or quote.get("close") or 0)
            change = ltp - prev_close if prev_close else float(quote.get("net_change") or 0)
            change_percent = float(change / prev_close * 100) if prev_close else 0.0

            timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
            ts_value = quote.get("timestamp")
            if ts_value:
                try:
                    parsed_timestamp = datetime.fromisoformat(str(ts_value).replace("Z", "+00:00"))
                    if parsed_timestamp.tzinfo is not None:
                        parsed_timestamp = parsed_timestamp.astimezone(ZoneInfo("Asia/Kolkata"))
                    timestamp = parsed_timestamp.replace(tzinfo=None)
                except Exception:
                    pass

            return {
                "symbol": symbol,
                "price": ltp,
                "change": float(change),
                "change_percent": float(change_percent),
                "open": open_price,
                "high": high,
                "low": low,
                "volume": int(float(quote.get("volume") or 0)),
                "timestamp": timestamp,
                "source": "Upstox Live V3",
            }
        except Exception as exc:
            print(f"Upstox live quote failed: {exc}")
            return None

    def get_history(self, symbol: str, interval: str = "1minute", days: int = 5) -> Optional[pd.DataFrame]:
        if not self.is_configured():
            return None
        instrument_key = self.get_instrument_key(symbol)
        if not instrument_key:
            return None

        interval_map = {
            "1m": ("minutes", "1"),
            "5m": ("minutes", "5"),
            "15m": ("minutes", "15"),
            "30m": ("minutes", "30"),
            "1h": ("hours", "1"),
            "1d": ("days", "1"),
        }
        unit, interval_value = interval_map.get(interval, ("minutes", "1"))
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        from_date = (now - timedelta(days=days)).date()
        to_date = now.date()
        if unit == "minutes" and int(interval_value) <= 15:
            request_window_days = 28
        elif unit in {"minutes", "hours"}:
            request_window_days = 80
        else:
            request_window_days = 3650

        try:
            rows = []
            window_end = to_date
            while window_end >= from_date:
                window_start = max(from_date, window_end - timedelta(days=request_window_days - 1))
                response = requests.get(
                    f"{self.BASE_URL}/historical-candle/{instrument_key}/{unit}/{interval_value}/{window_end}/{window_start}",
                    headers=self.headers,
                    timeout=8,
                )
                if response.status_code != 200:
                    print(f"Upstox history error {response.status_code}: {response.text[:200]}")
                    return None
                candles = (response.json().get("data") or {}).get("candles") or []
                for candle in candles:
                    if not isinstance(candle, list) or len(candle) < 5:
                        continue
                    ts, op, high, low, close = candle[:5]
                    volume = candle[5] if len(candle) > 5 else 0
                    oi = candle[6] if len(candle) > 6 else 0
                    rows.append({
                        "DateTime": pd.to_datetime(ts),
                        "Open": float(op),
                        "High": float(high),
                        "Low": float(low),
                        "Close": float(close),
                        "Volume": int(float(volume or 0)),
                        "OI": int(float(oi or 0)),
                    })
                window_end = window_start - timedelta(days=1)
            if not rows:
                return None
            frame = pd.DataFrame(rows).dropna(subset=["Close"])
            frame = frame.drop_duplicates(subset=["DateTime"]).set_index("DateTime").sort_index()
            frame.attrs["source"] = "Upstox V3 historical candles"
            return frame
        except Exception as exc:
            print(f"Upstox history failed: {exc}")
            return None

    def get_option_chain(self, symbol: str, expiry_date: Optional[str] = None) -> Dict:
        if not self.is_configured():
            return {"error": "UPSTOX_ACCESS_TOKEN is not configured"}
        instrument_key = self.get_instrument_key(symbol)
        if not instrument_key:
            return {"error": f"Upstox instrument key unavailable for {symbol}"}
        try:
            params = {"instrument_key": instrument_key}
            if expiry_date:
                params["expiry_date"] = expiry_date
            response = requests.get(
                f"{self.BASE_URL}/market-quote/option-chain",
                headers=self.headers,
                params=params,
                timeout=8,
            )
            if response.status_code != 200:
                return {"error": f"Upstox option chain failed ({response.status_code})", "details": response.text[:300]}
            payload = response.json().get("data") or []
            rows = []
            selected_expiry = expiry_date
            expiries = []
            spot = 0.0
            for record in payload:
                record_expiry = str(record.get("expiry") or record.get("expiry_date") or "")
                if record_expiry and record_expiry not in expiries:
                    expiries.append(record_expiry)
                spot = float(record.get("underlying_spot_price") or record.get("underlying_value") or spot)
                if expiry_date and record_expiry != expiry_date:
                    continue
                selected_expiry = selected_expiry or record_expiry
                strike = float(record.get("strike_price") or 0)
                if strike <= 0:
                    continue
                for option_type, key in (("CE", "call_options"), ("PE", "put_options")):
                    contract = record.get(key) or {}
                    market = contract.get("market_data") or {}
                    bid = float(market.get("bid_price") or 0)
                    ask = float(market.get("ask_price") or 0)
                    ltp = float(market.get("ltp") or 0)
                    oi = int(float(market.get("oi") or 0))
                    previous_oi = int(float(market.get("prev_oi") or market.get("previous_oi") or 0))
                    volume = int(float(market.get("volume") or 0))
                    greeks = contract.get("option_greeks") or contract.get("greeks") or {}
                    iv = float(greeks.get("iv") or contract.get("iv") or 0)
                    if bid > 0 and ask > 0 and ask < bid:
                        continue
                    rows.append({
                        "Strike": strike,
                        "Option": option_type,
                        "InstrumentKey": contract.get("instrument_key"),
                        "LTP": ltp,
                        "Bid": bid,
                        "Ask": ask,
                        "IV": iv,
                        "Delta": float(greeks.get("delta") or 0),
                        "Gamma": float(greeks.get("gamma") or 0),
                        "Theta": float(greeks.get("theta") or 0),
                        "Vega": float(greeks.get("vega") or 0),
                        "OpenInterest": oi,
                        "PreviousOpenInterest": previous_oi,
                        "Volume": volume,
                        "Expiry": record_expiry,
                    })
            if not rows:
                return {"error": "Upstox returned no option contracts"}
            if spot <= 0:
                quote = self.get_live_quote(symbol)
                spot = float((quote or {}).get("price") or 0)
            if spot <= 0:
                return {"error": "Could not determine Upstox option-chain spot price"}
            chain = pd.DataFrame(rows)
            return {
                "symbol": symbol,
                "spot": spot,
                "expiry": selected_expiry,
                "expiry_dates": expiries,
                "chain": chain,
                "timestamp": datetime.now(),
                "source": "Upstox V3 option/chain",
            }
        except Exception as exc:
            return {"error": f"Upstox option-chain fetch failed: {exc}"}

    def _resolve_mcx_instrument_key(self, symbol: str) -> Optional[str]:
        commodity = self.MCX_COMMODITY_NAMES.get(symbol.upper())
        if not commodity:
            return None

        now = datetime.now()
        if (
            self._mcx_instrument_cache_at
            and (now - self._mcx_instrument_cache_at).total_seconds() < 86400
        ):
            return self._mcx_instrument_cache.get(symbol.upper())

        try:
            response = requests.get(self.MCX_INSTRUMENT_URL, timeout=15)
            response.raise_for_status()
            text = gzip.decompress(response.content).decode("utf-8")
            rows = list(csv.DictReader(text.splitlines()))

            for asset_name, (master_name, trading_prefix) in self.MCX_COMMODITY_NAMES.items():
                matches = []
                for row in rows:
                    if row.get("instrument_type") != "FUTCOM":
                        continue
                    name = str(row.get("name") or "").strip().upper()
                    trading = str(row.get("tradingsymbol") or "").strip().upper()
                    if name != master_name.upper():
                        continue
                    if "M" in trading[len(trading_prefix):len(trading_prefix) + 2] and asset_name != "MCXNATURALGAS":
                        continue
                    expiry_text = str(row.get("expiry") or "")
                    try:
                        expiry = datetime.strptime(expiry_text[:10], "%Y-%m-%d")
                    except ValueError:
                        continue
                    if expiry.date() >= now.date():
                        matches.append((expiry, row.get("instrument_key")))

                if matches:
                    matches.sort(key=lambda item: item[0])
                    self._mcx_instrument_cache[asset_name] = matches[0][1]

            self._mcx_instrument_cache_at = now
            return self._mcx_instrument_cache.get(symbol.upper())
        except Exception as exc:
            print(f"Upstox MCX instrument master failed: {exc}")
            return self._mcx_instrument_cache.get(symbol.upper())

    def _resolve_index_instrument_key(self, symbol: str) -> Optional[str]:
        if symbol.upper() in self._resolved_index_keys:
            return self._resolved_index_keys[symbol.upper()]
        normalized_symbol = self._normalize_index_name(symbol)
        for rows in self.get_available_indices().values():
            for row in rows:
                candidates = (row["symbol"], row["name"])
                if normalized_symbol in {
                    self._normalize_index_name(candidate) for candidate in candidates
                }:
                    instrument_key = row["instrument_key"]
                    self._resolved_index_keys[symbol.upper()] = instrument_key
                    return instrument_key
        return None


upstox_client = UpstoxClient()


def get_upstox_live_quote(symbol: str) -> Optional[Dict]:
    return upstox_client.get_live_quote(symbol)


def get_upstox_index_history(symbol: str, interval: str = "1m", days: int = 5) -> Optional[pd.DataFrame]:
    return upstox_client.get_history(symbol, interval, days)


def get_upstox_option_chain(symbol: str, expiry_date: Optional[str] = None) -> Dict:
    return upstox_client.get_option_chain(symbol, expiry_date)


def get_upstox_available_indices() -> Dict:
    return upstox_client.get_available_indices()
