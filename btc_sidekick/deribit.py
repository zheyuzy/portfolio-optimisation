from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

BASE_URL = "https://www.deribit.com/api/v2/public/"


def _get(method, params=None, timeout=30):
    url = BASE_URL + method
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    if "error" in payload:
        raise RuntimeError(f"Deribit API error: {payload['error']}")
    return payload["result"]


def parse_instrument_name(name):
    parts = name.split("-")
    if len(parts) != 4:
        raise ValueError(f"not an option instrument name: {name}")
    currency, expiry, strike, kind = parts
    expiry_dt = datetime.strptime(expiry, "%d%b%y").replace(tzinfo=timezone.utc)
    return {
        "currency": currency,
        "expiry": expiry_dt,
        "strike": float(strike),
        "option_type": "call" if kind == "C" else "put",
    }


def get_instruments(currency="BTC", kind="option", expired=False):
    return _get("get_instruments", {"currency": currency, "kind": kind, "expired": str(expired).lower()})


def get_option_chain(currency="BTC"):
    rows = _get("get_book_summary_by_currency", {"currency": currency, "kind": "option"})
    records = []
    for row in rows:
        try:
            meta = parse_instrument_name(row["instrument_name"])
        except ValueError:
            continue
        records.append({
            "instrument_name": row["instrument_name"],
            "expiry": meta["expiry"],
            "strike": meta["strike"],
            "option_type": meta["option_type"],
            "mark_iv": row.get("mark_iv"),
            "underlying_price": row.get("underlying_price"),
            "bid_price": row.get("bid_price"),
            "ask_price": row.get("ask_price"),
            "mark_price": row.get("mark_price"),
            "open_interest": row.get("open_interest"),
            "volume": row.get("volume"),
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)
    return df


def get_historical_volatility(currency="BTC"):
    rows = _get("get_historical_volatility", {"currency": currency})
    df = pd.DataFrame(rows, columns=["timestamp_ms", "volatility_pct"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df.drop(columns=["timestamp_ms"])


def get_dvol(currency="BTC", resolution=3600, start_ms=None, end_ms=None):
    if end_ms is None:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if start_ms is None:
        start_ms = end_ms - 365 * 24 * 3600 * 1000
    params = {"currency": currency, "resolution": resolution,
              "start_timestamp": start_ms, "end_timestamp": end_ms}
    result = _get("get_volatility_index_data", params)
    df = pd.DataFrame(result["data"], columns=["timestamp_ms", "open", "high", "low", "close"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df.drop(columns=["timestamp_ms"])


def get_ohlcv(instrument_name="BTC-PERPETUAL", resolution=1440, start_ms=None, end_ms=None):
    if end_ms is None:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if start_ms is None:
        start_ms = end_ms - 365 * 24 * 3600 * 1000
    params = {"instrument_name": instrument_name, "resolution": resolution,
              "start_timestamp": start_ms, "end_timestamp": end_ms}
    result = _get("get_tradingview_chart_data", params)
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(result["ticks"], unit="ms", utc=True),
        "open": result["open"],
        "high": result["high"],
        "low": result["low"],
        "close": result["close"],
        "volume": result["volume"],
    })
    return df


def get_funding_rate_history(instrument_name="BTC-PERPETUAL", start_ms=None, end_ms=None):
    if end_ms is None:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if start_ms is None:
        start_ms = end_ms - 365 * 24 * 3600 * 1000
    rows = _get("get_funding_rate_history", {
        "instrument_name": instrument_name,
        "start_timestamp": start_ms,
        "end_timestamp": end_ms,
    })
    df = pd.DataFrame(rows)
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df
