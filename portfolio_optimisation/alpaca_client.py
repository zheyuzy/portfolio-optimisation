from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

import pandas as pd

BASE_URL = "https://data.alpaca.markets/v2/stocks/bars"


def _headers():
    key_id = os.environ.get("ALPACA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise RuntimeError(
            "Alpaca API keys missing. Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY "
            "(free paper-trading keys from alpaca.markets). Never hard-code keys."
        )
    return {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}


def _request(params, timeout=30):
    url = BASE_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def get_bars(symbols, start, end=None, timeframe="1Day", adjustment="all", feed="iex", limit=10000):
    if isinstance(symbols, str):
        symbols = [symbols]
    params = {
        "symbols": ",".join(symbols),
        "timeframe": timeframe,
        "start": str(start),
        "adjustment": adjustment,
        "feed": feed,
        "limit": limit,
    }
    if end is not None:
        params["end"] = str(end)
    frames = []
    while True:
        payload = _request(params)
        for symbol, bars in (payload.get("bars") or {}).items():
            if not bars:
                continue
            df = pd.DataFrame(bars)
            df = df.rename(columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
            df["symbol"] = symbol
            frames.append(df[["symbol", "timestamp", "open", "high", "low", "close", "volume"]])
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    if not frames:
        return pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def close_panel(symbols, start, end=None, adjustment="all"):
    bars = get_bars(symbols, start, end, adjustment=adjustment)
    if bars.empty:
        return pd.DataFrame()
    panel = bars.pivot(index="timestamp", columns="symbol", values="close").sort_index()
    panel.index = pd.to_datetime(panel.index).tz_localize(None).normalize()
    return panel
