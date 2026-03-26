"""
Market data fetching and portfolio calculations using yfinance.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional


BENCHMARKS = {
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "MSCI World": "URTH",
    "MSCI China": "MCHI",
    "STOXX 600": "EXSA.DE",
    "VIX": "^VIX",
}

TREASURY_10Y_TICKER = "^TNX"


def calculate_weighted_avg_cost(purchases: list[dict]) -> tuple[float, float]:
    """Return (total_shares, weighted_avg_price) for a list of purchase dicts."""
    total_cost = sum(p["shares"] * p["price"] for p in purchases)
    total_shares = sum(p["shares"] for p in purchases)
    avg_price = total_cost / total_shares if total_shares > 0 else 0.0
    return total_shares, avg_price


def get_current_prices(tickers: list[str]) -> dict[str, float]:
    """Fetch latest prices for a list of tickers. Returns {ticker: price}."""
    if not tickers:
        return {}

    data = yf.download(tickers, period="5d", auto_adjust=True, progress=False)

    prices = {}
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
        for ticker in tickers:
            if ticker in close.columns:
                series = close[ticker].dropna()
                if not series.empty:
                    prices[ticker] = float(series.iloc[-1])
    else:
        # Single ticker
        series = data["Close"].dropna()
        if not series.empty:
            prices[tickers[0]] = float(series.iloc[-1])

    return prices


def get_portfolio_data(positions: list[dict]) -> pd.DataFrame:
    """
    Build a portfolio DataFrame with cost basis, current prices, and P&L.

    Columns: ticker, name, shares, avg_cost, current_price,
             total_cost, current_value, gain_loss, gain_loss_pct,
             first_purchase_date, weight
    """
    tickers = [p["ticker"] for p in positions]
    prices = get_current_prices(tickers)

    rows = []
    for pos in positions:
        ticker = pos["ticker"]
        shares, avg_cost = calculate_weighted_avg_cost(pos["purchases"])
        current_price = prices.get(ticker, np.nan)
        total_cost = shares * avg_cost
        current_value = shares * current_price if not np.isnan(current_price) else np.nan
        gain_loss = current_value - total_cost if not np.isnan(current_value) else np.nan
        gain_loss_pct = (gain_loss / total_cost * 100) if (total_cost > 0 and not np.isnan(gain_loss)) else np.nan
        first_purchase = min(p["date"] for p in pos["purchases"])

        rows.append({
            "ticker": ticker,
            "name": pos["name"],
            "currency": pos.get("currency", "USD"),
            "shares": shares,
            "avg_cost": avg_cost,
            "current_price": current_price,
            "total_cost": total_cost,
            "current_value": current_value,
            "gain_loss": gain_loss,
            "gain_loss_pct": gain_loss_pct,
            "first_purchase_date": first_purchase,
        })

    df = pd.DataFrame(rows)

    # Portfolio weight
    total_value = df["current_value"].sum()
    df["weight"] = (df["current_value"] / total_value * 100) if total_value > 0 else 0.0

    return df


def get_price_history(ticker: str, period: str = "1y") -> pd.Series:
    """Return adjusted close price series for a single ticker."""
    data = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if data.empty:
        return pd.Series(dtype=float)
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()


def get_benchmark_data(selected_benchmarks: list[str], period: str = "1y") -> pd.DataFrame:
    """
    Fetch price history for selected benchmark names.
    Returns a DataFrame of normalised (base=100) price series.
    """
    tickers = {name: BENCHMARKS[name] for name in selected_benchmarks if name in BENCHMARKS}
    if not tickers:
        return pd.DataFrame()

    ticker_list = list(tickers.values())
    raw = yf.download(ticker_list, period=period, auto_adjust=True, progress=False)

    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]]
        close.columns = [ticker_list[0]]

    result = pd.DataFrame(index=close.index)
    for name, sym in tickers.items():
        if sym in close.columns:
            series = close[sym].dropna()
            if not series.empty:
                result[name] = series / series.iloc[0] * 100

    return result


def get_treasury_yield() -> float:
    """Return the current US 10Y Treasury yield (annualised %)."""
    data = yf.download(TREASURY_10Y_TICKER, period="5d", auto_adjust=True, progress=False)
    if data.empty:
        return np.nan
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    series = close.dropna()
    return float(series.iloc[-1]) if not series.empty else np.nan
