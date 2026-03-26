"""
Opportunity cost analysis: compare portfolio/asset returns vs Treasury yield
and selectable market benchmarks.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from src.market_data import get_price_history, BENCHMARKS, TREASURY_10Y_TICKER


def _annualised_return(start_price: float, end_price: float, days: int) -> float:
    """Convert a total return to annualised percentage."""
    if start_price <= 0 or days <= 0:
        return np.nan
    total = (end_price / start_price) - 1
    years = days / 365.25
    return ((1 + total) ** (1 / years) - 1) * 100


def get_asset_return_since(ticker: str, since_date: str) -> dict:
    """
    Calculate total and annualised return for *ticker* since *since_date*.
    Returns dict with keys: total_return_pct, annualised_return_pct, days.
    """
    try:
        start = datetime.strptime(since_date, "%Y-%m-%d")
        today = datetime.today()
        days = (today - start).days
        if days <= 0:
            return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": 0}

        period_str = f"{max(days + 5, 30)}d"
        data = yf.download(ticker, period=period_str, auto_adjust=True, progress=False)
        if data.empty:
            return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": days}

        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()

        if len(close) < 2:
            return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": days}

        # Find closest date to since_date
        close.index = pd.to_datetime(close.index)
        available = close[close.index >= pd.Timestamp(since_date)]
        if available.empty:
            available = close

        start_price = float(available.iloc[0])
        end_price = float(close.iloc[-1])
        total_return = (end_price / start_price - 1) * 100
        ann_return = _annualised_return(start_price, end_price, days)

        return {
            "total_return_pct": total_return,
            "annualised_return_pct": ann_return,
            "days": days,
        }
    except Exception:
        return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": 0}


def get_treasury_return_since(since_date: str) -> dict:
    """
    Estimate the Treasury 10Y equivalent return since *since_date*.
    Uses the yield at that date as a proxy for annualised return.
    """
    try:
        start = datetime.strptime(since_date, "%Y-%m-%d")
        today = datetime.today()
        days = (today - start).days
        if days <= 0:
            return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": 0}

        data = yf.download(TREASURY_10Y_TICKER, period="5y", auto_adjust=True, progress=False)
        if data.empty:
            return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": days}

        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.index = pd.to_datetime(close.index)

        available = close[close.index >= pd.Timestamp(since_date)]
        yield_at_start = float(available.iloc[0]) if not available.empty else float(close.iloc[-1])

        # Simple approximation: annualised yield used as compound return
        years = days / 365.25
        total_return = ((1 + yield_at_start / 100) ** years - 1) * 100

        return {
            "total_return_pct": total_return,
            "annualised_return_pct": yield_at_start,
            "days": days,
            "yield_pct": yield_at_start,
        }
    except Exception:
        return {"total_return_pct": np.nan, "annualised_return_pct": np.nan, "days": 0}


def calculate_opportunity_cost(
    positions: pd.DataFrame,
    selected_benchmarks: list[str],
    since_date: str | None = None,
) -> pd.DataFrame:
    """
    For each position, compare its return (since first purchase or since_date)
    against Treasury 10Y and selected benchmarks.

    Returns a DataFrame with one row per position containing return columns for
    the asset, treasury, and each selected benchmark.
    """
    rows = []
    for _, pos in positions.iterrows():
        date = since_date if since_date else pos["first_purchase_date"]
        ticker = pos["ticker"]

        asset_ret = get_asset_return_since(ticker, date)
        treasury_ret = get_treasury_return_since(date)

        row = {
            "ticker": ticker,
            "name": pos["name"],
            "since_date": date,
            "days": asset_ret["days"],
            "asset_total_return_pct": asset_ret["total_return_pct"],
            "asset_annualised_pct": asset_ret["annualised_return_pct"],
            "treasury_total_return_pct": treasury_ret["total_return_pct"],
            "treasury_annualised_pct": treasury_ret.get("yield_pct", np.nan),
        }

        for bench_name in selected_benchmarks:
            if bench_name in BENCHMARKS:
                b_ret = get_asset_return_since(BENCHMARKS[bench_name], date)
                row[f"{bench_name}_total_return_pct"] = b_ret["total_return_pct"]
                row[f"{bench_name}_annualised_pct"] = b_ret["annualised_return_pct"]

        row["vs_treasury_pct"] = (
            row["asset_total_return_pct"] - row["treasury_total_return_pct"]
            if not np.isnan(row["asset_total_return_pct"]) and not np.isnan(row["treasury_total_return_pct"])
            else np.nan
        )

        rows.append(row)

    return pd.DataFrame(rows)


def build_normalised_comparison(
    ticker: str,
    since_date: str,
    selected_benchmarks: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame of normalised (base=100) price/yield series for *ticker*
    plus treasury and benchmarks, starting from *since_date*.
    """
    today = datetime.today()
    days = (today - datetime.strptime(since_date, "%Y-%m-%d")).days + 5
    period_str = f"{max(days, 30)}d"

    all_tickers = {ticker: ticker}
    for name in selected_benchmarks:
        if name in BENCHMARKS:
            all_tickers[name] = BENCHMARKS[name]

    result = pd.DataFrame()
    start_ts = pd.Timestamp(since_date)

    for label, sym in all_tickers.items():
        data = yf.download(sym, period=period_str, auto_adjust=True, progress=False)
        if data.empty:
            continue
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.index = pd.to_datetime(close.index)
        close = close[close.index >= start_ts]
        if not close.empty:
            result[label] = close / close.iloc[0] * 100

    return result
