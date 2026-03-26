"""
Technical signal generation: Bollinger Bands, Z-Score, Historical Percentile,
and Drawdown analysis.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class SignalResult:
    name: str
    value: float
    signal: str       # "BUY", "SELL", "NEUTRAL"
    strength: float   # 0.0 – 1.0
    description: str


def bollinger_bands(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> dict:
    """
    Calculate Bollinger Bands and return band values plus signal.

    Returns dict with keys:
        upper, middle, lower, pct_b, bandwidth, signal (SignalResult)
    """
    if len(prices) < window:
        return {}

    sma = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std

    current = float(prices.iloc[-1])
    upper_val = float(upper.iloc[-1])
    lower_val = float(lower.iloc[-1])
    middle_val = float(sma.iloc[-1])
    band_width = upper_val - lower_val

    # %B: position within the bands (0 = lower, 1 = upper)
    pct_b = (current - lower_val) / band_width if band_width > 0 else 0.5
    bandwidth = band_width / middle_val * 100 if middle_val > 0 else 0.0

    if pct_b <= 0.05:
        signal = "BUY"
        strength = min(1.0, 1 - pct_b / 0.05)
        desc = f"Price at/below lower band ({lower_val:.2f}). Potential oversold."
    elif pct_b >= 0.95:
        signal = "SELL"
        strength = min(1.0, (pct_b - 0.95) / 0.05)
        desc = f"Price at/above upper band ({upper_val:.2f}). Potential overbought."
    else:
        signal = "NEUTRAL"
        strength = abs(pct_b - 0.5) * 2
        desc = f"%B = {pct_b:.2f}. Price within bands."

    return {
        "upper": upper,
        "middle": sma,
        "lower": lower,
        "pct_b": pct_b,
        "bandwidth": bandwidth,
        "signal": SignalResult(
            name="Bollinger Bands",
            value=round(pct_b, 4),
            signal=signal,
            strength=round(strength, 4),
            description=desc,
        ),
    }


def z_score_signal(
    prices: pd.Series,
    window: int = 52,
) -> SignalResult:
    """
    Z-Score of the current price relative to a rolling window.
    Positive Z → above average, negative Z → below average.
    """
    if len(prices) < window:
        return SignalResult("Z-Score", np.nan, "NEUTRAL", 0.0, "Insufficient data.")

    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()

    current = float(prices.iloc[-1])
    mean_val = float(rolling_mean.iloc[-1])
    std_val = float(rolling_std.iloc[-1])

    if std_val == 0:
        z = 0.0
    else:
        z = (current - mean_val) / std_val

    strength = min(1.0, abs(z) / 2)

    if z <= -1.5:
        signal = "BUY"
        desc = f"Z-Score = {z:.2f}. Price significantly below mean ({mean_val:.2f})."
    elif z >= 1.5:
        signal = "SELL"
        desc = f"Z-Score = {z:.2f}. Price significantly above mean ({mean_val:.2f})."
    else:
        signal = "NEUTRAL"
        desc = f"Z-Score = {z:.2f}. Price near historical mean ({mean_val:.2f})."

    return SignalResult(
        name="Z-Score",
        value=round(z, 4),
        signal=signal,
        strength=round(strength, 4),
        description=desc,
    )


def historical_percentile_signal(
    prices: pd.Series,
    window: int = 252,
) -> SignalResult:
    """
    Where does the current price sit within its historical distribution?
    Low percentile → potentially cheap; high percentile → potentially expensive.
    """
    if len(prices) < window:
        window = len(prices)

    recent = prices.iloc[-window:]
    current = float(prices.iloc[-1])
    percentile = float((recent < current).sum() / len(recent) * 100)

    strength = abs(percentile - 50) / 50

    if percentile <= 15:
        signal = "BUY"
        desc = f"Price at {percentile:.1f}th percentile of last {window} sessions. Historically low."
    elif percentile >= 85:
        signal = "SELL"
        desc = f"Price at {percentile:.1f}th percentile of last {window} sessions. Historically high."
    else:
        signal = "NEUTRAL"
        desc = f"Price at {percentile:.1f}th percentile of last {window} sessions."

    return SignalResult(
        name="Historical Percentile",
        value=round(percentile, 2),
        signal=signal,
        strength=round(strength, 4),
        description=desc,
    )


def drawdown_signal(prices: pd.Series) -> dict:
    """
    Compute drawdown series and signal based on current drawdown level.

    Returns dict with keys:
        drawdown_series, current_drawdown_pct, max_drawdown_pct, signal (SignalResult)
    """
    rolling_max = prices.cummax()
    drawdown = (prices - rolling_max) / rolling_max * 100

    current_dd = float(drawdown.iloc[-1])
    max_dd = float(drawdown.min())

    # Relative severity: how deep is current DD vs max?
    relative = current_dd / max_dd if max_dd < 0 else 0.0
    strength = min(1.0, abs(current_dd) / 30)

    if current_dd <= -25:
        signal = "BUY"
        desc = f"Current drawdown {current_dd:.1f}% (max: {max_dd:.1f}%). Deep correction — potential opportunity."
    elif current_dd <= -10:
        signal = "BUY"
        strength = min(1.0, abs(current_dd) / 25)
        desc = f"Current drawdown {current_dd:.1f}% (max: {max_dd:.1f}%). Moderate pullback."
    elif current_dd >= -2:
        signal = "SELL"
        strength = 0.3
        desc = f"Current drawdown {current_dd:.1f}%. Near all-time high — consider taking profits."
    else:
        signal = "NEUTRAL"
        desc = f"Current drawdown {current_dd:.1f}% (max: {max_dd:.1f}%)."

    return {
        "drawdown_series": drawdown,
        "current_drawdown_pct": current_dd,
        "max_drawdown_pct": max_dd,
        "relative_severity": round(relative, 4),
        "signal": SignalResult(
            name="Drawdown",
            value=round(current_dd, 4),
            signal=signal,
            strength=round(strength, 4),
            description=desc,
        ),
    }


def generate_signals(prices: pd.Series, bb_window: int = 20, zscore_window: int = 52, percentile_window: int = 252) -> list[SignalResult]:
    """
    Run all signal generators and return a list of SignalResult objects.
    """
    results = []

    bb = bollinger_bands(prices, window=bb_window)
    if bb:
        results.append(bb["signal"])

    results.append(z_score_signal(prices, window=zscore_window))
    results.append(historical_percentile_signal(prices, window=percentile_window))

    dd = drawdown_signal(prices)
    results.append(dd["signal"])

    return results


def aggregate_signal(signals: list[SignalResult]) -> tuple[str, float]:
    """
    Aggregate individual signals into a consensus signal and score.
    Returns (signal: str, score: float) where score ∈ [-1, 1].
    Negative → bearish/sell, positive → bullish/buy.
    """
    if not signals:
        return "NEUTRAL", 0.0

    score = 0.0
    for s in signals:
        if s.signal == "BUY":
            score += s.strength
        elif s.signal == "SELL":
            score -= s.strength

    score /= len(signals)

    if score >= 0.25:
        return "BUY", round(score, 4)
    elif score <= -0.25:
        return "SELL", round(score, 4)
    else:
        return "NEUTRAL", round(score, 4)
