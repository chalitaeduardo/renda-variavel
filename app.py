"""
Portfolio Analyzer — Streamlit App
"""

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.market_data import (
    get_portfolio_data,
    get_benchmark_data,
    get_price_history,
    get_treasury_yield,
    BENCHMARKS,
)
from src.opportunity_cost import (
    calculate_opportunity_cost,
    build_normalised_comparison,
)
from src.signals import (
    bollinger_bands,
    drawdown_signal,
    generate_signals,
    aggregate_signal,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tweaks ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 8px;
    }
    .signal-buy  { color: #00c896; font-weight: bold; }
    .signal-sell { color: #ff4b6e; font-weight: bold; }
    .signal-neutral { color: #f0b429; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data loaders (cached) ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_raw_portfolio() -> list[dict]:
    with open("portfolio.json", "r") as f:
        return json.load(f)["positions"]


@st.cache_data(ttl=300, show_spinner=False)
def load_portfolio_df(positions_json: str) -> pd.DataFrame:
    positions = json.loads(positions_json)
    return get_portfolio_data(positions)


@st.cache_data(ttl=300, show_spinner=False)
def load_price_history(ticker: str, period: str) -> pd.Series:
    return get_price_history(ticker, period)


@st.cache_data(ttl=3600, show_spinner=False)
def load_treasury_yield() -> float:
    return get_treasury_yield()


@st.cache_data(ttl=300, show_spinner=False)
def load_benchmark_data(benchmarks_json: str, period: str) -> pd.DataFrame:
    benchmarks = json.loads(benchmarks_json)
    return get_benchmark_data(benchmarks, period)


# ── Helpers ───────────────────────────────────────────────────────────────────
def colour_pct(val: float) -> str:
    if pd.isna(val):
        return "—"
    colour = "#00c896" if val >= 0 else "#ff4b6e"
    return f'<span style="color:{colour}">{val:+.2f}%</span>'


def signal_badge(signal: str) -> str:
    cls = {"BUY": "signal-buy", "SELL": "signal-sell"}.get(signal, "signal-neutral")
    return f'<span class="{cls}">{signal}</span>'


def fmt_currency(val: float, prefix: str = "$") -> str:
    if pd.isna(val):
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{prefix}{sign}{val:,.2f}"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    period_map = {
        "1 Month": "1mo",
        "3 Months": "3mo",
        "6 Months": "6mo",
        "1 Year": "1y",
        "2 Years": "2y",
        "5 Years": "5y",
    }
    period_label = st.selectbox("Chart Period", list(period_map.keys()), index=3)
    period = period_map[period_label]

    selected_benchmarks = st.multiselect(
        "Benchmarks",
        list(BENCHMARKS.keys()),
        default=["S&P 500", "Nasdaq 100"],
    )

    st.markdown("---")
    treasury_yield = load_treasury_yield()
    if not np.isnan(treasury_yield):
        st.metric("US 10Y Treasury Yield", f"{treasury_yield:.2f}%")
    else:
        st.caption("Treasury yield unavailable")

    refresh = st.button("🔄 Refresh Data", use_container_width=True)
    if refresh:
        st.cache_data.clear()
        st.rerun()


# ── Load data ─────────────────────────────────────────────────────────────────
raw_positions = load_raw_portfolio()
positions_json = json.dumps(raw_positions)

with st.spinner("Loading portfolio data…"):
    df = load_portfolio_df(positions_json)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_overview, tab_detail, tab_opportunity, tab_funds = st.tabs(
    ["📋 Portfolio Overview", "🔍 Asset Detail", "💡 Opportunity Cost", "📈 Fund Tracking"]
)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Portfolio Overview
# ════════════════════════════════════════════════════════════════════════════════
with tab_overview:
    st.header("Portfolio Overview")

    total_cost = df["total_cost"].sum()
    total_value = df["current_value"].sum()
    total_gl = total_value - total_cost
    total_gl_pct = total_gl / total_cost * 100 if total_cost > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Invested", f"${total_cost:,.2f}")
    col2.metric("Portfolio Value", f"${total_value:,.2f}")
    col3.metric(
        "Total Gain / Loss",
        f"${total_gl:,.2f}",
        delta=f"{total_gl_pct:+.2f}%",
        delta_color="normal",
    )
    if not np.isnan(treasury_yield):
        col4.metric("US 10Y Yield", f"{treasury_yield:.2f}%", help="Opportunity cost benchmark")

    st.markdown("---")

    # Portfolio table
    display = df[[
        "ticker", "name", "shares", "avg_cost", "current_price",
        "total_cost", "current_value", "gain_loss", "gain_loss_pct", "weight"
    ]].copy()

    display.columns = [
        "Ticker", "Name", "Shares", "Avg Cost", "Price",
        "Cost Basis", "Market Value", "Gain/Loss $", "Gain/Loss %", "Weight %"
    ]

    def style_gl(val):
        if pd.isna(val):
            return ""
        colour = "color: #00c896" if val >= 0 else "color: #ff4b6e"
        return colour

    styled = (
        display.style
        .format({
            "Avg Cost": "${:.2f}",
            "Price": "${:.2f}",
            "Cost Basis": "${:,.2f}",
            "Market Value": "${:,.2f}",
            "Gain/Loss $": "${:+,.2f}",
            "Gain/Loss %": "{:+.2f}%",
            "Weight %": "{:.1f}%",
        }, na_rep="—")
        .applymap(style_gl, subset=["Gain/Loss $", "Gain/Loss %"])
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Allocation pie chart
    st.markdown("### Portfolio Allocation")
    col_pie, col_bar = st.columns(2)

    with col_pie:
        fig_pie = px.pie(
            df,
            names="ticker",
            values="current_value",
            title="By Market Value",
            hole=0.4,
        )
        fig_pie.update_layout(margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        df_sorted = df.sort_values("gain_loss_pct", ascending=True)
        colors = ["#00c896" if v >= 0 else "#ff4b6e" for v in df_sorted["gain_loss_pct"]]
        fig_bar = go.Figure(go.Bar(
            x=df_sorted["gain_loss_pct"],
            y=df_sorted["ticker"],
            orientation="h",
            marker_color=colors,
            text=df_sorted["gain_loss_pct"].apply(lambda v: f"{v:+.1f}%" if not pd.isna(v) else ""),
            textposition="outside",
        ))
        fig_bar.update_layout(
            title="Return by Position",
            xaxis_title="Return %",
            yaxis_title="",
            margin=dict(t=40, b=40, l=60, r=40),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Asset Detail
# ════════════════════════════════════════════════════════════════════════════════
with tab_detail:
    st.header("Asset Detail")

    ticker_options = df["ticker"].tolist()
    selected_ticker = st.selectbox(
        "Select Asset",
        ticker_options,
        format_func=lambda t: f"{t} — {df.loc[df['ticker'] == t, 'name'].values[0]}",
    )

    pos_row = df[df["ticker"] == selected_ticker].iloc[0]
    pos_raw = next(p for p in raw_positions if p["ticker"] == selected_ticker)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Shares Held", f"{pos_row['shares']:.0f}")
    col_m2.metric("Avg Cost", f"${pos_row['avg_cost']:.2f}")
    col_m3.metric("Current Price", f"${pos_row['current_price']:.2f}" if not pd.isna(pos_row["current_price"]) else "—")
    col_m4.metric(
        "Total Return",
        f"${pos_row['gain_loss']:,.2f}" if not pd.isna(pos_row["gain_loss"]) else "—",
        delta=f"{pos_row['gain_loss_pct']:+.2f}%" if not pd.isna(pos_row["gain_loss_pct"]) else None,
    )

    # Purchase history
    with st.expander("Purchase History"):
        purchases_df = pd.DataFrame(pos_raw["purchases"])
        purchases_df.columns = ["Date", "Shares", "Purchase Price"]
        purchases_df["Cost"] = purchases_df["Shares"] * purchases_df["Purchase Price"]
        st.dataframe(
            purchases_df.style.format({"Purchase Price": "${:.2f}", "Cost": "${:,.2f}"}),
            hide_index=True,
            use_container_width=True,
        )

    # Price chart with Bollinger Bands
    with st.spinner(f"Loading {selected_ticker} price history…"):
        price_series = load_price_history(selected_ticker, period)

    if price_series.empty:
        st.warning("No price data available for this ticker.")
    else:
        st.markdown("### Price Chart & Bollinger Bands")
        bb_window = st.slider("Bollinger Band Window", 10, 50, 20, key="bb_window")
        bb = bollinger_bands(price_series, window=bb_window)

        fig = go.Figure()

        if bb:
            fig.add_trace(go.Scatter(
                x=bb["upper"].index, y=bb["upper"].values,
                name="Upper Band", line=dict(color="rgba(0,200,150,0.4)", dash="dash"),
            ))
            fig.add_trace(go.Scatter(
                x=bb["middle"].index, y=bb["middle"].values,
                name=f"SMA({bb_window})", line=dict(color="rgba(255,200,50,0.7)"),
            ))
            fig.add_trace(go.Scatter(
                x=bb["lower"].index, y=bb["lower"].values,
                name="Lower Band",
                line=dict(color="rgba(0,200,150,0.4)", dash="dash"),
                fill="tonexty",
                fillcolor="rgba(0,200,150,0.05)",
            ))

        fig.add_trace(go.Scatter(
            x=price_series.index, y=price_series.values,
            name=selected_ticker,
            line=dict(color="#5b9bd5", width=2),
        ))

        # Mark purchase dates
        for purchase in pos_raw["purchases"]:
            fig.add_vline(
                x=purchase["date"],
                line_dash="dot",
                line_color="orange",
                annotation_text=f"Buy @{purchase['price']}",
                annotation_position="top left",
            )

        fig.update_layout(
            title=f"{selected_ticker} — {pos_row['name']}",
            yaxis_title="Price (USD)",
            xaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=60, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Drawdown chart
        st.markdown("### Drawdown")
        dd_result = drawdown_signal(price_series)
        fig_dd = go.Figure(go.Scatter(
            x=dd_result["drawdown_series"].index,
            y=dd_result["drawdown_series"].values,
            fill="tozeroy",
            line=dict(color="#ff4b6e"),
            fillcolor="rgba(255,75,110,0.2)",
        ))
        fig_dd.update_layout(
            yaxis_title="Drawdown %",
            xaxis_title="",
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

        col_dd1, col_dd2 = st.columns(2)
        col_dd1.metric("Current Drawdown", f"{dd_result['current_drawdown_pct']:.2f}%")
        col_dd2.metric("Max Drawdown", f"{dd_result['max_drawdown_pct']:.2f}%")

        # Signals panel
        st.markdown("### Technical Signals")
        signals = generate_signals(price_series)
        consensus, score = aggregate_signal(signals)

        st.markdown(
            f"**Consensus Signal:** {signal_badge(consensus)} &nbsp; Score: `{score:+.3f}`",
            unsafe_allow_html=True,
        )

        sig_cols = st.columns(len(signals))
        for col, sig in zip(sig_cols, signals):
            with col:
                st.markdown(
                    f"**{sig.name}**<br>"
                    f"{signal_badge(sig.signal)}<br>"
                    f"<small>{sig.description}</small>",
                    unsafe_allow_html=True,
                )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Opportunity Cost
# ════════════════════════════════════════════════════════════════════════════════
with tab_opportunity:
    st.header("Opportunity Cost Analysis")
    st.caption("Compare each position's return since first purchase against Treasury 10Y and benchmarks.")

    if not selected_benchmarks:
        st.info("Select at least one benchmark in the sidebar.")
    else:
        with st.spinner("Calculating opportunity costs…"):
            oc_df = calculate_opportunity_cost(df, selected_benchmarks)

        # Summary table
        display_cols = ["ticker", "name", "since_date", "days", "asset_total_return_pct", "treasury_total_return_pct", "vs_treasury_pct"]
        for b in selected_benchmarks:
            col = f"{b}_total_return_pct"
            if col in oc_df.columns:
                display_cols.append(col)

        labels = {
            "ticker": "Ticker",
            "name": "Name",
            "since_date": "Since",
            "days": "Days",
            "asset_total_return_pct": "Asset Return %",
            "treasury_total_return_pct": "Treasury 10Y %",
            "vs_treasury_pct": "vs Treasury",
        }
        for b in selected_benchmarks:
            labels[f"{b}_total_return_pct"] = f"{b} %"

        oc_display = oc_df[display_cols].rename(columns=labels)

        fmt = {
            "Asset Return %": "{:+.2f}%",
            "Treasury 10Y %": "{:+.2f}%",
            "vs Treasury": "{:+.2f}%",
        }
        for b in selected_benchmarks:
            fmt[f"{b} %"] = "{:+.2f}%"

        def style_return(val):
            if pd.isna(val):
                return ""
            return "color: #00c896" if val >= 0 else "color: #ff4b6e"

        return_cols = [c for c in oc_display.columns if "%" in c]
        styled_oc = (
            oc_display.style
            .format(fmt, na_rep="—")
            .applymap(style_return, subset=return_cols)
        )
        st.dataframe(styled_oc, use_container_width=True, hide_index=True)

        # Individual comparison chart
        st.markdown("### Return Comparison Chart")
        oc_ticker = st.selectbox(
            "Select position",
            df["ticker"].tolist(),
            key="oc_ticker",
            format_func=lambda t: f"{t} — {df.loc[df['ticker'] == t, 'name'].values[0]}",
        )
        oc_row = oc_df[oc_df["ticker"] == oc_ticker].iloc[0]
        since = oc_row["since_date"]

        with st.spinner("Building comparison chart…"):
            cmp_df = build_normalised_comparison(oc_ticker, since, selected_benchmarks)

        if not cmp_df.empty:
            fig_cmp = go.Figure()
            for col in cmp_df.columns:
                width = 3 if col == oc_ticker else 1.5
                fig_cmp.add_trace(go.Scatter(
                    x=cmp_df.index,
                    y=cmp_df[col],
                    name=col,
                    line=dict(width=width),
                ))
            fig_cmp.add_hline(y=100, line_dash="dot", line_color="gray")
            fig_cmp.update_layout(
                title=f"{oc_ticker} vs Benchmarks (base=100, since {since})",
                yaxis_title="Normalised Return",
                margin=dict(t=60, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_cmp, use_container_width=True)
        else:
            st.warning("Could not load comparison data.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Fund Tracking
# ════════════════════════════════════════════════════════════════════════════════
with tab_funds:
    st.header("Fund & Benchmark Tracking")

    if not selected_benchmarks:
        st.info("Select at least one benchmark in the sidebar.")
    else:
        with st.spinner("Loading benchmark data…"):
            bench_df = load_benchmark_data(json.dumps(selected_benchmarks), period)

        if bench_df.empty:
            st.warning("No benchmark data available.")
        else:
            # Normalised performance chart
            fig_bench = go.Figure()
            for col in bench_df.columns:
                fig_bench.add_trace(go.Scatter(
                    x=bench_df.index,
                    y=bench_df[col],
                    name=col,
                    mode="lines",
                ))
            fig_bench.add_hline(y=100, line_dash="dot", line_color="gray", annotation_text="Base")
            fig_bench.update_layout(
                title=f"Benchmark Performance (base=100, {period_label})",
                yaxis_title="Normalised Return",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=60, b=40),
            )
            st.plotly_chart(fig_bench, use_container_width=True)

            # Summary metrics
            st.markdown("### Period Returns")
            cols = st.columns(len(bench_df.columns))
            for col_widget, bench_name in zip(cols, bench_df.columns):
                series = bench_df[bench_name].dropna()
                if not series.empty:
                    ret = float(series.iloc[-1]) - 100
                    col_widget.metric(bench_name, f"{ret:+.2f}%")

            # Correlation heatmap vs portfolio positions (optional, only when few positions)
            if len(selected_benchmarks) >= 2:
                st.markdown("### Benchmark Correlation")
                corr = bench_df.corr()
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Benchmark Correlation Matrix",
                )
                fig_corr.update_layout(margin=dict(t=60, b=40))
                st.plotly_chart(fig_corr, use_container_width=True)

            # VIX info if selected
            if "VIX" in selected_benchmarks and "VIX" in bench_df.columns:
                st.markdown("### VIX — Fear Gauge")
                vix_series = bench_df["VIX"]
                raw_vix = get_price_history("^VIX", period)
                if not raw_vix.empty:
                    current_vix = float(raw_vix.iloc[-1])
                    if current_vix >= 30:
                        vix_regime = "🔴 High Fear (>30)"
                    elif current_vix >= 20:
                        vix_regime = "🟡 Elevated (20–30)"
                    else:
                        vix_regime = "🟢 Low Volatility (<20)"
                    st.metric("Current VIX", f"{current_vix:.2f}", help=vix_regime)
                    st.caption(f"Regime: {vix_regime}")
