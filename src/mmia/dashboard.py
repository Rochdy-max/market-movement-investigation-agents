"""Financial views and trace projections for the local Streamlit app."""

import pandas as pd
import plotly.graph_objects as go

from .data.universe import MARKET_INDEX

TEAL, NAVY, RED, GOLD = "#00796E", "#234E84", "#C44051", "#AC6000"


def portfolio(prices, weights, day):
    """Fixed daily target weights. Never silently drop a missing position."""
    cols = list(weights)
    adj = prices.loc[:day].reindex(columns=[*cols, MARKET_INDEX])
    returns = adj.where(adj > 0).pct_change(fill_method=None)
    changes = returns[cols].mul(pd.Series(weights), axis=1)
    daily = pd.DataFrame(
        {"Portfolio": changes.sum(axis=1, min_count=len(cols)), "CAC 40": returns[MARKET_INDEX]}
    )
    holdings = pd.DataFrame(
        {
            "Weight": pd.Series(weights),
            "Adjusted EUR": adj.loc[day, cols],
            "Day %": 100 * returns.loc[day, cols],
            "Impact (bp)": changes.loc[day] * 10000,
        }
    )
    return daily, holdings


def style(fig, height):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 0, "r": 12, "t": 8, "b": 8},
        font={"family": "Arial, sans-serif", "color": "#405974", "size": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "#142D47", "font_color": "white"},
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0},
    )
    fig.update_yaxes(gridcolor="#E4EBF1", zerolinecolor="#8FA7BC")
    fig.update_xaxes(showgrid=False)
    return fig


def performance(daily, sessions):
    # Restart both series after a gap instead of inventing a flat day.
    window = daily.tail(sessions)
    gaps = window.isna().any(axis=1)
    if gaps.any():
        window = window.loc[gaps[gaps].index[-1] :]
    indexed = (1 + window).copy()
    indexed.iloc[0] = 1
    indexed = indexed.cumprod() * 100
    fig = go.Figure()
    for col, color, dash in [("Portfolio", TEAL, "solid"), ("CAC 40", NAVY, "dot")]:
        fig.add_scatter(
            x=indexed.index,
            y=indexed[col],
            name=col,
            mode="lines",
            line={"color": color, "width": 2.7, "dash": dash},
            hovertemplate="%{y:.2f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(hovermode="x unified")
    fig.add_hline(y=100, line_color="#9CAFC2", line_width=1)
    return style(fig, 310), len(window)


def impact(series):
    series = series.dropna().sort_values()
    fig = go.Figure(
        go.Bar(
            x=series,
            y=series.index,
            orientation="h",
            marker_color=[RED if x < 0 else TEAL for x in series],
            text=[f"{x:+.1f}" for x in series],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y} · %{x:+.2f} bp<extra></extra>",
        )
    )
    if len(series):
        span = max(abs(series).max(), 1)
        fig.update_xaxes(
            range=[min(series.min(), 0) - 0.26 * span, max(series.max(), 0) + 0.26 * span]
        )
    fig.update_yaxes(showgrid=False)
    return style(fig, 310)


def security_chart(prices, ticker, day, sessions, flagged):
    series = prices.loc[:day, ticker].tail(sessions)
    fig = go.Figure(
        go.Scatter(
            x=series.index,
            y=series,
            mode="lines",
            name=ticker,
            line={"color": NAVY, "width": 2.5},
            hovertemplate="%{x|%d %b %Y} · €%{y:.2f}<extra></extra>",
        )
    )
    if flagged and pd.notna(series.iloc[-1]):
        fig.add_scatter(
            x=[series.index[-1]],
            y=[series.iloc[-1]],
            mode="markers",
            marker={"size": 13, "color": RED, "symbol": "diamond"},
            name="Flagged session",
            hovertemplate="Flagged · €%{y:.2f}<extra></extra>",
        )
    fig.update_yaxes(tickprefix="€")
    return style(fig, 290)


def route(events, ticker):
    """Return observed handoffs in execution order, including repeated nodes."""
    return [
        {
            "Step": i,
            "Agent": e["from"].replace("_", " ").title(),
            "Next": e["to"].strip("_").replace("_", " ").title(),
            "Reason": e["condition"].replace("_", " "),
        }
        for i, e in enumerate(
            (v for v in events if v["event"] == "transition" and v.get("ticker") == ticker), 1
        )
    ]


def route_chart(steps):
    fig = go.Figure()
    ids = [s["Step"] for s in steps]
    colors = [
        GOLD
        if s["Reason"] in ("revision requested", "revision limit", "source failure")
        else NAVY
        if s["Agent"] == "Synthesize"
        else TEAL
        for s in steps
    ]
    fig.add_scatter(
        x=ids,
        y=[-i for i in ids],
        mode="lines+markers+text",
        marker={"color": colors, "size": 25},
        line={"color": "#BDD0DF", "width": 3, "shape": "hv"},
        text=ids,
        textposition="middle center",
        textfont={"color": "white", "size": 11},
        customdata=[[s["Agent"], s["Next"], s["Reason"]] for s in steps],
        hovertemplate="%{customdata[0]} → %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
    )
    for s in steps:
        i = s["Step"]
        fig.add_annotation(
            x=i,
            y=-i,
            text=s["Agent"],
            showarrow=False,
            xanchor="left" if i <= len(ids) / 2 else "right",
            xshift=20 if i <= len(ids) / 2 else -20,
        )
    fig.update_xaxes(visible=False, range=[0, len(ids) + 1])
    fig.update_yaxes(visible=False, range=[-len(ids) - 0.6, -0.4])
    return style(fig, max(310, len(ids) * 46))
