"""Euronext investigation desk. Run with streamlit run app.py."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from mmia.cli import _run_investigation
from mmia.config import get_settings
from mmia.dashboard import impact, performance, portfolio, route, route_chart, security_chart
from mmia.data.portfolio_db import get_positions, list_reviews, record_human_review
from mmia.data.universe import MARKET_INDEX, NAME_BY_TICKER, SECTOR_BY_TICKER
from mmia.schemas import HumanReviewStatus

st.set_page_config(page_title="Euronext | Investigation desk", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:3.4rem;max-width:1540px}
[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"]{
 background:white;border:1px solid #dae3ec;border-radius:14px}
[data-testid="stMetric"]{padding:14px 18px;min-height:110px}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-weight:650;letter-spacing:-.04em}
h1,h2,h3{letter-spacing:-.035em}
.eyebrow{font-size:.75rem;letter-spacing:.14em;font-weight:750;color:#006d65}
[data-testid="stSidebar"]{border-right:1px solid #dae3ec}
button[data-baseweb="tab"]{font-weight:600}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_prices(path, modified):
    return (
        pd.read_csv(path, parse_dates=["date"])
        .pivot(index="date", columns="ticker", values="adj")
        .sort_index()
    )


def plot(fig):
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "scrollZoom": False},
    )


def pct(value):
    return "N/A" if pd.isna(value) else f"{value:+.2%}"


def run_label(path):
    try:
        r = json.loads(path.read_text())
        return f"{r['as_of_date']} · {r['provider'].title()} · {r['run_id'][:8]}"
    except (OSError, ValueError, KeyError):
        return path.name


settings = get_settings()
db = settings.resolved_portfolio_db()
source = settings.resolved_snapshot_dir() / "prices.csv"
with st.sidebar:
    st.markdown('<div class="eyebrow">MMIA &nbsp; / &nbsp; EURONEXT</div>', unsafe_allow_html=True)
    st.subheader("Investigation desk")
    st.caption("Synthetic equities · Paris")
    if not source.exists() or not db.exists():
        st.info("Initialize the demo portfolio first.")
        st.code("mmia init-data")
        st.stop()
    prices = load_prices(source, source.stat().st_mtime_ns)
    dates = prices[MARKET_INDEX].dropna().index
    st.divider()
    st.markdown("**New investigation**")
    provider = st.radio(
        "Engine",
        ["replay", "ollama"],
        format_func=lambda x: {"ollama": "Local Ollama", "replay": "Offline replay"}[x],
        horizontal=True,
    )
    date = st.date_input(
        "Trading day",
        min(max(pd.Timestamp("2023-10-27"), dates.min()), dates.max()),
        min_value=dates.min(),
        max_value=dates.max(),
    )
    valid = pd.Timestamp(date) in dates
    if not valid:
        st.warning("No benchmark session on this date.")
    if st.button("Investigate", type="primary", disabled=not valid, width="stretch"):
        try:
            with st.spinner("Checking prices, factors and news…"):
                result = asyncio.run(_run_investigation(date.isoformat(), provider))
            st.session_state["saved"] = next(
                settings.reports_dir.glob(f"report_*_{result.run_id[:8]}.json")
            )
        except Exception as exc:  # noqa: BLE001 - handle backend failures at the UI boundary.
            st.error(f"Investigation failed. Check local services. {exc}")
    files = sorted(
        settings.reports_dir.glob("report_*.json"), key=lambda f: f.stat().st_mtime, reverse=True
    )
    if not files:
        st.info("Select Investigate to create your first report.")
        st.stop()
    st.divider()
    if st.session_state.get("saved") not in files:
        st.session_state["saved"] = files[0]
    path = st.selectbox("Saved investigation", files, format_func=run_label, key="saved")
    sessions = st.select_slider("Chart window · sessions", options=[20, 60, 120, 250], value=60)
    st.caption(
        "Charts and decisions follow the saved investigation. New settings apply when you run Investigate."
    )

try:
    report = json.loads(path.read_text())
    day = pd.Timestamp(report["as_of_date"])
    notes = {n["ticker"]: n for n in report["investigations"]}
except (OSError, ValueError, KeyError):
    st.error("This report cannot be read. Select another investigation.")
    st.stop()
if day not in dates:
    st.error("The selected report is outside the available benchmark sessions.")
    st.stop()
positions = get_positions(db, report["as_of_date"])
if not positions:
    st.error("No portfolio weights available. Run mmia init-data.")
    st.stop()
weights = {p.ticker: p.weight for p in positions}
daily, holdings = portfolio(prices, weights, day)
holdings["Sector"] = holdings.index.map(SECTOR_BY_TICKER)
holdings["Flag"] = holdings.index.isin(notes)
log = settings.traces_dir / Path(report["trace_path"]).name
events = []
if log.is_file():
    try:
        events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    except ValueError:
        st.warning("Trace incomplete. Raw JSONL is available in Agent path.")
history = list_reviews(db, report["run_id"])
latest = {r["ticker"]: r["status"] for r in history}
st.markdown(
    '<div class="eyebrow">EQUITY RESEARCH &nbsp; / &nbsp; DAILY CLOSE</div>', unsafe_allow_html=True
)
title, badge = st.columns([3, 1])
title.title("Portfolio monitor")
badge.markdown(f"**{day:%d %b %Y}**  \n{report['provider'].title()} · {report['model']}")
st.caption(
    f"Synthetic Euronext basket  /  {len(weights)} equities  /  EUR  /  Run {report['run_id'][:8]}"
)
ret, bench = daily.iloc[-1]
cards = st.columns(4)
cards[0].metric("Portfolio · 1 day", pct(ret))
cards[1].metric("CAC 40 · 1 day", pct(bench))
cards[2].metric(
    "Active return", "N/A" if pd.isna(ret - bench) else f"{(ret - bench) * 10000:+.1f} bp"
)
cards[3].metric("Flagged securities", f"{len(notes)} / {len(weights)}")
if pd.isna(ret):
    st.warning("Incomplete prices. The daily portfolio return and active return are unavailable.")
if any(n["root_cause"] == "data_quality_problem" for n in notes.values()):
    st.warning(
        "Confirmed data fault. Returns include uncorrected prices and should not be interpreted as economic performance."
    )
if any(n.get("synthesis_mode") == "rules_cache_miss" for n in notes.values()):
    st.warning(
        "Recording unavailable for at least one security. Local rules supplied the fallback."
    )
if any(n["status"] in {"source_failure", "unverified"} for n in notes.values()):
    st.warning(
        "Some investigations failed or could not be verified. Inspect Evidence before review."
    )
overview, detail, evidence, agents, review = st.tabs(
    ["Overview", "Price analysis", "Evidence", "Agent path", "Review & export"]
)
with overview:
    left, right = st.columns([1.55, 1])
    with left.container(border=True):
        st.subheader("Portfolio vs CAC 40")
        fig, nobs = performance(daily, sessions)
        st.caption(f"Base 100 · {nobs} sessions · daily rebalancing at fixed weights")
        if nobs > 1:
            plot(fig)
        else:
            st.info("Insufficient continuous prices for this window.")
        if nobs < min(sessions, len(daily)):
            st.caption("Series restarted after a missing return.")
    with right.container(border=True):
        st.subheader("Sector impact")
        st.caption("Contribution to today's return · basis points")
        sectors = holdings.groupby("Sector")["Impact (bp)"].agg(
            lambda values: values.sum(skipna=False)
        )
        if sectors.isna().any():
            st.warning("Incomplete sectors omitted.")
        plot(impact(sectors))
    st.subheader("Holdings")
    sector = st.selectbox("Filter by sector", ["All sectors", *sorted(holdings.Sector.unique())])
    table = holdings if sector == "All sectors" else holdings[holdings.Sector == sector]
    table = table.sort_values("Impact (bp)", key=lambda x: x.abs(), ascending=False).copy()
    table["Weight"] *= 100
    table.index.name = "Ticker"
    st.dataframe(
        table,
        column_config={
            "Day %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Weight": st.column_config.NumberColumn(format="%.1f%%"),
            "Adjusted EUR": st.column_config.NumberColumn(format="%.2f"),
            "Impact (bp)": st.column_config.NumberColumn(format="%+.2f"),
        },
        width="stretch",
    )
    st.caption(
        f"Adjusted prices · portfolio weights dated {positions[0].as_of_date} · 100 bp = 1 percentage point."
    )
with detail:
    ticker = st.selectbox(
        "Security",
        list(dict.fromkeys([*notes, *weights])),
        format_func=lambda t: f"{NAME_BY_TICKER.get(t, t)} · {t}",
    )
    with st.container(border=True):
        st.subheader(f"{ticker} · adjusted close")
        if ticker in prices:
            plot(security_chart(prices, ticker, day, sessions, ticker in notes))
        else:
            st.warning("Price history unavailable.")
        metric = next(
            (
                e["result"]
                for e in events
                if e["event"] == "detector_result" and e.get("ticker") == ticker
            ),
            None,
        )
        if metric:
            st.write("**Triggered checks**", ", ".join(metric["triggered_by"]).replace("_", " "))
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Volatility z": metric["z_vol"],
                            "Market residual z": metric["z_market_residual"],
                            "Market + sector z": metric["z_bifactor_residual"],
                            "Hampel": metric["hampel_score"],
                        }
                    ]
                ),
                hide_index=True,
            )
        elif ticker not in notes:
            st.caption("No investigation for this security on the selected day.")
        else:
            st.caption("Detector details unavailable in this trace.")
    st.caption(
        "The marker identifies the investigated session only. Zoom by dragging and double-click to reset."
    )
with evidence:
    if not notes:
        st.info("No flagged securities on this session.")
    articles = {
        item["doc_id"]: item
        for e in events
        if e.get("tool") == "search_news_snapshot" and e["event"] == "mcp_call_finished"
        for item in (e.get("result") or {}).get("results", [])
    }
    for t, n in notes.items():
        with st.container(border=True):
            st.subheader(
                f"{NAME_BY_TICKER.get(t, t)} · {n['root_cause'].replace('_', ' ').title()}"
            )
            st.caption(
                f"{t}  /  {n['status']}  /  {n.get('synthesis_mode', 'unknown')}  /  review · {latest.get(t, 'pending')}"
            )
            st.text(n["summary"])
            if n.get("uncertainty_note"):
                st.text(n["uncertainty_note"])
            for view in n.get("competing_hypotheses", []):
                st.caption(f"{view['cause'].replace('_', ' ').title()} · {view['rationale']}")
            for doc in n.get("cited_doc_ids", []):
                item = articles.get(doc)
                if item:
                    st.text(item["headline"])
                    st.caption(f"{doc} · {item['source']} · {item['published_at']}")
                    st.text(item["snippet"])
                else:
                    st.warning(f"Source unavailable in trace · {doc}")
            with st.expander(f"{t} · verification details"):
                st.json(n)
with agents:
    st.subheader("Execution metrics")
    calls = [e for e in events if e["event"] == "mcp_call_finished"]
    wall = next((e.get("wall_ms") for e in events if e["event"] == "run_finished"), None)
    stats = st.columns(4)
    stats[0].metric("Run time", f"{wall / 1000:.2f} s" if wall is not None else "N/A")
    stats[1].metric("Tool calls", len(calls) if events else "N/A")
    stats[2].metric(
        "Input / output tokens",
        f"{report['total_prompt_tokens']:,} / {report['total_completion_tokens']:,}",
    )
    stats[3].metric("Estimated API cost", f"${report['estimated_cost_usd']:.4f}")
    if not events:
        st.info("No readable trace for this investigation.")
    elif notes:
        focus = st.radio(
            "Follow a security", list(notes), horizontal=True, key=f"route_{path.name}"
        )
        steps = route(events, focus)
        if steps:
            a, b = st.columns([1, 1.3])
            with a.container(border=True):
                st.subheader("Agent path")
                st.caption("Hover over each step to inspect its routing decision.")
                plot(route_chart(steps))
            with b.container(border=True):
                st.subheader("Agent handoffs")
                st.dataframe(pd.DataFrame(steps)[["Step", "Agent", "Reason"]], hide_index=True)
                for event in events:
                    if event.get("ticker") != focus:
                        continue
                    if event["event"] == "factor_attribution_rejected":
                        st.warning(
                            f"Rejected {event['proposed']} attribution. Dominant component · {event['dominant']}."
                        )
                    if event["event"] == "grounding_check" and not event["passed"]:
                        st.warning("Evidence check failed. " + " ".join(event.get("issues", [])))
                st.caption("Human review queues a draft. Decisions are recorded separately.")
        else:
            st.info("This trace has no recorded transitions.")
        with st.expander("Tool timings · all securities"):
            st.dataframe(
                [{k: c.get(k) for k in ("tool", "attempt", "status", "latency_ms")} for c in calls],
                hide_index=True,
            )
    if log.exists():
        st.download_button("Download trace", log.read_bytes(), log.name)
        with st.expander("Raw events"):
            st.json(events, expanded=False)
with review:
    st.subheader("Analyst review")
    if notes:
        target = st.selectbox("Review security", list(notes), key=f"target_{path.name}")
        key = report["run_id"] + target
        st.text(notes[target]["summary"])
        st.caption("Current decision · " + latest.get(target, "Pending"))
        with st.form(key, clear_on_submit=True):
            decision = st.radio("Decision", ["escalated", "approved", "rejected"], horizontal=True)
            comment = st.text_area("Reviewer notes")
            if st.form_submit_button("Save review", type="primary"):
                record_human_review(
                    db, report["run_id"], target, HumanReviewStatus(decision), comment
                )
                st.rerun()
    else:
        st.info("No investigations require review.")
    if history:
        st.dataframe(history, hide_index=True)
    st.subheader("Export investigation")
    st.caption("The draft stays unchanged. The JSON bundle includes the full review history.")
    md = path.with_suffix(".md")
    c1, c2, c3 = st.columns(3)
    if md.exists():
        c1.download_button("Draft · Markdown", md.read_bytes(), md.name)
    c2.download_button(
        "Report + reviews · JSON",
        json.dumps({"report": report, "reviews": history}, indent=2),
        path.stem + "_reviewed.json",
        "application/json",
    )
    c3.download_button("Holdings · CSV", holdings.to_csv(), path.stem + "_holdings.csv", "text/csv")
