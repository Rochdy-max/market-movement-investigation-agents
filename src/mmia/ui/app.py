"""Interactive local dashboard for the MMIA fictional portfolio."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
import streamlit as st

from mmia.cli import _run_investigation
from mmia.config import get_settings
from mmia.data.portfolio_db import get_positions, list_reports, submit_human_review
from mmia.data.snapshot import load_prices
from mmia.detection.quantitative import detect_anomalies
from mmia.schemas import HumanReviewStatus
from mmia.ui.data import available_market_dates, list_trace_files, load_trace_events

REVIEW_CHOICES = [
    HumanReviewStatus.APPROVED,
    HumanReviewStatus.EDITED,
    HumanReviewStatus.REJECTED,
    HumanReviewStatus.ESCALATED,
]


@st.cache_data(show_spinner=False)
def _cached_prices(snapshot_dir: str) -> dict[str, pd.DataFrame]:
    return load_prices(Path(snapshot_dir))


def _select_date(snapshot_dir: Path, key: str) -> str:
    dates = available_market_dates(snapshot_dir)
    default = "2023-10-27" if "2023-10-27" in dates else dates[-1]
    return st.selectbox(
        "Date d’analyse",
        dates,
        index=dates.index(default),
        key=key,
    )


def _portfolio_page(snapshot_dir: Path, db_path: Path) -> None:
    st.header("Portefeuille")
    as_of_date = _select_date(snapshot_dir, "portfolio_date")
    positions = get_positions(db_path)
    prices = _cached_prices(str(snapshot_dir))
    records: list[dict[str, object]] = []
    total_market_value = 0.0
    total_cost = 0.0
    for position in positions:
        price_frame = prices.get(position.ticker)
        row = (
            price_frame.loc[pd.Timestamp(as_of_date)]
            if price_frame is not None and pd.Timestamp(as_of_date) in price_frame.index
            else None
        )
        close = float(row["close"]) if row is not None else None
        market_value = close * position.quantity if close is not None else None
        position_cost = position.avg_cost * position.quantity
        if market_value is not None:
            total_market_value += market_value
            total_cost += position_cost
        records.append(
            {
                "Ticker": position.ticker,
                "Émetteur": position.issuer_name,
                "Secteur": position.sector,
                "Poids": position.weight,
                "Quantité": position.quantity,
                "Cours": close,
                "Valeur de marché": market_value,
                "Coût d'achat": position_cost,
                "P&L latent": market_value - position_cost if market_value is not None else None,
            }
        )

    first, second, third = st.columns(3)
    first.metric("Positions", len(positions))
    second.metric("Valeur estimée", f"{total_market_value:,.0f} €")
    third.metric("P&L latent", f"{total_market_value - total_cost:,.0f} €")
    st.dataframe(pd.DataFrame(records), hide_index=True)
    st.caption(
        f"Portefeuille fictif — positions enregistrées au {positions[0].as_of_date.isoformat()}. "
        f"Les cours proviennent du snapshot local à la date sélectionnée."
    )


def _anomalies_page(snapshot_dir: Path, db_path: Path) -> None:
    st.header("Anomalies quantitatives")
    as_of_date = _select_date(snapshot_dir, "anomaly_date")
    positions = get_positions(db_path)
    weights = {position.ticker: position.weight for position in positions}
    metrics = detect_anomalies(as_of_date, _cached_prices(str(snapshot_dir)), weights)
    records = [
        {
            "Ticker": metric.ticker,
            "Secteur": metric.sector,
            "Rendement": metric.simple_return,
            "Z marché": metric.z_market_index,
            "Z résidu marché": metric.z_market_residual,
            "Z résidu bifactoriel": metric.z_bifactor_residual,
            "Déclencheurs": ", ".join(metric.triggered_by),
            "Anomalie": metric.is_anomaly,
        }
        for metric in metrics
    ]
    frame = pd.DataFrame(records)
    st.metric("Anomalies détectées", int(frame["Anomalie"].sum()))
    st.dataframe(
        frame.sort_values(["Anomalie", "Rendement"], ascending=[False, True]),
        hide_index=True,
    )
    st.bar_chart(frame.set_index("Ticker")["Rendement"])
    st.caption("Détection quantitative déterministe, sans appel LLM.")


def _traces_page(traces_dir: Path) -> None:
    st.header("Traces d’investigation")
    trace_paths = list_trace_files(traces_dir)
    if not trace_paths:
        st.info(f"Aucune trace disponible dans {traces_dir}. Lancez un replay hors ligne.")
        return
    selected = st.selectbox(
        "Trace JSONL",
        trace_paths,
        format_func=lambda path: path.name,
    )
    events = load_trace_events(selected)
    transitions = [event for event in events if event.get("event") == "transition"]
    st.metric("Événements", len(events))
    if transitions:
        st.subheader("Transitions du graphe")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Ticker": event.get("ticker", ""),
                        "De": event.get("from", ""),
                        "Vers": event.get("to", ""),
                        "Condition": event.get("condition", ""),
                    }
                    for event in transitions
                ]
            ),
            hide_index=True,
        )
    with st.expander("Événements JSONL"):
        st.json(events)


def _review_page(db_path: Path) -> None:
    st.header("Revue humaine (HITL)")
    reports = list_reports(db_path, limit=50)
    if not reports:
        st.info("Aucun rapport à revoir. Lancez d’abord un replay hors ligne.")
        return
    report_by_id = {report.run_id: report for report in reports}
    selected_run = st.selectbox(
        "Rapport",
        list(report_by_id),
        format_func=lambda run_id: (
            f"{report_by_id[run_id].as_of_date} — {run_id[:8]} ({report_by_id[run_id].provider})"
        ),
    )
    report = report_by_id[selected_run]
    st.caption(f"{report.anomalies_detected} anomalie(s) | trace : {report.trace_path}")
    for note in report.investigations:
        with st.expander(
            f"{note.ticker} — {note.root_cause.value} — revue {note.review_status.value}",
            expanded=note.review_status == HumanReviewStatus.PENDING,
        ):
            st.write(note.summary)
            if note.cited_doc_ids:
                st.caption(f"Documents : {', '.join(note.cited_doc_ids)}")
            with st.form(f"review-{selected_run}-{note.ticker}"):
                default = note.review_status if note.review_status in REVIEW_CHOICES else None
                options = [None, *REVIEW_CHOICES]
                status = st.radio(
                    "Décision",
                    options,
                    index=options.index(default),
                    format_func=lambda value: value.value if value else "Choisir une décision",
                    horizontal=True,
                )
                comment = st.text_area("Commentaire analyste", value=note.human_comment)
                edited_summary = st.text_area(
                    "Résumé corrigé",
                    value=note.summary,
                    disabled=status != HumanReviewStatus.EDITED,
                )
                submitted = st.form_submit_button("Enregistrer la revue")
            if submitted:
                if status is None:
                    st.error("Choisissez une décision de revue.")
                else:
                    submit_human_review(
                        db_path,
                        selected_run,
                        note.ticker,
                        status,
                        comment=comment,
                        summary=edited_summary if status == HumanReviewStatus.EDITED else None,
                    )
                    st.success(f"Revue enregistrée : {status.value}")
                    st.rerun()


def _replay_page(snapshot_dir: Path) -> None:
    st.header("Replay hors ligne")
    st.write(
        "Lance le workflow complet avec le provider `replay` : aucun appel réseau ni clé API requis."
    )
    as_of_date = _select_date(snapshot_dir, "replay_date")
    if st.button("Lancer le replay", type="primary"):
        with st.spinner(f"Investigation du {as_of_date}…"):
            report = asyncio.run(_run_investigation(as_of_date, provider_name="replay"))
        st.success(
            f"Replay terminé — {report.anomalies_detected} anomalie(s), run {report.run_id[:8]}."
        )
        st.write(report.trace_path)
        for note in report.investigations:
            st.markdown(f"**{note.ticker} — {note.root_cause.value}**")
            st.write(note.summary)


def main() -> None:
    st.set_page_config(page_title="MMIA — Investigation marché", page_icon="📈", layout="wide")
    st.title("Market Movement Investigation Agents")
    settings = get_settings()
    snapshot_dir = settings.resolved_snapshot_dir()
    db_path = settings.resolved_portfolio_db()
    if not snapshot_dir.is_dir() or not db_path.is_file():
        st.error(
            "Données locales manquantes. Initialisez le snapshot et le portefeuille avec `mmia init-data`."
        )
        st.stop()

    page = st.sidebar.radio(
        "Navigation",
        ["Portefeuille", "Anomalies", "Traces", "Revue HITL", "Replay hors ligne"],
    )
    if page == "Portefeuille":
        _portfolio_page(snapshot_dir, db_path)
    elif page == "Anomalies":
        _anomalies_page(snapshot_dir, db_path)
    elif page == "Traces":
        _traces_page(settings.traces_dir)
    elif page == "Revue HITL":
        _review_page(db_path)
    else:
        _replay_page(snapshot_dir)


if __name__ == "__main__":
    main()
