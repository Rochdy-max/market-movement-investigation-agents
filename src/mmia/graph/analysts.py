"""Specialist evidence summaries. Scores describe support, not probabilities."""

from ..schemas import FactorDecomposition, HypothesisScore, NewsEvidence, RootCause


def factor_view(factors: FactorDecomposition, cause: RootCause) -> HypothesisScore:
    market = cause == RootCause.MARKET_EFFECT
    component = factors.market_component if market else factors.sector_component
    total = sum(
        abs(v)
        for v in (
            factors.market_component,
            factors.sector_component,
            factors.idiosyncratic_residual,
        )
    )
    label = "Market" if market else "Sector"
    if not market and not factors.peer_returns:
        return HypothesisScore(cause=cause, plausibility=0, rationale="No sector peers available.")
    aligned = component * factors.total_return > 0
    return HypothesisScore(
        cause=cause,
        plausibility=abs(component) / total if aligned and total else 0,
        rationale=f"{label} component supports the direction of the move."
        if aligned
        else f"{label} component does not support the direction of the move.",
    )


def issuer_view(ticker: str, news: list[NewsEvidence]) -> HypothesisScore:
    confirmed = any(
        ticker in item.issuer_tickers
        and item.event_type not in {"macro", "sector"}
        and item.reliability_tag == "confirmed"
        for item in news
    )
    return HypothesisScore(
        cause=RootCause.ISSUER_EVENT,
        plausibility=float(confirmed),
        rationale="Confirmed issuer coverage exists. Causality remains uncertain."
        if confirmed
        else "No confirmed issuer-specific article was retrieved.",
    )
