"""Shared Pydantic contracts between data, detection, MCP tools, skills, and LangGraph."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RootCause(str, Enum):
    MARKET_EFFECT = "market_effect"
    SECTOR_EFFECT = "sector_effect"
    ISSUER_EVENT = "issuer_event"
    DATA_QUALITY_PROBLEM = "data_quality_problem"
    MIXED = "mixed"
    UNEXPLAINED_UNCERTAIN = "unexplained_uncertain"
    SOURCE_FAILURE = "source_failure"


class DataQualityStatus(str, Enum):
    CLEAN = "clean"
    SUSPECT = "suspect"
    CONFIRMED_FAULT = "confirmed_fault"


class HumanReviewStatus(str, Enum):
    PENDING = "pending_review"
    APPROVED = "approved"
    EDITED = "edited"
    REJECTED = "rejected"
    ESCALATED = "escalated"


class PortfolioPosition(BaseModel):
    ticker: str
    issuer_name: str
    sector: str
    country: str = "FR"
    currency: str = "EUR"
    quantity: float = Field(gt=0)
    weight: float = Field(ge=0.0, le=1.0)
    avg_cost: float = Field(gt=0)
    as_of_date: date


class CorporateAction(BaseModel):
    ticker: str
    ex_date: date
    action_type: str  # "dividend" | "split"
    value: float
    note: str = ""


class NewsArticle(BaseModel):
    doc_id: str
    published_at: datetime
    source: str
    issuer_tickers: list[str] = Field(default_factory=list)
    sector: str = ""
    event_type: str = "general"
    headline: str
    body: str
    reliability_tag: str = "confirmed"  # "confirmed" | "rumor" | "macro" | "synthetic_test"


class NewsEvidence(BaseModel):
    doc_id: str
    published_at: str
    source: str
    headline: str
    snippet: str
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    retrieval_mode: str = ""
    issuer_tickers: list[str] = Field(default_factory=list)
    sector: str = ""
    event_type: str = "general"
    reliability_tag: str = "confirmed"


class AnomalyMetrics(BaseModel):
    ticker: str
    as_of_date: date
    sector: str
    portfolio_weight: float = 0.0
    simple_return: float
    log_return: float
    market_return: float
    sector_return: float
    contribution_bps: float
    z_vol: float
    z_market_index: float
    z_market_residual: float
    z_bifactor_residual: float
    beta_market: float | None = None
    beta_sector: float | None = None
    alpha: float | None = None
    hampel_score: float
    bounce_back: float
    volume_ratio: float
    zero_volume: bool = False
    unchanged_close: bool = False
    stale_price_rule: bool = False
    triggered_by: list[str] = Field(default_factory=list)
    is_anomaly: bool = False


class DataQualityFlag(BaseModel):
    code: str
    severity: str  # "info" | "warning" | "critical"
    message: str
    evidence_value: str | None = None


class DataQualityReport(BaseModel):
    ticker: str
    as_of_date: date
    status: DataQualityStatus
    flags: list[DataQualityFlag] = Field(default_factory=list)
    missing_trading_days_recent: int = 0
    unexpected_calendar_dates: list[str] = Field(default_factory=list)
    corporate_actions_nearby: list[CorporateAction] = Field(default_factory=list)


class FactorDecomposition(BaseModel):
    ticker: str
    as_of_date: date
    total_return: float
    market_component: float
    sector_component: float
    idiosyncratic_residual: float
    market_return: float
    sector_peer_return: float
    peer_returns: dict[str, float] = Field(default_factory=dict)
    dominant_driver: str  # "market" | "sector" | "idiosyncratic" | "mixed"
    contribution_bps: float


class GroundingIssue(BaseModel):
    issue_type: str  # "ungrounded_number" | "invalid_citation" | "temporal_leak"
    detail: str
    value: str = ""


class GroundingAudit(BaseModel):
    passed: bool
    checked_numbers: list[str] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    invalid_doc_ids: list[str] = Field(default_factory=list)
    issues: list[GroundingIssue] = Field(default_factory=list)


class HypothesisScore(BaseModel):
    cause: RootCause
    plausibility: float = Field(ge=0.0, le=1.0)
    rationale: str


class InvestigationNote(BaseModel):
    ticker: str
    as_of_date: date
    root_cause: RootCause
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    competing_hypotheses: list[HypothesisScore] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    reported_metrics: dict[str, float] = Field(default_factory=dict)
    uncertainty_note: str = ""
    grounding_audit: GroundingAudit | None = None
    review_status: HumanReviewStatus = HumanReviewStatus.PENDING
    human_comment: str = ""
    status: str = "complete"  # "complete" | "abstained" | "unverified" | "source_failure"
    error: str = ""


class DailyReport(BaseModel):
    run_id: str
    as_of_date: date
    provider: str
    model: str
    generated_at: str
    portfolio_size: int
    anomalies_detected: int
    investigations: list[InvestigationNote] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    trace_path: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
