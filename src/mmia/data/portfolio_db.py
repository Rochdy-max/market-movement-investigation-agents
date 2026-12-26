"""SQLite persistence for fictional portfolio positions, reports, and human reviews."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3

from ..schemas import DailyReport, HumanReviewStatus, PortfolioPosition
from .universe import UNIVERSE


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS issuers (
    ticker TEXT PRIMARY KEY,
    issuer_name TEXT NOT NULL,
    sector TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT 'FR',
    currency TEXT NOT NULL DEFAULT 'EUR'
);

CREATE TABLE IF NOT EXISTS positions (
    as_of_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    quantity REAL NOT NULL,
    weight REAL NOT NULL,
    avg_cost REAL NOT NULL,
    PRIMARY KEY (as_of_date, ticker),
    FOREIGN KEY (ticker) REFERENCES issuers(ticker)
);

CREATE TABLE IF NOT EXISTS reports (
    run_id TEXT PRIMARY KEY,
    as_of_date TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    status TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    reviewer TEXT NOT NULL DEFAULT 'analyst',
    reviewed_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES reports(run_id)
);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_portfolio_db(
    db_path: Path,
    as_of_date: str = "2023-10-27",
    notional_eur: float = 10_000_000.0,
) -> None:
    """Create schema and seed the fictional 12-stock Euronext portfolio."""
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        for row in UNIVERSE:
            conn.execute(
                """
                INSERT OR REPLACE INTO issuers (ticker, issuer_name, sector, country, currency)
                VALUES (?, ?, ?, 'FR', 'EUR')
                """,
                (str(row["ticker"]), str(row["name"]), str(row["sector"])),
            )
            weight = float(row["weight"])
            avg_cost = float(row["avg_cost"])
            quantity = round((notional_eur * weight) / avg_cost, 2)
            conn.execute(
                """
                INSERT OR REPLACE INTO positions (as_of_date, ticker, quantity, weight, avg_cost)
                VALUES (?, ?, ?, ?, ?)
                """,
                (as_of_date, str(row["ticker"]), quantity, weight, avg_cost),
            )
        conn.commit()


def get_positions(db_path: Path, as_of_date: str | None = None) -> list[PortfolioPosition]:
    """Load portfolio positions (falls back to the latest stored snapshot date)."""
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        target = as_of_date
        if target:
            rows = conn.execute(
                """
                SELECT p.as_of_date, p.ticker, i.issuer_name, i.sector, i.country, i.currency,
                       p.quantity, p.weight, p.avg_cost
                FROM positions p
                JOIN issuers i ON i.ticker = p.ticker
                WHERE p.as_of_date = ?
                ORDER BY p.weight DESC, p.ticker
                """,
                (target,),
            ).fetchall()
        else:
            rows = []
        if not rows:
            latest = conn.execute("SELECT MAX(as_of_date) AS d FROM positions").fetchone()
            if not latest or not latest["d"]:
                return []
            target = str(latest["d"])
            rows = conn.execute(
                """
                SELECT p.as_of_date, p.ticker, i.issuer_name, i.sector, i.country, i.currency,
                       p.quantity, p.weight, p.avg_cost
                FROM positions p
                JOIN issuers i ON i.ticker = p.ticker
                WHERE p.as_of_date = ?
                ORDER BY p.weight DESC, p.ticker
                """,
                (target,),
            ).fetchall()

    return [
        PortfolioPosition(
            ticker=str(r["ticker"]),
            issuer_name=str(r["issuer_name"]),
            sector=str(r["sector"]),
            country=str(r["country"]),
            currency=str(r["currency"]),
            quantity=float(r["quantity"]),
            weight=float(r["weight"]),
            avg_cost=float(r["avg_cost"]),
            as_of_date=date.fromisoformat(str(r["as_of_date"])),
        )
        for r in rows
    ]


def save_report(db_path: Path, report: DailyReport) -> None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            """
            INSERT OR REPLACE INTO reports (run_id, as_of_date, provider, model, generated_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                report.run_id,
                report.as_of_date.isoformat(),
                report.provider,
                report.model,
                report.generated_at,
                report.model_dump_json(),
            ),
        )
        conn.commit()


def record_human_review(
    db_path: Path,
    run_id: str,
    ticker: str,
    status: HumanReviewStatus,
    comment: str = "",
    reviewer: str = "analyst",
) -> None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            """
            INSERT INTO human_reviews (run_id, ticker, status, comment, reviewer, reviewed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                ticker,
                status.value,
                comment,
                reviewer,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def list_reviews(db_path: Path, run_id: str) -> list[dict[str, str]]:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        rows = conn.execute(
            """
            SELECT ticker, status, comment, reviewer, reviewed_at
            FROM human_reviews
            WHERE run_id = ?
            ORDER BY id
            """,
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def load_report(db_path: Path, run_id: str) -> DailyReport | None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        row = conn.execute(
            "SELECT payload_json FROM reports WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    if not row:
        return None
    return DailyReport.model_validate(json.loads(str(row["payload_json"])))


def list_reports(
    db_path: Path,
    *,
    as_of_date: str | None = None,
    limit: int = 50,
) -> list[DailyReport]:
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        if as_of_date:
            rows = conn.execute(
                """
                SELECT payload_json FROM reports
                WHERE as_of_date = ?
                ORDER BY generated_at DESC
                LIMIT ?
                """,
                (as_of_date, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT payload_json FROM reports ORDER BY generated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [DailyReport.model_validate(json.loads(str(row["payload_json"]))) for row in rows]


def submit_human_review(
    db_path: Path,
    run_id: str,
    ticker: str,
    status: HumanReviewStatus,
    *,
    comment: str = "",
    reviewer: str = "analyst",
    summary: str | None = None,
) -> DailyReport:
    if status == HumanReviewStatus.PENDING:
        raise ValueError("A submitted review cannot remain pending.")
    if status == HumanReviewStatus.EDITED and not (summary and summary.strip()):
        raise ValueError("An edited review requires a non-empty summary.")

    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        row = conn.execute(
            "SELECT payload_json FROM reports WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Report not found: {run_id}")
        report = DailyReport.model_validate(json.loads(str(row["payload_json"])))
        matching_notes = [note for note in report.investigations if note.ticker == ticker]
        if len(matching_notes) != 1:
            raise ValueError(f"Expected exactly one investigation for {ticker} in report {run_id}.")
        note = matching_notes[0]
        note.review_status = status
        note.human_comment = comment
        if status == HumanReviewStatus.EDITED:
            note.summary = summary.strip()

        conn.execute(
            "UPDATE reports SET payload_json = ? WHERE run_id = ?",
            (report.model_dump_json(), run_id),
        )
        conn.execute(
            """
            INSERT INTO human_reviews (run_id, ticker, status, comment, reviewer, reviewed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                ticker,
                status.value,
                comment,
                reviewer,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return report
