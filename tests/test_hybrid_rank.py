from datetime import UTC, datetime, timedelta
from math import isclose
from unittest.mock import Mock, patch

from mmia.mcp import server
from mmia.schemas import NewsArticle, NewsEvidence


def test_search_fuses_before_top_k():
    cutoff = datetime(2023, 10, 27, 17, tzinfo=UTC)
    articles = [
        NewsArticle(doc_id=key, published_at=ts, source="Test", headline=title, body="Text")
        for key, title, ts in [
            ("A", "Profit profit", cutoff),
            ("B", "Profit", cutoff),
            ("C", "Earnings", cutoff),
            ("E", "Revenue", cutoff),
            ("D", "Future profit", cutoff + timedelta(seconds=1)),
        ]
    ]
    # Lexical A, B and dense C, B, E, A. B wins despite being second in both.
    provider = Mock()
    provider.embed.return_value = [[1, 0], [0, 1], [1, 1], [1, 0], [1, 2]]
    with (
        patch.object(server, "load_news", return_value=articles),
        patch.object(server, "get_embedding_provider", return_value=provider),
    ):
        result = server.search_news_snapshot("profit", cutoff.isoformat(), top_k=1)
    provider.embed.assert_called_once_with(
        ["profit", "Profit profit\nText", "Profit\nText", "Earnings\nText", "Revenue\nText"]
    )
    assert result["cutoff_ts"] == cutoff.isoformat()
    (row,) = result["results"]
    hit = NewsEvidence.model_validate(row)
    assert hit.doc_id == "B"
    assert isclose(hit.score, 2 / 62)
