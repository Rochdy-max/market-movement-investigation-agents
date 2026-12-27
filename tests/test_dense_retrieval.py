from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from mmia.data.snapshot import generate_synthetic_snapshot, load_news
from mmia.schemas import NewsArticle
from mmia.skills.dense_retrieval import dense_retrieve

CUTOFF = datetime(2023, 10, 27, 17, tzinfo=UTC)


def article(key):
    return NewsArticle(doc_id=key, published_at=CUTOFF, headline=key, body="Text", source="Test")


def test_cosine_ranking_and_top_k():
    provider = Mock()
    provider.embed.return_value = [[1, 0], [100, 100], [2, 0], [-1, 0]]
    hits = dense_retrieve("profit", [article(k) for k in "ABC"], CUTOFF, provider, top_k=2)
    assert [h.doc_id for h in hits] == ["B", "A"]
    assert [h.score for h in hits] == pytest.approx([1, 2**-0.5])
    assert hits[0].snippet == "Text"


def test_ties_use_document_id():
    provider = Mock()
    provider.embed.return_value = [[1, 0], [0, 1], [0, 1]]
    hits = dense_retrieve("profit", [article("B"), article("A")], CUTOFF, provider)
    assert [h.doc_id for h in hits] == ["A", "B"]


def test_sanofi_future_article_never_embedded(tmp_path):
    news = load_news(generate_synthetic_snapshot(tmp_path / "snapshot"))
    pair = [a for a in news if a.doc_id in {"NEWS-2023-10-27-SAN-01", "NEWS-2023-10-28-SAN-LATE"}]
    assert len(pair) == 2
    provider = Mock()
    provider.embed.return_value = [[1, 0], [1, 0]]
    hits = dense_retrieve("Sanofi", pair, CUTOFF, provider)
    assert [h.doc_id for h in hits] == ["NEWS-2023-10-27-SAN-01"]
    earlier = min(pair, key=lambda a: a.published_at)
    provider.embed.assert_called_once_with(["Sanofi", f"{earlier.headline}\n{earlier.body}"])


def test_empty_snapshot_skips_provider():
    provider = Mock()
    assert dense_retrieve("profit", [], CUTOFF, provider) == []
    provider.embed.assert_not_called()


@pytest.mark.parametrize("vectors", [[[1], [0]], [[1], [float("nan")]], [[1]], [[1], [1, 2]]])
def test_bad_embeddings(vectors):
    provider = Mock()
    provider.embed.return_value = vectors
    with pytest.raises(ValueError):
        dense_retrieve("profit", [article("A")], CUTOFF, provider)


def test_unavailable_provider_is_not_silently_ignored():
    provider = Mock()
    provider.embed.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        dense_retrieve("profit", [article("A")], CUTOFF, provider)
