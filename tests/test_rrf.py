import pytest

from mmia.schemas import NewsEvidence
from mmia.skills.rrf import reciprocal_rank_fusion


def hit(key, score=0.5):
    return NewsEvidence(
        doc_id=key,
        published_at="2023-10-27T07:30:00+00:00",
        source="SyntheticWire",
        headline=key,
        snippet="Earnings update",
        score=score,
        issuer_tickers=["SAN.PA"],
        sector="Healthcare",
    )


def test_known_ranks_ignore_raw_scores():
    lexical = [hit("A", 100), hit("B", 2), hit("D", 1)]
    dense = [hit("B"), hit("C"), hit("A")]
    fused = reciprocal_rank_fusion(lexical, dense)
    assert [h.doc_id for h in fused] == ["B", "A", "C", "D"]
    assert [h.score for h in fused] == pytest.approx(
        [1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 62, 1 / 63]
    )


def test_metadata_preserved_and_original_scores_unchanged():
    a, b = hit("SAN", 7.3), hit("SAN", 0.5655)
    result = reciprocal_rank_fusion([a], [b])
    assert len(result) == 1
    assert result[0].model_dump(exclude={"score"}) == a.model_dump(exclude={"score"})
    assert result[0].score == pytest.approx(2 / 61)
    assert (a.score, b.score) == (7.3, 0.5655)


def test_deduplicate_before_counting_ranks():
    fused = reciprocal_rank_fusion([hit("A"), hit("A"), hit("B")], [], k=10)
    assert [h.score for h in fused] == pytest.approx([1 / 11, 1 / 12])


def test_top_k_applies_after_fusion():
    fused = reciprocal_rank_fusion([hit("A"), hit("C")], [hit("B"), hit("C")], top_k=1)
    assert [h.doc_id for h in fused] == ["C"]


def test_ties_break_by_id():
    assert [h.doc_id for h in reciprocal_rank_fusion([hit("Z")], [hit("A")])] == ["A", "Z"]


def test_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([], [hit("A")])[0].score == pytest.approx(1 / 61)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"top_k": -1}, {"k": 1.5}, {"top_k": True}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], **kwargs)
