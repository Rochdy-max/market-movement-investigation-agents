"""Reciprocal Rank Fusion for lexical and dense news search."""

from collections.abc import Sequence

from ..schemas import NewsEvidence


def reciprocal_rank_fusion(
    lexical: Sequence[NewsEvidence],
    dense: Sequence[NewsEvidence],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[NewsEvidence]:
    """Fuse two best-first rankings that share the same snapshot and time cutoff.

    Each document contributes once per ranking. Preserve the first copy's
    metadata and replace its score in the output only.
    """
    for name, value in (("k", k), ("top_k", top_k)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    documents: dict[str, NewsEvidence] = {}
    scores: dict[str, float] = {}
    for ranking in (lexical, dense):
        seen: set[str] = set()
        for article in ranking:
            doc_id = article.doc_id
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank = len(seen)  # One-based rank after removing duplicates.
            documents.setdefault(doc_id, article)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    return [
        documents[doc_id].model_copy(update={"score": scores[doc_id]}) for doc_id in ordered[:top_k]
    ]
