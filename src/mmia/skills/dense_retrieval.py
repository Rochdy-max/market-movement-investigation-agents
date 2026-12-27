"""Dense news retrieval for the small, fixed WS3 snapshot."""

from collections.abc import Iterable
from datetime import datetime

import numpy as np

from ..providers.embeddings import EmbeddingProvider
from ..schemas import NewsArticle, NewsEvidence


def dense_retrieve(
    query: str,
    articles: Iterable[NewsArticle],
    cutoff_ts: datetime,
    provider: EmbeddingProvider,
    top_k: int = 5,
) -> list[NewsEvidence]:
    """Rank eligible articles by cosine similarity, keeping evidence for citations.

    Provider errors propagate so the hybrid search layer can log them and
    explicitly fall back to lexical retrieval.
    """
    if not query.strip() or top_k < 1:
        raise ValueError("Expected a non-empty query and a positive top_k")
    if cutoff_ts.utcoffset() is None:
        raise ValueError("cutoff_ts must include a timezone")

    # Exclude future articles before sending any text to the provider.
    eligible = [a for a in articles if a.published_at <= cutoff_ts]
    if not eligible:
        return []

    texts = [f"{a.headline}\n{a.body}" for a in eligible]
    vectors = np.asarray(provider.embed([query.strip(), *texts]), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(eligible) + 1:
        raise ValueError("Expected one embedding per input text")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Cosine similarity requires finite, non-zero vectors")

    # For unit vectors, the dot product equals cosine similarity.
    unit = vectors / norms[:, None]
    scores = np.clip(unit[1:] @ unit[0], -1.0, 1.0)
    order = sorted(range(len(eligible)), key=lambda i: (-scores[i], eligible[i].doc_id))

    results = []
    for i in order[:top_k]:
        article = eligible[i]
        results.append(
            NewsEvidence(
                **article.model_dump(exclude={"body", "published_at"}),
                published_at=article.published_at.isoformat(),
                snippet=article.body[:400],
                score=float(scores[i]),
            )
        )
    return results
