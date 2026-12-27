"""Run from the project root after mmia init-data and ollama pull nomic-embed-text."""

from datetime import UTC, datetime
from pathlib import Path

from mmia.config import Settings
from mmia.data.snapshot import load_news
from mmia.providers.embeddings import OllamaEmbeddings
from mmia.skills.dense_retrieval import dense_retrieve


def main():
    news = load_news(Path("data/snapshots/v1"))
    if not news:
        raise SystemExit("Run mmia init-data first.")
    hits = dense_retrieve(
        "SAN.PA Healthcare earnings guidance shock market",
        news,
        datetime(2023, 10, 27, 17, tzinfo=UTC),
        OllamaEmbeddings(Settings()),
    )
    for hit in hits:
        print(f"{hit.score:.4f}  {hit.doc_id}  {hit.headline}")


if __name__ == "__main__":
    main()
