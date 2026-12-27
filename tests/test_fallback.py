from datetime import UTC, datetime, timedelta
from unittest import TestCase
from unittest.mock import Mock, patch

from mmia.mcp import server
from mmia.schemas import NewsArticle


class TestFallback(TestCase):
    def setUp(self):
        cutoff = datetime(2023, 10, 27, 17, tzinfo=UTC)
        self.cutoff = cutoff.isoformat()
        news = [
            NewsArticle(doc_id=key, published_at=ts, source="Test", headline=title, body="Text")
            for key, title, ts in [
                ("A", "Profit", cutoff),
                ("B", "Profit profit", cutoff),
                ("C", "Profit profit profit", cutoff + timedelta(seconds=1)),
            ]
        ]
        self.enterContext(patch.object(server, "load_news", return_value=news))
        self.factory = self.enterContext(patch.object(server, "get_embedding_provider"))

    def search(self, query="profit"):
        return server.search_news_snapshot(query, self.cutoff, top_k=1)["results"]

    def test_disabled_embeddings_use_lexical_only(self):
        self.factory.return_value = None
        with patch.object(server, "dense_retrieve") as dense:
            self.assertEqual([row["doc_id"] for row in self.search()], ["B"])
            dense.assert_not_called()

    def test_provider_setup_failure(self):
        self.factory.side_effect = ValueError("private configuration")
        with self.assertLogs(server.logger, level="WARNING") as logs:
            rows = self.search()
        self.assertEqual([row["doc_id"] for row in rows], ["B"])
        self.assertIn("lexical fallback", logs.output[0])
        self.assertNotIn("private configuration", logs.output[0])

    def test_timeout_preserves_lexical_scores_and_cutoff(self):
        self.factory.return_value = None
        expected = self.search()
        provider = Mock()
        provider.embed.side_effect = TimeoutError("offline")
        self.factory.return_value = provider
        with self.assertLogs(server.logger, level="WARNING"):
            self.assertEqual(self.search(), expected)
        provider.embed.assert_called_once_with(["profit", "Profit\nText", "Profit profit\nText"])

    def test_invalid_vectors_use_lexical_ranking(self):
        self.factory.return_value.embed.return_value = [[0, 0]] * 3
        with self.assertLogs(server.logger, level="WARNING"):
            self.assertEqual([row["doc_id"] for row in self.search()], ["B"])

    def test_no_lexical_match_returns_no_evidence(self):
        self.factory.return_value.embed.side_effect = RuntimeError("offline")
        with self.assertLogs(server.logger, level="WARNING"):
            self.assertEqual(self.search("dividends"), [])

    def test_fusion_errors_are_not_hidden(self):
        self.factory.return_value.embed.return_value = [[1, 0], [1, 0], [0, 1]]
        with patch.object(server, "reciprocal_rank_fusion", side_effect=RuntimeError("fusion")):
            with self.assertRaisesRegex(RuntimeError, "fusion"):
                self.search()
