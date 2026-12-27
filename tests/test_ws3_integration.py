"""Offline checks with a real snapshot, a local adapter and an MCP stdio round trip."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from mmia.data.portfolio_db import init_portfolio_db
from mmia.data.snapshot import generate_synthetic_snapshot
from mmia.mcp import connect, server
from mmia.observability.tracing import Tracer
from mmia.schemas import AnomalyMetrics
from mmia.skills.core import deterministic_synthesis, run_retrieve_news
from mmia.skills.grounding import verify_numerical_grounding
from mmia.tools.registry import ToolRegistry

CUTOFF = "2023-10-27T17:35:00+00:00"
EARLY = "NEWS-2023-10-27-SAN-01"
LATE = "NEWS-2023-10-28-SAN-LATE"


class LocalClient:
    async def call_tool(self, name, arguments):
        result = getattr(server, name)(**arguments)
        return SimpleNamespace(structured_content=result, is_error=False)


class TestWS3(IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = generate_synthetic_snapshot(root / "snapshot")
        self.db = root / "positions.db"
        init_portfolio_db(self.db)
        self.tracer = Tracer(root / "trace.jsonl", "ws3")
        self.enterContext(patch.dict(os.environ, {
            "MMIA_SNAPSHOT_DIR": str(self.snapshot),
            "MMIA_PORTFOLIO_DB": str(self.db),
            "EMBED_PROVIDER": "none",
        }))

    async def check_report(self, client):
        tools = ToolRegistry(client, self.tracer, max_retries=0)
        raw = await tools.invoke("compute_anomaly_metrics", {
            "ticker": "SAN.PA", "as_of_date": "2023-10-27",
        })
        news = await run_retrieve_news(
            tools, "SAN.PA", "Healthcare", CUTOFF, "Sanofi profit margin", top_k=5,
        )
        ids = {item.doc_id for item in news}
        self.assertIn(EARLY, ids)
        self.assertNotIn(LATE, ids)
        note = deterministic_synthesis(AnomalyMetrics.model_validate(raw), None, None, news)
        self.assertIn(EARLY, note.cited_doc_ids)
        visible = [e for e in self.tracer.events if e["event"] == "mcp_call_finished"]
        self.assertEqual([e["result"] for e in visible], [t["result"] for t in tools.tool_results])
        audit = verify_numerical_grounding(
            note.summary, visible, ids, cited_doc_ids=note.cited_doc_ids,
        )
        self.assertTrue(audit.passed, audit.issues)
        self.assertGreaterEqual(len(audit.checked_numbers), 3)
        bad = verify_numerical_grounding(note.summary + f" +987.65% [{LATE}]", visible, ids)
        self.assertFalse(bad.passed)
        self.assertIn("+987.65%", bad.ungrounded_numbers)
        self.assertIn(LATE, bad.invalid_doc_ids)
        return news

    async def test_hybrid_report(self):
        provider = Mock()
        provider.embed.side_effect = lambda texts: [
            [1, 0] if "Sanofi" in text else [0, 1] for text in texts
        ]
        with patch.object(server, "get_embedding_provider", return_value=provider):
            news = await self.check_report(LocalClient())
        provider.embed.assert_called_once()
        self.assertAlmostEqual(news[0].score, 2 / 61)

    async def test_timeout_keeps_report_grounded(self):
        provider = Mock()
        provider.embed.side_effect = TimeoutError("offline")
        with patch.object(server, "get_embedding_provider", return_value=provider):
            with self.assertLogs(server.logger, level="WARNING") as logs:
                await self.check_report(LocalClient())
        self.assertIn("lexical fallback", logs.output[0])

    async def test_stdio_lexical_report(self):
        async with connect(self.snapshot, self.db) as client:
            await self.check_report(client)
