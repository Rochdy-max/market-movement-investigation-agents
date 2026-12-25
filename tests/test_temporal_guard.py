from pathlib import Path

import pytest

from mmia.data.snapshot import generate_synthetic_snapshot
from mmia.mcp import server as mcp_server


def test_news_temporal_guard_blocks_future_article(tmp_path: Path, monkeypatch):
    snap = generate_synthetic_snapshot(tmp_path / "snap")
    monkeypatch.setenv("MMIA_SNAPSHOT_DIR", str(snap))

    res = mcp_server.search_news_snapshot(
        query="Sanofi profit margin downgrade",
        cutoff_ts="2023-10-27T17:35:00+00:00",
        ticker="SAN.PA",
        sector="Healthcare",
        top_k=5,
    )
    doc_ids = {item["doc_id"] for item in res["results"]}
    assert "NEWS-2023-10-27-SAN-01" in doc_ids
    assert "NEWS-2023-10-28-SAN-LATE" not in doc_ids

    with pytest.raises(PermissionError, match="Temporal guard"):
        mcp_server.get_news_article(
            doc_id="NEWS-2023-10-28-SAN-LATE",
            cutoff_ts="2023-10-27T17:35:00+00:00",
        )
