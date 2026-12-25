import pytest

from mmia.tools.guardrails import GuardrailViolation, ToolGuardrails


def test_guardrails_block_unknown_tool():
    g = ToolGuardrails(max_calls=3)
    with pytest.raises(GuardrailViolation, match="allow-list"):
        g.validate("execute_trade", {"ticker": "SAN.PA"}, calls_used=0)


def test_guardrails_block_over_budget():
    g = ToolGuardrails(max_calls=2)
    with pytest.raises(GuardrailViolation, match="budget"):
        g.validate("check_data_quality", {"ticker": "SAN.PA", "as_of_date": "2023-10-27"}, calls_used=2)


def test_guardrails_require_cutoff_for_news():
    g = ToolGuardrails(max_calls=5)
    with pytest.raises(GuardrailViolation, match="cutoff_ts"):
        g.validate("search_news_snapshot", {"query": "Sanofi earnings"}, calls_used=0)
