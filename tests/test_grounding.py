from mmia.skills.grounding import verify_numerical_grounding


def test_grounding_accepts_visible_numbers_and_percent_conversion():
    tool_results = [
        {
            "tool": "compute_anomaly_metrics",
            "result": {
                "simple_return": -0.2015,
                "contribution_bps": -241.8,
                "market_return": -0.0085,
            },
        }
    ]
    text = (
        "SAN.PA fell -20.15% (-241.80 bps) while the CAC 40 moved -0.85% "
        "[NEWS-2023-10-27-SAN-01]."
    )
    audit = verify_numerical_grounding(
        text,
        tool_results,
        allowed_doc_ids={"NEWS-2023-10-27-SAN-01"},
        cited_doc_ids=["NEWS-2023-10-27-SAN-01"],
    )
    assert audit.passed is True
    assert audit.ungrounded_numbers == []
    assert audit.invalid_doc_ids == []


def test_grounding_rejects_hallucinated_number_and_unknown_citation():
    tool_results = [{"tool": "compute_anomaly_metrics", "result": {"simple_return": -0.08}}]
    text = "BNP.PA plunged -42.5% due to a fake event [NEWS-FAKE-999]."
    audit = verify_numerical_grounding(
        text,
        tool_results,
        allowed_doc_ids={"NEWS-2024-02-01-BNP-01"},
    )
    assert audit.passed is False
    assert "-42.5%" in audit.ungrounded_numbers
    assert "NEWS-FAKE-999" in audit.invalid_doc_ids


def test_index_name_does_not_hide_unverified_returns():
    audit = verify_numerical_grounding("CAC 40 moved +40%.", [], allowed_doc_ids=set(), cited_doc_ids=[])
    assert audit.ungrounded_numbers == ["+40%"]


def test_fraction_is_not_a_percentage():
    results = [{"result": {"simple_return": -0.19376}}]
    audit = verify_numerical_grounding("-0.19376% vs -19.38%", results, set())
    assert audit.ungrounded_numbers == ["-0.19376%"]
