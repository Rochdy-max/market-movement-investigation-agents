from mmia.skills.grounding import verify_numerical_grounding as verify


def test_index_date_and_list_markers_are_not_metrics():
    audit = verify("1. CAC 40 on 2023-10-27 moved −0,85 %.", [{"market_return": -0.0085}], set())
    assert audit.passed and audit.checked_numbers == ["-0,85%"]


def test_direction_and_sign():
    data = [{"simple_return": -0.08}]
    assert verify("The stock fell by 8%.", data, set()).passed
    assert not verify("The stock rose +8%.", data, set()).passed


def test_basis_points_and_percentages():
    data = [{"result": {"simple_return": -0.08, "contribution_bps": -12.25}}]
    assert verify("-800 bps and -12.25 bps", data, set()).passed
    assert not verify("-8 bps or -12.25%", data, set()).passed


def test_small_numbers_need_real_evidence():
    data = [{"arguments": {"top_k": 3}, "result": {"flag": True, "score": 0.03}}]
    assert verify("1 and 3 and 3%", data, set()).ungrounded_numbers == ["1", "3", "3%"]


def test_rounding_does_not_allow_nearby_fabricated_values():
    data = [{"result": {"nested": [{"simple_return": -0.20154}]}}]
    assert verify("-20.15%", data, set()).passed
    assert not verify("-20.40%", data, set()).passed


def test_unknown_ids_in_summary_and_structured_output():
    audit = verify("[DOC-A] [DOC-B]", [], {"DOC-A"}, cited_doc_ids=["DOC-C"])
    assert audit.invalid_doc_ids == ["DOC-B", "DOC-C"]
