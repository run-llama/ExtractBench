"""Tests for ExtractFieldTestRule and ExtractTestCase coercion."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from extract_bench.test_cases.schema import (
    EVIDENCE_LAYERS,
    ExtractFieldTestRule,
    ExtractTestCase,
    FieldEvidence,
)


def _make_extract_test_case(**overrides) -> dict:
    """Minimal payload to build an ExtractTestCase via model_validate."""
    payload: dict = {
        "test_id": "group/doc",
        "group": "group",
        "file_path": "some/doc.pdf",
        "schema": {"type": "object"},
    }
    payload.update(overrides)
    return payload


# -----------------------------------------------------------------------------
# ExtractFieldTestRule
# -----------------------------------------------------------------------------


def test_rule_accepts_value_only_evidence_without_page() -> None:
    rule = ExtractFieldTestRule(
        field_path="stock_list[0].issuer",
        evidence=[FieldEvidence(page=None, value={"issuer": "Acme"})],
    )

    assert rule.evidence is not None
    assert rule.evidence[0].page is None
    assert rule.evidence[0].layer is None


def test_evidence_layer_defaults_to_none() -> None:
    evidence = FieldEvidence(page=1, bbox=[0.1, 0.1, 0.2, 0.05], value="Acme")
    assert evidence.layer is None


def test_evidence_layer_accepts_known_names() -> None:
    assert EVIDENCE_LAYERS == frozenset({"word", "structural", "checkbox", "checkbox_label", "checkbox_with_label"})
    word = FieldEvidence(page=1, bbox=[0.1, 0.1, 0.2, 0.05], value="Acme", layer="word")
    structural = FieldEvidence(page=1, bbox=[0.05, 0.05, 0.4, 0.1], value="Acme", layer="structural")
    assert word.layer == "word"
    assert structural.layer == "structural"
    for name in ("checkbox", "checkbox_label", "checkbox_with_label"):
        assert FieldEvidence(page=1, bbox=[0.1, 0.1, 0.02, 0.02], value=True, layer=name).layer == name


def test_evidence_layer_rejects_unknown_names() -> None:
    with pytest.raises(ValidationError, match="Unknown evidence layer"):
        FieldEvidence(page=1, bbox=[0.1, 0.1, 0.2, 0.05], value="Acme", layer="word-tight")


def test_evidence_layer_round_trips_on_rule() -> None:
    rule = ExtractFieldTestRule(
        field_path="field_name",
        evidence=[
            FieldEvidence(page=1, bbox=[0.1, 0.1, 0.2, 0.05], value="Acme", layer="word"),
        ],
    )
    restored = ExtractFieldTestRule.model_validate(rule.model_dump())
    assert restored.evidence is not None
    assert restored.evidence[0].layer == "word"


# -----------------------------------------------------------------------------
# ExtractTestCase coercion
# -----------------------------------------------------------------------------


def test_extract_test_case_coerces_dict_to_typed_rule() -> None:
    rule_dict = {
        "type": "extract_field",
        "field_path": "po_number",
        "evidence": [{"value": "PO-1", "page": 1, "bbox": [0.1, 0.2, 0.3, 0.4]}],
        "verified": True,
    }
    tc = ExtractTestCase.model_validate(_make_extract_test_case(test_rules=[rule_dict]))
    assert tc.test_rules is not None
    assert len(tc.test_rules) == 1
    rule = tc.test_rules[0]
    assert isinstance(rule, ExtractFieldTestRule)
    assert rule.field_path == "po_number"
    assert rule.evidence == [FieldEvidence(value="PO-1", page=1, bbox=[0.1, 0.2, 0.3, 0.4])]


def test_extract_test_case_preserves_unknown_rules_as_dicts() -> None:
    extract_rule = {
        "type": "extract_field",
        "field_path": "po_number",
        "evidence": [{"value": "PO-1"}],
    }
    opaque_rule = {"type": "present", "text": "Hello world"}

    tc = ExtractTestCase.model_validate(_make_extract_test_case(test_rules=[extract_rule, opaque_rule]))
    assert tc.test_rules is not None
    assert len(tc.test_rules) == 2
    assert isinstance(tc.test_rules[0], ExtractFieldTestRule)
    # Unknown rule type passed through unchanged.
    assert isinstance(tc.test_rules[1], dict)
    assert tc.test_rules[1] == opaque_rule


def test_extract_test_case_test_rules_none_stays_none() -> None:
    tc = ExtractTestCase.model_validate(_make_extract_test_case())
    assert tc.test_rules is None


def test_get_extract_field_rules_filters_only_typed() -> None:
    extract_rule = {
        "type": "extract_field",
        "field_path": "po_number",
        "evidence": [{"value": "PO-1"}],
    }
    opaque_rule = {"type": "present", "text": "Hello world"}

    tc = ExtractTestCase.model_validate(_make_extract_test_case(test_rules=[extract_rule, opaque_rule, extract_rule]))
    typed = tc.get_extract_field_rules()
    assert len(typed) == 2
    assert all(isinstance(r, ExtractFieldTestRule) for r in typed)


def test_get_extract_field_rules_when_none() -> None:
    tc = ExtractTestCase.model_validate(_make_extract_test_case())
    assert tc.get_extract_field_rules() == []


def test_preexisting_typed_rule_passes_through() -> None:
    typed_rule = ExtractFieldTestRule(field_path="po_number", evidence=[FieldEvidence(value="PO-1")])
    # Pydantic accepts typed instances in model_validate input.
    tc = ExtractTestCase.model_validate(_make_extract_test_case(test_rules=[typed_rule]))
    assert tc.test_rules is not None
    assert isinstance(tc.test_rules[0], ExtractFieldTestRule)
    assert tc.test_rules[0].field_path == "po_number"


def test_file_path_coerced_from_string() -> None:
    # Sanity check on the base test-case machinery — used by the above test scaffold.
    tc = ExtractTestCase.model_validate(_make_extract_test_case())
    assert isinstance(tc.file_path, Path)


def test_extract_field_rule_rejects_unknown_normalizers() -> None:
    """A typo'd normalizer must fail at load time, not silently no-op in the
    metrics (the field would score strictly with no warning)."""
    with pytest.raises(ValidationError, match="Unknown normalizer"):
        ExtractFieldTestRule(field_path="f", normalizers=["case-insensitive"])
    rule = ExtractFieldTestRule(field_path="f", normalizers=["case_insensitive", "lenient_date"])
    assert rule.normalizers == ["case_insensitive", "lenient_date"]


@pytest.mark.parametrize(
    ("structural", "expected"),
    [
        ("match_by:sku", ("sku",)),
        ("match_by:cusip, title_of_class , ,put_call", ("cusip", "title_of_class", "put_call")),
        ("match_by: , ", ()),
        ("ordered", ()),
        (None, ()),
    ],
)
def test_match_by_keys_preserve_composite_order_and_skip_empty_keys(
    structural: str | None,
    expected: tuple[str, ...],
) -> None:
    rule = ExtractFieldTestRule(field_path="rows", structural=structural)
    assert rule.match_by_keys == expected
