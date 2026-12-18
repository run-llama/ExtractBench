"""Tests for the fail-closed extract ground-truth lint.

Each defect class reproduces something the public corpus actually shipped
(ExtractBench issue #5) so the gate is pinned to real failures, not
hypothetical ones.
"""

from __future__ import annotations

from typing import Any

import pytest

from extract_bench.test_cases.extract_gt_lint import LintFinding, lint_extract_sidecar


def _schema() -> dict[str, Any]:
    nullable = lambda t: {"anyOf": [{"type": t}, {"type": "null"}], "default": None}  # noqa: E731
    return {
        "type": "object",
        "title": "FundReport",
        "properties": {
            "fund_name": nullable("string"),
            "total": nullable("number"),
            "holdings": {
                "anyOf": [{"type": "array", "items": {"$ref": "#/$defs/Holding"}}, {"type": "null"}],
                "default": None,
            },
        },
        "$defs": {
            "Holding": {
                "type": "object",
                "properties": {"cusip": nullable("string"), "amount": nullable("number")},
            }
        },
    }


def _payload() -> dict[str, Any]:
    return {
        "tags": ["source:synthetic"],
        "data_schema": _schema(),
        "expected_output": {"fund_name": "Acme", "total": 12.5, "holdings": [{"cusip": "A1", "amount": 1}]},
        "_field_rules": {
            "fund_name": {"evidence": [{"page": 1, "bbox": [0.1, 0.1, 0.2, 0.05], "quote": "Acme", "value": "Acme"}]},
            "total": {"evidence": [{"page": 1, "value": 12.5}], "comparator": "number"},
            "holdings": {"structural": "match_by:cusip", "evidence": []},
            "holdings[0].cusip": {"evidence": [{"page": 2, "value": "A1"}]},
            "holdings[0].amount": {"evidence": [{"page": 2, "value": 1}]},
        },
    }


def _codes(findings: list[LintFinding]) -> list[str]:
    return [finding.code for finding in findings]


def test_clean_sidecar_has_no_findings() -> None:
    assert lint_extract_sidecar(_payload()) == []


def test_missing_schema_is_the_only_finding() -> None:
    assert _codes(lint_extract_sidecar({"expected_output": {}})) == ["schema.missing"]


# --- issue #5 item 1: expected_output keys the schema never declares -------


def test_undeclared_output_key_is_flagged() -> None:
    payload = _payload()
    payload["expected_output"]["report_title"] = "Annual Report"
    findings = lint_extract_sidecar(payload)
    assert [(f.code, f.path) for f in findings] == [("output.unknown_field", "expected_output/report_title")]


def test_undeclared_key_inside_an_array_row_is_flagged() -> None:
    payload = _payload()
    payload["expected_output"]["holdings"][0]["sector"] = "Energy"
    assert [f.path for f in lint_extract_sidecar(payload)] == ["expected_output/holdings[0]/sector"]


# --- issue #5 item 2: a number leaf shipped as a string --------------------


def test_string_in_number_leaf_is_flagged() -> None:
    payload = _payload()
    payload["expected_output"]["total"] = "2029"
    findings = lint_extract_sidecar(payload)
    assert _codes(findings) == ["output.type_mismatch"]
    assert findings[0].path == "expected_output/total"
    assert "expected number/null, got str" in findings[0].message


def test_null_leaf_is_not_a_type_mismatch() -> None:
    payload = _payload()
    payload["expected_output"]["total"] = None
    assert lint_extract_sidecar(payload) == []


# --- issue #5 item 3: the rule container --------------------------------


def _as_legacy_list(field_rules: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"type": "extract_field", "field_path": path, **body} for path, body in field_rules.items()]


def test_legacy_list_container_is_flagged_unless_allowed() -> None:
    payload = _payload()
    payload["test_rules"] = _as_legacy_list(payload.pop("_field_rules"))
    assert _codes(lint_extract_sidecar(payload)) == ["rules.legacy_container"]
    assert lint_extract_sidecar(payload, allow_legacy_rules=True) == []


def test_both_containers_is_flagged() -> None:
    payload = _payload()
    payload["test_rules"] = _as_legacy_list(payload["_field_rules"])
    assert _codes(lint_extract_sidecar(payload)) == ["rules.both_containers"]


def test_non_object_container_is_flagged() -> None:
    payload = _payload()
    payload["_field_rules"] = _as_legacy_list(payload["_field_rules"])
    assert _codes(lint_extract_sidecar(payload)) == ["rules.not_object"]


def test_legacy_entries_are_still_path_checked_when_allowed() -> None:
    payload = _payload()
    rules = _as_legacy_list(payload.pop("_field_rules"))
    rules.append({"type": "extract_field", "field_path": "holdings[0].nope", "evidence": []})
    rules.append({"type": "extract_field", "evidence": []})
    payload["test_rules"] = rules
    assert _codes(lint_extract_sidecar(payload, allow_legacy_rules=True)) == [
        "rules.entry_missing_path",
        "rules.path_not_in_schema",
    ]


# --- rule bodies and paths ----------------------------------------------


def _nested_payload() -> dict[str, object]:
    payload = _payload()
    payload["data_schema"]["$defs"]["Holding"]["properties"]["lots"] = {
        "type": "array",
        "items": {"type": "object", "properties": {"id": {"type": "string"}}},
    }
    payload["expected_output"]["holdings"] = [{"lots": [{"id": "A"}]}, {"lots": []}]
    payload["_field_rules"] = {"holdings.lots": {"structural": "match_by:id", "evidence": []}}
    return payload


def test_nested_match_by_covers_all_parent_rows_without_an_index() -> None:
    payload = _nested_payload()
    assert lint_extract_sidecar(payload) == []
    payload["expected_output"] = {"holdings": [{"lots": []}, {}]}
    assert _codes(lint_extract_sidecar(payload)) == ["rules.path_not_in_output"]


def test_empty_parent_array_still_requires_a_declared_nested_array() -> None:
    payload = _nested_payload()
    payload["expected_output"] = {"holdings": []}
    assert lint_extract_sidecar(payload) == []
    payload["_field_rules"] = {
        "holdings.typo": {"structural": "match_by:id"},
        "holdings.amount": {"structural": "match_by:id"},
    }
    assert _codes(lint_extract_sidecar(payload)) == ["rules.path_not_in_schema", "rules.path_not_in_schema"]


def test_nested_match_by_does_not_relax_evidence_paths() -> None:
    payload = _nested_payload()
    payload["_field_rules"] = {
        "holdings.lots": {"structural": "match_by:id", "evidence": [{"page": 1}]},
        "holdings.amount": {"evidence": [{"min": 1}]},
    }
    assert _codes(lint_extract_sidecar(payload)) == ["rules.path_not_in_schema", "rules.path_not_in_schema"]


def test_rule_path_must_resolve_in_schema() -> None:
    payload = _payload()
    payload["_field_rules"]["holdings[0].nope"] = {"evidence": []}
    findings = lint_extract_sidecar(payload)
    assert [(f.code, f.path) for f in findings] == [("rules.path_not_in_schema", "_field_rules['holdings[0].nope']")]


def test_rule_path_must_resolve_in_output() -> None:
    payload = _payload()
    payload["_field_rules"]["holdings[5].cusip"] = {"evidence": []}
    assert _codes(lint_extract_sidecar(payload)) == ["rules.path_not_in_output"]


def test_null_ancestor_in_output_counts_as_resolved() -> None:
    payload = _payload()
    payload["expected_output"]["holdings"] = None
    for path in ("holdings[0].cusip", "holdings[0].amount"):
        payload["_field_rules"][path] = {"evidence": []}
    assert lint_extract_sidecar(payload) == []


def test_rule_body_is_validated_against_the_bench_model() -> None:
    payload = _payload()
    payload["_field_rules"]["fund_name"]["evidence"][0]["page"] = 0
    findings = lint_extract_sidecar(payload)
    assert _codes(findings) == ["rules.invalid"]
    assert findings[0].message.startswith("evidence.0.page")


def test_non_extract_rule_type_is_flagged() -> None:
    payload = _payload()
    payload["_field_rules"]["fund_name"]["type"] = "present"
    assert _codes(lint_extract_sidecar(payload)) == ["rules.entry_type"]


def test_no_rule_container_at_all_is_legal() -> None:
    payload = _payload()
    del payload["_field_rules"]
    assert lint_extract_sidecar(payload) == []


def test_findings_render_as_one_line_each() -> None:
    assert LintFinding("a.b", "x", "why").render() == "a.b x: why"


def test_bounds_must_include_the_evidence_value_even_when_the_reference_is_different() -> None:
    payload = _payload()
    evidence = payload["_field_rules"]["holdings[0].amount"]["evidence"]
    entry = {"value": 3, "min": 2, "max": 4}
    evidence.append(entry)
    assert lint_extract_sidecar(payload) == []
    entry["min"] = 4
    findings = lint_extract_sidecar(payload)
    assert [(f.code, f.path) for f in findings] == [("rules.invalid", "_field_rules['holdings[0].amount']")]


def test_range_must_target_a_scored_numeric_leaf() -> None:
    payload = _payload()
    payload["data_schema"]["properties"]["amounts"] = {"type": "array", "items": {"type": "number"}}
    payload["expected_output"]["amounts"] = [100]
    for path in ("fund_name", "amounts[0]", "holdings[0].amount"):
        payload["_field_rules"][path] = {"evidence": [{"min": 0, "max": 105}]}
    findings = lint_extract_sidecar(payload)
    assert {finding.path for finding in findings} == {"_field_rules['fund_name']", "_field_rules['amounts[0]']"}


@pytest.mark.parametrize(
    "evidence",
    [
        [{"min": 2, "max": 4, "value": 3}, {"page": 1}],
        [{"max": 0}, {"min": 2}],
        [{"min": 2}, {"value": True}],
    ],
)
def test_ranged_field_rejects_an_implicit_extra_reference_answer(evidence: list[dict[str, Any]]) -> None:
    payload = _payload()
    payload["_field_rules"]["holdings[0].amount"]["evidence"] = evidence
    findings = lint_extract_sidecar(payload)
    assert [(f.code, f.path) for f in findings] == [
        ("rules.reference_not_covered", "_field_rules['holdings[0].amount']")
    ]


def test_null_reference_is_not_covered_by_an_unlabeled_range() -> None:
    payload = _payload()
    payload["expected_output"]["total"] = None
    payload["_field_rules"]["total"]["evidence"] = [{"min": 0}]
    assert _codes(lint_extract_sidecar(payload)) == ["rules.reference_not_covered"]


@pytest.mark.parametrize(
    "evidence",
    [
        [{"max": 0}, {"min": 12.5}],
        [{"min": 15}, {"value": 12.5}],
        [{"min": 15}, {"min": 12.5, "max": 12.5}],
        [{"min": 15, "max": 15}],
    ],
)
def test_reference_coverage_accepts_alternatives_and_exempts_exact_only_fields(
    evidence: list[dict[str, float]],
) -> None:
    payload = _payload()
    payload["_field_rules"]["total"]["evidence"] = evidence
    assert lint_extract_sidecar(payload) == []
