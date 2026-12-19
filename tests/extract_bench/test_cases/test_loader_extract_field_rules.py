"""Extract rule loading and annotation format errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from extract_bench.data.release_annotations import sanitize_release_row
from extract_bench.test_cases.loader import load_test_case
from extract_bench.test_cases.schema import ExtractTestCase


def _write_doc(tmp_path: Path) -> Path:
    doc_dir = tmp_path / "group"
    doc_dir.mkdir()
    pdf_path = doc_dir / "doc1.pdf"
    pdf_path.write_bytes(b"%PDF-1.0 dummy")
    return pdf_path


def test_structural_and_computed_rules_keep_reference_rows(tmp_path: Path) -> None:
    pdf_path = _write_doc(tmp_path)
    rules = {
        "grants": {"structural": "match_by:recipient_ein", "expected_min": 2},
        "grants[0].recipient_ein": {"evidence": [{"value": "123", "page": 1}]},
        "grants[1].address_line2": {"source_policy": "computed", "evidence_required": False},
    }
    payload = {
        "data_schema": {"type": "object"},
        "expected_output": {"grants": [{"recipient_ein": "123"}, {"address_line2": None}]},
        "_field_rules": rules,
    }
    pdf_path.with_suffix(".test.json").write_text(json.dumps(payload), encoding="utf-8")

    result = load_test_case(pdf_path)

    assert isinstance(result, ExtractTestCase)
    assert result.expected_output == payload["expected_output"]
    assert [rule.field_path for rule in result.get_extract_field_rules()] == list(rules)


@pytest.mark.parametrize(
    ("key", "value"),
    [("expected_value", None), ("bboxes", [{"page": 1, "bbox": [0, 0, 1, 1]}]), ("max_evidence", 1)],
)
def test_loader_rejects_obsolete_field_options(
    tmp_path: Path,
    key: str,
    value: object,
) -> None:
    pdf = _write_doc(tmp_path)
    payload = {
        "data_schema": {"type": "object", "properties": {"total": {"type": "number"}}},
        "expected_output": {"total": 10},
        "_field_rules": {"total": {key: value}},
    }
    pdf.with_suffix(".test.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_test_case(pdf)


def test_untyped_field_rule_cannot_silently_drop_obsolete_boxes(tmp_path: Path) -> None:
    pdf = _write_doc(tmp_path)
    payload = {
        "data_schema": {"type": "object"},
        "expected_output": {"total": 10},
        "test_rules": [{"field_path": "total", "bboxes": [{"page": 1, "bbox": [0, 0, 1, 1]}]}],
    }
    pdf.with_suffix(".test.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="bboxes"):
        load_test_case(pdf)


def test_release_filter_cannot_silently_strip_grounding_boxes() -> None:
    rules = {"total": {"bboxes": [{"page": 1, "bbox": [0, 0, 1, 1]}]}}
    with pytest.raises(ValueError, match="evidence"):
        sanitize_release_row({"field_rules": json.dumps(rules)})
