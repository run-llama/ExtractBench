"""Tests for grounding annotation loading in the detailed report."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from extract_bench.analysis.detailed_report import (
    _build_data_blob,
    _lookup_keys_for_file,
    _normalize_grounding_rule,
    _select_grounding_rules,
)
from extract_bench.schemas.evaluation import EvaluationResult, EvaluationSummary


def test_normalize_grounding_rule_maps_keys_and_bboxes() -> None:
    rule = {
        "field_path": "vendor.name",
        "value_pass": True,
        "page_pass": False,
        "bbox_iou": 0.42,
        "bbox_iou_pass": 1,
        "matched_pred_bboxes": [[0.1, 0.2, 0.3, 0.4, 99], "bad", [0.5]],
    }

    normalized = _normalize_grounding_rule(rule)

    assert normalized["fieldPath"] == "vendor.name"
    assert normalized["valuePass"] is True
    assert normalized["pagePass"] is False
    assert normalized["bboxIou"] == 0.42
    assert normalized["bboxIouPass"] == 1
    assert normalized["matchedPredBboxes"] == [[0.1, 0.2, 0.3, 0.4]]
    assert normalized["passed"] is True


def test_historical_report_uses_saved_iou_rules_even_when_unified_scores_are_present() -> None:
    summary = EvaluationSummary.model_validate(
        {
            "total_examples": 1,
            "successful": 1,
            "failed": 0,
            "skipped": 0,
            "per_example_results": [
                {
                    "test_id": "doc",
                    "example_id": "doc",
                    "pipeline_name": "test",
                    "product_type": "extract",
                    "success": True,
                    "metrics": [
                        {"metric_name": "extract_unified_value_f1", "value": 1.0},
                        {
                            "metric_name": "extract_evidence_page_pass_rate",
                            "value": 1.0,
                            "metadata": {"rule_results": [{"field_path": "name", "page_pass": True}]},
                        },
                        {
                            "metric_name": "extract_evidence_bbox_IOU_pass_rate",
                            "value": 0.4,
                            "metadata": {"rule_results": [{"field_path": "name", "bbox_iou": 0.4}]},
                        },
                    ],
                },
            ],
        },
    )
    (example,) = _build_data_blob(summary)["examples"]
    assert example["metrics"] == {"extract_unified_value_f1": 1.0}
    (rule,) = example["grounding"]["rules"]
    assert rule["fieldPath"] == "name"
    assert rule["bboxIou"] == 0.4


def test_select_grounding_rules_falls_back_to_any_field_path_rules() -> None:
    other = SimpleNamespace(
        metric_name="some_other_metric",
        metadata={
            "rule_results": [
                {"path": "fallback.field", "element_pass": True},
            ]
        },
    )

    selected = _select_grounding_rules([other])

    assert len(selected) == 1
    assert selected[0]["fieldPath"] == "fallback.field"
    assert selected[0]["passed"] is True


def test_lookup_keys_for_file_includes_group_and_stem() -> None:
    root = Path("/tmp/output")
    file_path = root / "short" / "invoice_001.result.json"

    keys = _lookup_keys_for_file(file_path, root, suffix=".result.json")

    assert keys == ["short/invoice_001", "invoice_001"]


def test_lookup_keys_for_file_stem_only_at_root() -> None:
    root = Path("/tmp/cases")
    file_path = root / "invoice_001.test.json"

    keys = _lookup_keys_for_file(file_path, root, suffix=".test.json")

    assert keys == ["invoice_001"]


def test_non_object_sidecars_leave_other_report_examples_intact(tmp_path: Path) -> None:
    (tmp_path / "bad.result.json").write_text("null", encoding="utf-8")
    (tmp_path / "bad.test.json").write_text("[]", encoding="utf-8")
    (tmp_path / "doc.result.json").write_text('{"output":{"extracted_data":{"n":1}}}', encoding="utf-8")
    (tmp_path / "doc.test.json").write_text('{"expected_output":{"n":2}}', encoding="utf-8")
    result = EvaluationResult(test_id="doc", example_id="doc", pipeline_name="p", product_type="extract", success=True)
    summary = EvaluationSummary(total_examples=1, successful=1, failed=0, skipped=0, per_example_results=[result])

    (example,) = _build_data_blob(summary, output_dir=tmp_path, test_cases_dir=tmp_path)["examples"]
    assert json.loads(example["predictedOutput"]) == {"n": 1}
    assert json.loads(example["expectedOutput"]) == {"n": 2}
