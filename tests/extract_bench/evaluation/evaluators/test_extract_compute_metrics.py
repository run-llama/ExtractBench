"""Contract tests for the downstream-harness entry point into extract scoring.

A harness that keeps its own ``EvaluationResult`` model calls
``compute_metrics`` instead of ``evaluate``. These tests pin the two
properties it relies on: the metrics are the same ones ``evaluate`` reports,
and the normalized inputs come back so the harness's own metrics score the
same data the headline numbers did.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from extract_bench.analysis.detailed_report import _build_data_blob
from extract_bench.evaluation.evaluators.extract import (
    ExtractEvaluator,
    ExtractMetricBundle,
    ExtractScoringInputs,
    is_extract_test_case,
)
from extract_bench.evaluation.grounded_confidence_payloads import build_doc_payload
from extract_bench.evaluation.runner import EvaluationRunner, _evaluate_single_worker
from extract_bench.schemas.evaluation import EvaluationSummary
from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult
from extract_bench.schemas.product import ProductType
from extract_bench.test_cases.loader import load_test_case
from extract_bench.test_cases.schema import ExtractFieldTestRule, ExtractTestCase


class HarnessProductType(Enum):
    """A harness's own product enum: same values, distinct members."""

    EXTRACT = "extract"


class HarnessExtractTestCase(ExtractTestCase):
    """A harness test case carrying fields this package knows nothing about."""

    source_label: str | None = None


class HarnessInferenceResult(InferenceResult):
    """Mirrors how a harness redeclares ``product_type`` with its own enum."""

    product_type: HarnessProductType  # type: ignore[assignment]


def _inference_result(
    extracted_data: dict[str, Any],
    *,
    cls: type[InferenceResult] = InferenceResult,
) -> InferenceResult:
    now = datetime.now()
    product_type: Any = HarnessProductType.EXTRACT if cls is HarnessInferenceResult else ProductType.EXTRACT
    return cls(
        request=InferenceRequest(
            example_id="doc",
            source_file_path="/tmp/doc.pdf",
            product_type=ProductType.EXTRACT,
        ),
        pipeline_name="fake",
        product_type=product_type,
        raw_output={"job_id": "job-1"},
        output=ExtractOutput(
            example_id="doc",
            pipeline_name="fake",
            extracted_data=extracted_data,
            field_citations=[],
        ),
        started_at=now,
        completed_at=now,
        latency_in_ms=1,
    )


def _test_case(cls: type[ExtractTestCase] = ExtractTestCase, **extra: Any) -> ExtractTestCase:
    return cls(
        test_id="group/doc",
        group="group",
        file_path="/tmp/doc.pdf",
        schema={"type": "object", "properties": {"po_number": {"type": "string"}}},
        expected_output={"po_number": "PO-1"},
        test_rules=[
            {
                "type": "extract_field",
                "field_path": "po_number",
                "expected_value": "PO-1",
                "evidence": [{"value": "PO-1"}],
            }
        ],
        **extra,
    )


def test_report_uses_the_assigned_row_and_only_the_accepted_answers_location() -> None:
    box = [0.1, 0.2, 0.3, 0.1]
    case = ExtractTestCase(
        test_id="group/doc",
        group="group",
        file_path="/tmp/doc.pdf",
        schema={
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}}}},
            },
        },
        expected_output={"items": [{"name": "Apple"}, {"name": "Pear"}]},
        test_rules=[
            ExtractFieldTestRule.model_validate(
                {
                    "field_path": "items[0].name",
                    "evidence": [
                        {"value": "Apple", "page": 1, "bbox": box},
                        {"value": "Gala", "page": 2, "bbox": box},
                    ],
                }
            ),
            ExtractFieldTestRule.model_validate(
                {
                    "field_path": "items[1].name",
                    "evidence": [{"value": "Pear", "page": 1}],
                }
            ),
        ],
    )
    inference = _inference_result({"items": [{"name": "Pear"}, {"name": "Gala"}]})
    inference.output.field_citations = [
        FieldCitation(field_path="items", page=3, bbox=box),
        FieldCitation(field_path="items[0].name", page=1),
        FieldCitation(field_path="items[1].name", page=1, bbox=box),
    ]
    args = (inference.model_dump(), case.model_dump(), "extract", False, "extract")
    plain = _evaluate_single_worker(*args)
    detailed = _evaluate_single_worker(*args, collect_grounding=True)
    assert "grounding_diagnostics" not in plain
    assert plain["metrics"] == detailed["metrics"]
    auxiliary = _evaluate_single_worker(*args, auxiliary_metrics=True)
    default_metrics = {metric["metric_name"]: metric for metric in plain["metrics"]}
    all_metrics = {metric["metric_name"]: metric for metric in auxiliary["metrics"]}
    assert all_metrics | default_metrics == all_metrics
    assert not plain["diagnostic_metrics"]
    assert {metric["metric_name"] for metric in auxiliary["diagnostic_metrics"]} >= {"field_accuracy_items"}
    for name in (
        "accuracy",
        "array_record_f1",
        "confidence_scoped_auc",
        "extract_unified_page_precision",
        "extract_unified_grounded_recall",
        "extract_unified_bbox_precision",
        "extract_unified_bbox_recall",
    ):
        assert name in all_metrics and name not in default_metrics
    assert all_metrics["extract_unified_bbox_precision"]["metadata"]["score_count"] == 1
    assert all_metrics["extract_unified_bbox_precision"]["value"] == 0.0
    assert all_metrics["extract_unified_bbox_recall"]["value"] == 0.0
    summary = EvaluationSummary.model_validate(
        {
            "total_examples": 1,
            "successful": 1,
            "failed": 0,
            "skipped": 0,
            "per_example_results": [detailed],
        }
    )
    restored = EvaluationSummary.model_validate_json(summary.model_dump_json())
    example = _build_data_blob(restored)["examples"][0]
    grounding = example["grounding"]
    rows = {row["fieldPath"]: row for row in grounding["rules"]}
    apple, pear = rows["items[0].name"], rows["items[1].name"]
    assert apple["matchedPredFieldPath"] == "items[1].name"
    assert (apple["valuePass"], apple["pagePass"], apple["groundedPass"]) == (True, False, False)
    assert apple["bboxIou"] == 0.0
    assert pear["pagePass"] and pear["groundedPass"] is None and pear["bboxIou"] is None
    assert [r["page"] for r in grounding["gt"] if r["selectionKey"] == apple["selectionKey"]] == [2]
    assert [r["fieldPath"] for r in grounding["pred"] if r["selectionKey"] == apple["selectionKey"]] == [
        "items[1].name"
    ]
    # A container citation has no separate score and must still appear on the PDF.
    assert any(
        row["fieldPath"] is None and row["matchedPredFieldPath"] == "items" and row["valuePass"] is None
        for row in grounding["rules"]
    )
    assert any(r["fieldPath"] == "items" and r["page"] == 3 for r in grounding["pred"])
    assert example["metrics"]["extract_unified_page_f1"] == 0.5
    assert example["metrics"]["extract_unified_grounded_f1"] == 0.0


def test_detailed_value_verdict_without_locations_has_no_grounding_claim() -> None:
    result = ExtractEvaluator(collect_grounding=True).evaluate(_inference_result({"po_number": "PO-1"}), _test_case())
    assert result.grounding_diagnostics is not None
    (row,) = result.grounding_diagnostics
    assert row.value_pass and row.page_pass is None and row.grounded_pass is None


def test_literal_and_nested_paths_keep_distinct_grounding_verdicts() -> None:
    box = [0.1, 0.2, 0.3, 0.1]
    case = _test_case()
    case.expected_output = {"a": {"b": "one"}, "a.b": "two"}
    case.data_schema = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "properties": {"b": {"type": "string"}}},
            "a.b": {"type": "string"},
        },
    }
    case.test_rules = [
        ExtractFieldTestRule.model_validate({"field_path": "a.b", "evidence": [{"page": 1, "bbox": box}]})
    ]
    inference = _inference_result({"a": {"b": "one"}, "a.b": "wrong"})
    inference.output.field_citations = [FieldCitation(field_path="a.b", page=1, bbox=box)]
    result = ExtractEvaluator(collect_grounding=True).evaluate(inference, case)
    assert result.grounding_diagnostics is not None
    assert [(r.value_pass, r.grounded_pass) for r in result.grounding_diagnostics] == [(True, True), (False, False)]


def test_compute_metrics_matches_evaluate() -> None:
    evaluator = ExtractEvaluator()
    inference_result = _inference_result({"po_number": "PO-1"})
    test_case = _test_case()

    bundle = evaluator.compute_metrics(inference_result, test_case)
    result = evaluator.evaluate(inference_result, test_case)

    assert isinstance(bundle, ExtractMetricBundle)
    assert [(m.metric_name, m.value) for m in bundle.metrics] == [(m.metric_name, m.value) for m in result.metrics]
    assert [(m.metric_name, m.value) for m in bundle.diagnostic_metrics] == [
        (m.metric_name, m.value) for m in result.diagnostic_metrics
    ]


def test_compute_metrics_returns_normalized_inputs() -> None:
    bundle = ExtractEvaluator().compute_metrics(_inference_result({"po_number": "PO-1"}), _test_case())

    assert isinstance(bundle.inputs, ExtractScoringInputs)
    # The scored data, not the raw provider payload: a harness adding its own
    # metrics must see the same post-unwrap shape the package metrics saw.
    assert bundle.inputs.extracted_data == {"po_number": "PO-1"}
    assert bundle.inputs.expected_output == {"po_number": "PO-1"}
    assert [rule.field_path for rule in bundle.inputs.field_rules] == ["po_number"]


def test_rules_only_case_needs_expected_output_for_standalone_scoring() -> None:
    case = _test_case()
    case.expected_output = None
    prediction = _inference_result({"po_number": "PO-1"})
    evaluator = ExtractEvaluator()

    with pytest.raises(ValueError, match="expected_output"):
        evaluator.evaluate(prediction, case)
    assert not evaluator.can_evaluate(prediction, case)

    # A harness can still use normalized inputs for its own rule-based metrics.
    inputs = evaluator.compute_metrics(prediction, case).inputs
    assert inputs is not None
    assert inputs.extracted_data == {"po_number": "PO-1"}
    assert inputs.field_rules[0].field_path == "po_number"


@pytest.mark.parametrize("product_type", ["extract", None])
def test_rules_only_document_is_not_counted_as_a_missing_prediction(
    tmp_path: Path,
    product_type: str | None,
) -> None:
    case = _test_case()
    case.expected_output = None
    group = tmp_path / "group"
    group.mkdir()
    (group / "doc.pdf").touch()
    (group / "doc.test.json").write_text(case.model_dump_json(), encoding="utf-8")
    prediction = _inference_result({"po_number": "PO-1"})
    prediction.request.example_id = case.test_id
    (group / "doc.result.json").write_text(prediction.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="expected_output.*group/doc"):
        EvaluationRunner(tmp_path, tmp_path).run_evaluation(product_type=product_type)


def test_compute_metrics_accepts_a_harness_test_case_subclass() -> None:
    test_case = _test_case(HarnessExtractTestCase, source_label="fixture")

    bundle = ExtractEvaluator().compute_metrics(_inference_result({"po_number": "PO-1"}), test_case)

    assert any(m.metric_name == "extract_unified_value_f1" for m in bundle.metrics)


def test_structural_keys_partition_array_records_over_dense_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.evaluation.metrics.extract import array_record_match_metric

    case = _test_case()
    case.data_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "amount": {"type": "integer"}},
                },
            }
        },
    }
    case.expected_output = {"rows": [{"id": "A", "amount": 1}, {"id": "B", "amount": 2}]}
    case.test_rules = [ExtractFieldTestRule(field_path="rows", structural="match_by:id", evidence=[])]
    prediction = _inference_result({"rows": [{"id": "B", "amount": 3}, {"id": "A", "amount": 4}]})
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 3)

    metrics = {
        m.metric_name: m.value
        for m in ExtractEvaluator(auxiliary_metrics=True).compute_metrics(prediction, case).metrics
    }
    assert metrics["array_record_f1"] == 0.5
    assert metrics["extract_unified_value_f1"] == 0.5


def test_can_evaluate_accepts_a_harness_product_enum() -> None:
    # A harness declares ``product_type`` with its own enum, whose EXTRACT
    # member is a distinct object from this package's. Only the value matches,
    # and that has to be enough or the harness can never be scored here.
    inference_result = _inference_result({"po_number": "PO-1"}, cls=HarnessInferenceResult)
    assert inference_result.product_type is HarnessProductType.EXTRACT

    assert ExtractEvaluator().can_evaluate(inference_result, _test_case()) is True
    assert any(
        m.metric_name == "extract_unified_value_f1"
        for m in ExtractEvaluator().compute_metrics(inference_result, _test_case()).metrics
    )


class ForeignExtractTestCase(BaseModel):
    """A harness case class that extends the harness's own base, not this one.

    This is the shape that matters: the downstream harness has its own test-case
    hierarchy, so it never inherits from ``ExtractTestCase``.
    """

    test_id: str
    data_schema: dict[str, Any]
    expected_output: dict[str, Any] | None
    test_rules: list[dict[str, Any]] | None

    def get_extract_field_rules(self) -> list[Any]:
        return [ExtractFieldTestRule.model_validate(rule) for rule in self.test_rules or []]


def test_structural_guard_accepts_a_foreign_test_case() -> None:
    schema = {"type": "object", "properties": {"po_number": {"type": "string"}}}
    test_case = ForeignExtractTestCase(
        test_id="group/doc",
        data_schema=schema,
        expected_output={"po_number": "PO-1"},
        test_rules=[
            {
                "type": "extract_field",
                "field_path": "po_number",
                "expected_value": "PO-1",
                "evidence": [{"value": "PO-1"}],
            }
        ],
    )
    assert not isinstance(test_case, ExtractTestCase)
    assert is_extract_test_case(test_case)

    bundle = ExtractEvaluator().compute_metrics(_inference_result({"po_number": "PO-1"}), test_case)  # type: ignore[arg-type]
    assert {m.metric_name for m in bundle.metrics} >= {"extract_unified_value_f1"}


def test_structural_guard_rejects_a_non_extract_case() -> None:
    from extract_bench.test_cases.schema import ParseTestCase

    case = ParseTestCase(test_id="group/doc", group="group", file_path=Path("doc.pdf"))
    assert not is_extract_test_case(case)


def test_confidence_and_viewer_use_value_f1_after_layout_normalization(tmp_path: Path) -> None:
    pdf_path = tmp_path / "doc.pdf"
    test_json = tmp_path / "doc.test.json"
    result_json = tmp_path / "doc.result.json"
    claim_path = "claims[0].claim_number"
    test_json.write_text(
        json.dumps(
            {
                "data_schema": {
                    "type": "object",
                    "properties": {
                        "claims": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"claim_number": {"type": "string"}}},
                        },
                        "payment_details": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"amount": {"type": "number"}}},
                        },
                    },
                },
                "expected_output": {
                    "payment_details": [{"amount": 10, "claims": [{"claim_number": "AB123"}]}],
                },
                "test_rules": [
                    {"type": "extract_field", "field_path": claim_path, "evidence": [{"value": "XYZ-456"}]},
                ],
            },
        ),
        encoding="utf-8",
    )
    case = load_test_case(pdf_path, test_json)
    assert isinstance(case, ExtractTestCase)
    inference = _inference_result({"payment_details": [{"amount": 10}], "claims": [{"claim_number": "XYZ-456"}]})
    assert isinstance(inference.output, ExtractOutput)
    inference.output.field_citations = [FieldCitation(field_path=claim_path, page=1, confidence=0.9)]
    result_json.write_text(inference.model_dump_json(), encoding="utf-8")

    metrics = {
        metric.metric_name: metric
        for metric in ExtractEvaluator(auxiliary_metrics=True).compute_metrics(inference, case).metrics
    }
    assert metrics["extract_unified_value_f1"].value == 1.0
    carrier = metrics["confidence_scoped_auc"]
    assert carrier.metadata["correct_fields"] == 1
    assert carrier.metadata["field_rows_sample"][0]["matched_gt_path"] == claim_path

    payload = build_doc_payload(
        {
            "id": "doc",
            "description": "",
            "domain": "",
            "source": "",
            "notes": "",
            "phi_present": False,
            "schema_leaves": 2,
            "gt_leaves": 2,
            "pages": 1,
            "paths": {
                "dataset_dir": str(tmp_path),
                "pdf": str(pdf_path),
                "test_json": str(test_json),
                "result_json": str(result_json),
                "pdf_url": None,
                "markdown": None,
            },
            "metrics_from_report": {},
        },
        include_details=True,
    )
    (row,) = payload["field_rows"]
    assert (row["matched_gt_path"], row["expected_value"], row["correct"]) == (claim_path, "AB123", True)


@pytest.mark.parametrize(
    ("latency_ms", "official", "extended"),
    [(1_800_000, 1.0, 1.0), (1_800_001, 0.0, 1.0), (10_800_000, 0.0, 1.0), (10_800_001, 0.0, 0.0)],
)
def test_late_value_and_grounding_keep_window_boundaries_and_official_alias(
    latency_ms: int,
    official: float,
    extended: float,
) -> None:
    case = _test_case()
    bbox = [0.1, 0.1, 0.2, 0.1]
    case.test_rules = [
        ExtractFieldTestRule.model_validate(
            {"field_path": "po_number", "evidence": [{"page": 1, "bbox": bbox, "value": "PO-1"}]},
        ),
    ]
    inference = _inference_result({"po_number": "PO-1"})
    inference.latency_in_ms = latency_ms
    inference.output.field_citations = [FieldCitation(field_path="po_number", page=1, bbox=bbox)]
    original = inference.model_dump()
    result = ExtractEvaluator(collect_grounding=True).evaluate(inference, case)
    assert result.grounding_diagnostics is not None
    (row,) = result.grounding_diagnostics
    assert (row.value_pass, row.page_pass, row.grounded_pass) == (bool(official),) * 3
    metrics = {metric.metric_name: metric for metric in result.metrics}
    for name in ("extract_unified_value_f1", "extract_unified_grounded_f1"):
        assert metrics[name].value == metrics[f"{name}@30m"].value == official
        assert metrics[f"{name}@3h"].value == extended
    assert metrics["extract_unified_value_f1"].metadata["v_correct"] == official
    assert result.success is True
    assert inference.model_dump() == original
    assert next(stat.value for stat in result.stats if stat.name == "latency_ms") == latency_ms


def test_late_default_matches_cannot_earn_official_credit() -> None:
    case = _test_case()
    case.data_schema["properties"]["po_number"]["default"] = "PO-1"
    inference = _inference_result({})
    inference.latency_in_ms = 1_800_001
    metrics = {metric.metric_name: metric for metric in ExtractEvaluator().compute_metrics(inference, case).metrics}
    assert metrics["extract_unified_value_f1"].value == 0.0
    assert metrics["extract_unified_value_f1@3h"].value == 1.0


def test_windowed_aggregates_include_late_and_failed_documents(tmp_path: Path) -> None:
    evaluator = ExtractEvaluator()
    case = _test_case()
    results = []
    for latency_ms in (1_000, 1_800_001, 10_800_001):
        inference = _inference_result({"po_number": "PO-1"})
        inference.latency_in_ms = latency_ms
        results.append(evaluator.evaluate(inference, case))
    runner = EvaluationRunner(tmp_path)
    results.extend(
        runner._synthesize_failure_results(
            failure_entries=[{"example_id": "missing", "error": "extraction failed"}],
            evaluated_result_keys=set(),
            test_cases_dict={"missing": case.model_copy(update={"test_id": "missing"})},
            successful_results=results,
            pipeline_name="fake",
            product_type="extract",
        )
    )
    aggregate = runner._aggregate_metrics(results)
    assert aggregate["avg_extract_unified_value_f1"] == aggregate["avg_extract_unified_value_f1@30m"] == 0.25
    assert aggregate["avg_extract_unified_value_f1@3h"] == 0.5


def test_evaluator_excludes_diagnostics_from_all_value_metrics_without_changing_case() -> None:
    case = _test_case()
    case.data_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}, "confidence": {"type": "number"}},
                },
            }
        },
    }
    case.expected_output = {"rows": [{"amount": 42, "confidence": 1}]}
    case.test_rules = [ExtractFieldTestRule(field_path="rows[].confidence", exclude_from_metrics=True, evidence=[])]
    inference = _inference_result({"rows": [{"amount": 42, "confidence": 0.25}]})
    bundle = ExtractEvaluator(auxiliary_metrics=True).compute_metrics(inference, case)
    metrics = {m.metric_name: m.value for m in bundle.metrics}
    assert metrics["accuracy"] == metrics["array_record_f1"] == metrics["extract_unified_value_f1"] == 1
    assert case.expected_output["rows"][0]["confidence"] == 1
    assert inference.output.extracted_data["rows"][0]["confidence"] == 0.25
    assert "confidence" in case.data_schema["properties"]["rows"]["items"]["properties"]


@pytest.mark.parametrize("identity_keys", ["confidence", "record_id,confidence"])
def test_excluded_matching_keys_are_rejected(identity_keys: str) -> None:
    case = _test_case()
    case.data_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "string"},
                        "amount": {"type": "number"},
                        "confidence": {"type": "number"},
                    },
                },
            }
        },
    }
    case.expected_output = {"rows": [{"record_id": "a", "amount": 10, "confidence": 1}]}
    case.test_rules = [
        ExtractFieldTestRule(field_path="rows", structural="match_by:" + identity_keys, evidence=[]),
        ExtractFieldTestRule(field_path="rows[].confidence", exclude_from_metrics=True, evidence=[]),
    ]
    with pytest.raises(ValueError, match="excluded.*confidence"):
        ExtractEvaluator().compute_metrics(_inference_result(case.expected_output), case)


def test_nonexcluded_match_by_keys_are_preserved() -> None:
    case = _test_case()
    case.data_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                },
            }
        },
    }
    case.expected_output = {"rows": [{"record_id": "a", "confidence": 1}, {"record_id": "b", "confidence": 0}]}
    case.test_rules = [
        ExtractFieldTestRule(field_path="rows", structural="match_by:record_id", evidence=[]),
        ExtractFieldTestRule(field_path="rows[].confidence", exclude_from_metrics=True, evidence=[]),
    ]
    bundle = ExtractEvaluator(auxiliary_metrics=True).compute_metrics(
        _inference_result({"rows": [{"record_id": "b", "confidence": 1}, {"record_id": "a", "confidence": 0}]}), case
    )
    assert bundle.inputs.identity_keys_by_path == {("rows",): ["record_id"]}
    assert next(m.value for m in bundle.metrics if m.metric_name == "accuracy") == 1


@pytest.mark.parametrize(("prediction", "expected_score"), [(10, 1), (999, 0)])
@pytest.mark.parametrize(
    ("wrapped", "citation_path"),
    [(False, "value"), (True, "value.amount"), (True, "value")],
    ids=["literal-value", "transport-leaf", "transport-object"],
)
def test_excluded_diagnostics_preserve_literal_value_in_metrics_calibration_and_viewer(
    prediction: int,
    expected_score: int,
    wrapped: bool,
    citation_path: str,
    tmp_path: Path,
) -> None:
    case = _test_case()
    field = "amount" if wrapped else "value"
    case.data_schema = {"type": "object", "properties": {field: {"type": "number"}, "confidence": {"type": "number"}}}
    case.expected_output = {field: 10, "confidence": 1}
    case.test_rules = [ExtractFieldTestRule(field_path="confidence", exclude_from_metrics=True, evidence=[])]
    predicted = {field: prediction, "confidence": 0.2}
    inference = _inference_result({"value": predicted} if wrapped else predicted)
    assert isinstance(inference.output, ExtractOutput)
    inference.output.field_citations = [FieldCitation(field_path=citation_path, page=1, confidence=0.9)]
    metrics = {
        m.metric_name: m for m in ExtractEvaluator(auxiliary_metrics=True).compute_metrics(inference, case).metrics
    }
    assert metrics["extract_unified_value_f1"].value == expected_score
    if expected_score == 1:
        assert metrics["accuracy"].value == 1
    else:
        assert metrics["accuracy"].value < 1
    (row,) = metrics["confidence_scoped_auc"].metadata["field_rows_sample"]
    assert row["predicted_path"] == row["matched_gt_path"] == field
    assert row["confidence"] == 0.9
    assert row["correct"] == bool(expected_score)
    coverage = metrics["confidence_signal_coverage"]
    assert coverage.value == 1
    assert coverage.metadata["emitted_leaf_count"] == coverage.metadata["scored_leaf_count"] == 1

    test_json = tmp_path / "doc.test.json"
    result_json = tmp_path / "doc.result.json"
    test_json.write_text(
        json.dumps(
            {
                "data_schema": case.data_schema,
                "expected_output": case.expected_output,
                "test_rules": [rule.model_dump() for rule in case.get_extract_field_rules()],
            }
        ),
        encoding="utf-8",
    )
    result_json.write_text(inference.model_dump_json(), encoding="utf-8")
    payload = build_doc_payload(
        {
            "id": "doc",
            "description": "",
            "domain": "",
            "source": "",
            "notes": "",
            "phi_present": False,
            "schema_leaves": 2,
            "gt_leaves": 2,
            "pages": 1,
            "paths": {
                "dataset_dir": str(tmp_path),
                "pdf": str(tmp_path / "doc.pdf"),
                "test_json": str(test_json),
                "result_json": str(result_json),
                "pdf_url": None,
                "markdown": None,
            },
            "metrics_from_report": {},
        },
        include_details=True,
    )
    (viewer_row,) = payload["field_rows"]
    assert viewer_row["matched_gt_path"] == field
    assert viewer_row["correct"] == bool(expected_score)
    assert viewer_row["confidence"] == 0.9
    assert payload["metrics"]["confidence_signal_emitted_leaf_count"] == 1
    assert payload["metrics"]["confidence_signal_scored_leaf_count"] == 1
    assert inference.output.field_citations[0].field_path == citation_path


@pytest.mark.parametrize(
    ("nested_gold", "nested_prediction", "expected_projections"),
    [(False, False, 1), (True, False, 2), (False, True, 2)],
)
def test_native_inputs_preserve_pre_eob_layout_and_exclusions_without_duplicate_projection(
    nested_gold: bool,
    nested_prediction: bool,
    expected_projections: int,
) -> None:
    from extract_bench.evaluation.metrics.extract.field_exclusions import project_evaluation_fields

    claim_schema = {
        "type": "object",
        "properties": {
            "claim_number": {"type": "string"},
            "confidence": {"type": "number"},
        },
    }
    schema = {
        "type": "object",
        "properties": {
            "claims": {"type": "array", "items": claim_schema},
            "payment_details": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "claims": {"type": "array", "items": claim_schema},
                    },
                },
            },
        },
    }
    expected = {"payment_details": [{"amount": 10}], "claims": [{"claim_number": "A", "confidence": 1}]}
    actual = {"payment_details": [{"amount": 10}], "claims": [{"claim_number": "A", "confidence": 0.2}]}
    if nested_gold:
        expected["payment_details"][0]["claims"] = expected.pop("claims")
    if nested_prediction:
        actual["payment_details"][0]["claims"] = actual.pop("claims")
    case = _test_case()
    case.data_schema, case.expected_output = schema, expected
    case.test_rules = [
        ExtractFieldTestRule(field_path=path, exclude_from_metrics=True, evidence=[])
        for path in ("claims[].confidence", "payment_details[].claims[].confidence")
    ]
    originals = copy.deepcopy((expected, actual))
    with patch(
        "extract_bench.evaluation.evaluators.extract.project_evaluation_fields", wraps=project_evaluation_fields
    ) as projection:
        bundle = ExtractEvaluator().compute_metrics(_inference_result(actual), case, apply_scoring_windows=False)
    assert projection.call_count == expected_projections
    assert next(metric.value for metric in bundle.metrics if metric.metric_name == "extract_unified_value_f1") == 1
    inputs = bundle.inputs
    assert inputs is not None
    native_gold = {"payment_details": [{"amount": 10}], "claims": [{"claim_number": "A"}]}
    native_pred = copy.deepcopy(native_gold)
    if nested_gold:
        native_gold["payment_details"][0]["claims"] = native_gold.pop("claims")
    if nested_prediction:
        native_pred["payment_details"][0]["claims"] = native_pred.pop("claims")
    assert inputs.native_expected_output == native_gold
    assert inputs.normalization.extracted_data == native_pred
    assert (expected, actual) == originals


def test_unwindowed_bundle_retains_late_verdicts_for_harness_reporting() -> None:
    inference = _inference_result({"po_number": "PO-1"})
    inference.latency_in_ms = 1_800_001
    evaluator = ExtractEvaluator()
    raw = evaluator.compute_metrics(inference, _test_case(), apply_scoring_windows=False)
    timed = evaluator.compute_metrics(inference, _test_case())
    assert next(metric.value for metric in raw.metrics if metric.metric_name == "extract_unified_value_f1") == 1
    assert all("@" not in metric.metric_name for metric in raw.metrics + raw.diagnostic_metrics)
    assert next(metric.value for metric in timed.metrics if metric.metric_name == "extract_unified_value_f1") == 0


def test_datalab_scores_projected_json_and_counts_only_on_time_predictions() -> None:
    pytest.importorskip("omni_extract_bench")
    case = _test_case().model_copy(
        update={
            "expected_output": {"po_number": "PO-1", "blank": None, "memo": "private"},
            "data_schema": {"properties": {key: {"type": "string"} for key in ("po_number", "blank", "memo")}},
            "test_rules": [
                ExtractFieldTestRule(field_path="memo", exclude_from_metrics=True),
            ],
        }
    )
    inference = _inference_result({"po_number": "PO-1", "blank": "invented", "extra": "x", "memo": "changed"})
    inference.latency_in_ms = 30 * 60 * 1000 + 1
    args = (inference.model_dump(), case.model_dump(), "extract", False, "extract")
    plain = _evaluate_single_worker(*args)
    opted_in = _evaluate_single_worker(*args, omniextractbench=True)
    assert opted_in["metrics"] == plain["metrics"]
    assert not any(m["metric_name"].startswith("datalab_") for m in plain["diagnostic_metrics"])
    metrics = {m["metric_name"]: m["value"] for m in opted_in["diagnostic_metrics"]}
    assert metrics["datalab_field_matching_accuracy@3h"] == pytest.approx(1 / 3)
    assert metrics["datalab_field_matching_precision@3h"] == pytest.approx(1 / 3)
    assert metrics["datalab_field_matching_recall@3h"] == 1.0
    assert metrics["datalab_field_matching_f1@3h"] == 0.5
    assert metrics["datalab_field_matching_accuracy"] == metrics["datalab_field_matching_accuracy@30m"] == 0.0


def test_datalab_uses_canonical_gold_when_extractbench_accepts_a_rounded_value() -> None:
    pytest.importorskip("omni_extract_bench")
    case = _test_case().model_copy(
        update={
            "expected_output": {"revenue": 90.457, "period": "Q2"},
            "data_schema": {"properties": {"revenue": {"type": "number"}, "period": {"type": "string"}}},
            "test_rules": [
                ExtractFieldTestRule.model_validate(
                    {"field_path": "revenue", "evidence": [{"value": 90.457}, {"value": 90.5}]},
                ),
            ],
        },
    )
    result = ExtractEvaluator(omniextractbench=True).evaluate(
        _inference_result({"period": "Q2", "revenue": 90.5}),
        case,
    )
    assert next(m.value for m in result.metrics if m.metric_name == "extract_unified_value_f1") == 1.0
    diagnostic = next(m for m in result.diagnostic_metrics if m.metric_name == "datalab_field_matching_accuracy")
    assert diagnostic.value == 0.5


def test_unsupported_datalab_schema_identifies_document_even_if_inference_failed(tmp_path: Path) -> None:
    pytest.importorskip("omni_extract_bench")
    case = _test_case()
    case.data_schema = {"type": "object", "properties": {"po_number": {"$ref": "#/$defs/missing"}}}
    args = (_inference_result({"po_number": "PO-1"}).model_dump(), case.model_dump(), "extract", False, "extract")
    assert _evaluate_single_worker(*args)["success"]
    with pytest.raises(ValueError, match="group/doc: OmniExtractBench"):
        _evaluate_single_worker(*args, omniextractbench=True)

    runner = EvaluationRunner(output_dir=tmp_path, omniextractbench=True)
    with pytest.raises(ValueError, match="group/doc: OmniExtractBench"):
        runner._synthesize_failure_results(
            failure_entries=[{"example_id": case.test_id, "error": "timeout"}],
            evaluated_result_keys=set(),
            test_cases_dict={case.test_id: case},
            successful_results=[],
            pipeline_name="fake",
            product_type="extract",
        )


def test_missing_optional_scorer_fails_before_inference(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from importlib.util import find_spec

    from extract_bench.pipeline.cli import PipelineCLI

    if find_spec("omni_extract_bench") is not None:
        pytest.skip("Requires a base installation")
    with patch("extract_bench.pipeline.cli.InferenceCLI.run") as infer:
        with pytest.raises(ValueError, match=r"llama-extract-bench\[omniextractbench\]"):
            ExtractEvaluator(omniextractbench=True)
        assert PipelineCLI().run("fake", input_dir=tmp_path, omniextractbench=True) == 1
        infer.assert_not_called()
        assert "llama-extract-bench[omniextractbench]" in capsys.readouterr().err


@pytest.mark.parametrize("has_other_split", [True, False])
def test_pipeline_counts_missing_split_without_recorded_errors(tmp_path: Path, has_other_split: bool) -> None:
    pytest.importorskip("omni_extract_bench")
    from extract_bench.pipeline.cli import PipelineCLI

    data = tmp_path / "data"
    output = tmp_path / "out" / "cached"
    output.mkdir(parents=True)
    annotation = {
        "data_schema": {"type": "object", "properties": {"po_number": {"type": "string"}}},
        "expected_output": {"po_number": "PO-1"},
    }
    for group in ("short", "long") if has_other_split else ("short",):
        (data / group).mkdir(parents=True)
        (data / group / "doc.pdf").touch()
        (data / group / "doc.test.json").write_text(json.dumps(annotation), encoding="utf-8")
    if has_other_split:
        (output / "_metadata.json").write_text("{}", encoding="utf-8")
        result = _inference_result(annotation["expected_output"])
        result.request.example_id = "long/doc"
        (output / "long").mkdir()
        (output / "long/doc.result.json").write_text(result.model_dump_json(), encoding="utf-8")

    status = PipelineCLI().run(
        output.name,
        input_dir=data,
        output_dir=output.parent,
        skip_inference=True,
        open_report=False,
        omniextractbench=True,
    )
    assert status == 0
    if has_other_split:
        # A renamed cache still contains the original pipeline name in each prediction.
        scored = json.loads((output / "long/_evaluation_report.json").read_text(encoding="utf-8"))
        assert scored["total_examples"] == 1
        assert scored["aggregate_diagnostic_metrics"]["avg_datalab_field_matching_f1"] == 1.0
    report_dir = output / "short" if has_other_split else output
    report = json.loads((report_dir / "_evaluation_report.json").read_text(encoding="utf-8"))
    assert report["total_examples"] == 1
    assert report["aggregate_metrics"]["avg_extract_unified_value_f1"] == 0.0
    assert report["aggregate_diagnostic_metrics"]["avg_datalab_field_matching_f1"] == 0.0
