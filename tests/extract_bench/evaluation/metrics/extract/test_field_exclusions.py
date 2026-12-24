from __future__ import annotations

import copy
from typing import Any

import pytest

from extract_bench.evaluation.metrics.extract.unified_evidence_metric import compute_unified_evidence_metrics
from extract_bench.test_cases.schema import ExtractFieldTestRule


def test_excluded_diagnostics_do_not_affect_alignment_counts_or_mutate_requests() -> None:
    schema = {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": {"$ref": "#/$defs/row"}}},
        "$defs": {
            "row": {
                "type": "object",
                "required": ["amount", "confidence"],
                "properties": {"amount": {"type": "number"}, "confidence": {"type": "number"}},
            }
        },
    }
    expected = {"rows": [{"amount": 1, "confidence": 1}, {"amount": 2, "confidence": 0}]}
    actual = {"rows": [{"amount": 2, "confidence": 1}, {"amount": 1, "confidence": 0}]}
    originals = copy.deepcopy((expected, actual, schema))
    rules = [ExtractFieldTestRule(field_path="rows[].confidence", exclude_from_metrics=True, evidence=[])]

    def scored(prediction: Any) -> Any:
        return next(
            m
            for m in compute_unified_evidence_metrics(expected, prediction, rules, data_schema=schema)
            if m.metric_name == "extract_unified_value_f1"
        )

    result = scored(actual)
    assert result.value == 1
    assert result.metadata["expected_cells"] == result.metadata["predicted_cells"] == 2
    assert (expected, actual, schema) == originals
    assert scored({"rows": [{"amount": 2}, {"amount": 1}]}).value == 1
    extra = scored({"rows": actual["rows"] + [{"amount": 3, "confidence": 0.5}]})
    assert extra.metadata["predicted_cells"] == 3
    assert extra.value == pytest.approx(0.8)
    assert scored({"rows": [{"amount": 9, "confidence": 1}, {"amount": 2, "confidence": 0}]}).value == 0.5


def test_exclusion_removes_fully_excluded_nested_containers_and_grounding() -> None:
    schema = {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "diagnostics": {"type": "object", "properties": {"confidence": {"type": "number"}}},
        },
    }
    rules = [
        ExtractFieldTestRule(
            field_path="diagnostics.confidence",
            exclude_from_metrics=True,
            evidence=[{"value": 1, "page": 1, "bbox": [0, 0, 1, 1]}],
        )
    ]
    metrics = compute_unified_evidence_metrics(
        {"amount": 1, "diagnostics": {"confidence": 1}},
        {"amount": 1, "diagnostics": {"confidence": 0.1}},
        rules,
        data_schema=schema,
    )
    f1 = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert f1.value == 1
    assert f1.metadata["expected_cells"] == f1.metadata["predicted_cells"] == 1
    assert not any(m.metric_name.startswith("extract_unified_grounded") for m in metrics)


@pytest.mark.parametrize("path", ["rows[0].confidence", "rows[].missing"])
def test_exclusion_rejects_row_specific_or_missing_schema_paths(path: str) -> None:
    schema = {
        "type": "object",
        "properties": {
            "rows": {"type": "array", "items": {"type": "object", "properties": {"confidence": {"type": "number"}}}}
        },
    }
    with pytest.raises(ValueError):
        compute_unified_evidence_metrics(
            {"rows": []},
            {"rows": []},
            [ExtractFieldTestRule(field_path=path, exclude_from_metrics=True)],
            data_schema=schema,
        )


@pytest.mark.parametrize("diagnostics", [{"confidence": 0.2}, None])
def test_excluding_only_child_of_nullable_object_cannot_credit_an_empty_container(diagnostics: Any) -> None:
    schema = {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "diagnostics": {
                "anyOf": [{"type": "object", "properties": {"confidence": {"type": "number"}}}, {"type": "null"}]
            },
        },
    }
    rules = [ExtractFieldTestRule(field_path="diagnostics.confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(
        {"amount": 1, "diagnostics": {"confidence": 1}},
        {"amount": 0, "diagnostics": diagnostics},
        rules,
        data_schema=schema,
    )
    f1 = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert f1.value == 0
    assert f1.metadata["expected_cells"] == f1.metadata["predicted_cells"] == 1


def test_exclusion_applies_inside_supported_top_level_value_wrapper() -> None:
    schema = {"type": "object", "properties": {"amount": {"type": "number"}, "confidence": {"type": "number"}}}
    rules = [ExtractFieldTestRule(field_path="confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(
        {"value": {"amount": 1, "confidence": 1}},
        {"value": {"amount": 1, "confidence": 0.2}},
        rules,
        data_schema=schema,
    )
    f1 = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert f1.value == 1
    assert f1.metadata["expected_cells"] == f1.metadata["predicted_cells"] == 1


@pytest.mark.parametrize("nested", [False, True])
def test_excluded_columns_cannot_outvote_facts_in_residual_row_assignment(nested: bool) -> None:
    from extract_bench.evaluation.metrics.extract.unified_evidence_metric import ValueCell

    item_schema = {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "note": {"type": "string"},
            "confidence": {"type": "number"},
            "trace": {"type": "string"},
        },
    }
    expected_rows = [
        {"amount": 10, "note": "aa", "confidence": 1, "trace": "first"},
        {"amount": 20, "note": "bb", "confidence": 0, "trace": "second"},
    ]
    actual_rows = [
        {"amount": 20, "note": "x", "confidence": 1, "trace": "first"},
        {"amount": 10, "note": "y", "confidence": 0, "trace": "second"},
    ]
    row_path = "rows[]"
    if nested:
        item_schema = {"type": "object", "properties": {"entries": {"type": "array", "items": item_schema}}}
        expected_rows = [{"entries": [row]} for row in expected_rows]
        actual_rows = [{"entries": [row]} for row in actual_rows]
        row_path += ".entries[]"
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": item_schema}}}
    rules = [
        ExtractFieldTestRule(field_path=f"{row_path}.{key}", exclude_from_metrics=True, evidence=[])
        for key in ["confidence", "trace"]
    ]
    cells: list[ValueCell] = []
    metrics = compute_unified_evidence_metrics(
        {"rows": expected_rows}, {"rows": actual_rows}, rules, data_schema=schema, value_cells=cells
    )
    f1 = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    suffix = ".entries[0].amount" if nested else ".amount"
    pairings = {
        cell.gt_path: cell.pred_path for cell in cells if cell.gt_path is not None and cell.gt_path.endswith(".amount")
    }
    assert pairings == {"rows[0]" + suffix: "rows[1]" + suffix, "rows[1]" + suffix: "rows[0]" + suffix}
    assert f1.value == 0.5


@pytest.mark.parametrize(
    ("array_path", "key", "excluded"),
    [
        ("rows", "confidence", "rows[].confidence"),
        ("rows", "amount,confidence", "rows[].confidence"),
        ("groups[0].rows", "confidence", "groups[].rows[].confidence"),
        ("rows", "diagnostics", "rows[].diagnostics.confidence"),
    ],
)
def test_direct_scorer_rejects_match_by_over_excluded_fields(array_path: str, key: str, excluded: str) -> None:
    rules = [
        ExtractFieldTestRule(field_path=array_path, structural="match_by:" + key, evidence=[]),
        ExtractFieldTestRule(field_path=excluded, exclude_from_metrics=True, evidence=[]),
    ]
    # Even empty inputs must reject conflicting annotations before matching.
    with pytest.raises(ValueError, match=r"match_by.*excluded"):
        compute_unified_evidence_metrics({}, {}, rules, data_schema={"type": "object"})


def test_exclusion_keeps_included_allof_sibling_facts() -> None:
    schema = {
        "type": "object",
        "properties": {
            "anchor": {"type": "string"},
            "details": {
                "type": "object",
                "properties": {"confidence": {"type": "number"}},
                "allOf": [{"properties": {"amount": {"type": "number"}}}],
            },
        },
    }
    rules = [ExtractFieldTestRule(field_path="details.confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(
        {"anchor": "same", "details": {"confidence": 1, "amount": 10}},
        {"anchor": "same", "details": {"confidence": 0.2, "amount": 999}},
        rules,
        data_schema=schema,
    )
    result = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert result.value == 0.5
    assert result.metadata["expected_cells"] == result.metadata["predicted_cells"] == 2


@pytest.mark.parametrize("combinator", ["anyOf", "oneOf"])
def test_exclusion_in_one_union_branch_does_not_delete_another_branch_fact(combinator: str) -> None:
    schema = {
        "type": "object",
        "properties": {"anchor": {"type": "string"}},
        combinator: [
            {
                "properties": {
                    "details": {
                        "type": "object",
                        "properties": {"confidence": {"type": "number"}},
                        "required": ["confidence"],
                    }
                },
                "required": ["details"],
            },
            {
                "properties": {
                    "details": {"type": "object", "properties": {"amount": {"type": "number"}}, "required": ["amount"]}
                },
                "required": ["details"],
            },
        ],
    }
    rules = [ExtractFieldTestRule(field_path="details.confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(
        {"anchor": "same", "details": {"amount": 10}},
        {"anchor": "same", "details": {"amount": 999}},
        rules,
        data_schema=schema,
    )
    result = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert result.value == 0.5
    assert result.metadata["expected_cells"] == result.metadata["predicted_cells"] == 2


def test_exclusion_cannot_turn_literal_value_field_into_transport_wrapper() -> None:
    schema = {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}}
    rules = [ExtractFieldTestRule(field_path="confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(
        {"value": 10, "confidence": 1}, {"value": 999, "confidence": 0.2}, rules, data_schema=schema
    )
    result = next(m for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert result.value == 0
    assert result.metadata["expected_cells"] == result.metadata["predicted_cells"] == 1


@pytest.mark.parametrize("sibling", [{"description": "diagnostic metadata"}, {"type": "object"}])
def test_metadata_siblings_cannot_credit_fully_excluded_containers(sibling: dict[str, Any]) -> None:
    schema = {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "diagnostics": {
                "allOf": [
                    {"type": "object", "properties": {"confidence": {"type": "number"}}},
                    sibling,
                ],
            },
        },
    }
    metrics = compute_unified_evidence_metrics(
        {"amount": 10, "diagnostics": {"confidence": 1}},
        {"amount": 999, "diagnostics": {"confidence": 0.2}},
        [ExtractFieldTestRule(field_path="diagnostics.confidence", exclude_from_metrics=True, evidence=[])],
        data_schema=schema,
    )
    f1 = next(metric for metric in metrics if metric.metric_name == "extract_unified_value_f1")
    assert f1.value == 0
    assert f1.metadata["expected_cells"] == f1.metadata["predicted_cells"] == 1


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("citation_path", ["value.amount", "value"])
def test_transport_citation_projection_preserves_leaf_grounding_without_promoting_root_boxes(
    as_dict: bool,
    citation_path: str,
) -> None:
    from extract_bench.schemas.extract_output import FieldCitation

    schema = {"properties": {"amount": {"type": "number"}, "confidence": {"type": "number"}}}
    bbox = [0.1, 0.1, 0.2, 0.1]
    citation = {"field_path": citation_path, "page": 1, "bbox": bbox, "confidence": 0.9}
    rules = [
        ExtractFieldTestRule(field_path="confidence", exclude_from_metrics=True, evidence=[]),
        ExtractFieldTestRule(field_path="amount", evidence=[{"value": 10, "page": 1, "bbox": bbox}]),
    ]
    actual = {"value": {"amount": 10, "confidence": 0.2}}
    original = copy.deepcopy(actual)
    metrics = {
        metric.metric_name: metric
        for metric in compute_unified_evidence_metrics(
            {"amount": 10, "confidence": 1},
            actual,
            rules,
            [citation if as_dict else FieldCitation.model_validate(citation)],
            data_schema=schema,
        )
    }
    assert metrics["extract_unified_value_f1"].value == 1
    assert metrics["extract_unified_grounded_f1"].value == (1 if citation_path == "value.amount" else 0)
    assert citation["field_path"] == citation_path
    assert actual == original


@pytest.mark.parametrize("array_schema", [{"type": "array"}, {"type": "array", "items": True}])
def test_exclusion_preserves_factual_arrays_without_object_items(array_schema: dict[str, Any]) -> None:
    schema = {
        "type": "object",
        "properties": {
            "anchor": {"type": "string"},
            "result": {
                "anyOf": [
                    {"type": "object", "properties": {"confidence": {"type": "number"}}},
                    array_schema,
                ],
            },
        },
    }
    expected = {"anchor": "same", "result": ["right"]}
    actual = {"anchor": "same", "result": ["wrong"]}
    rules = [ExtractFieldTestRule(field_path="result.confidence", exclude_from_metrics=True, evidence=[])]
    metrics = compute_unified_evidence_metrics(expected, actual, rules, data_schema=schema)
    f1 = next(metric for metric in metrics if metric.metric_name == "extract_unified_value_f1")
    assert f1.value == 0.5
    assert f1.metadata["expected_cells"] == f1.metadata["predicted_cells"] == 2


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_excluded_subtree_citations_are_removed_after_wrapper_translation_without_mutation(
    as_dict: bool,
    wrapped: bool,
) -> None:
    from extract_bench.evaluation.metrics.extract.field_exclusions import project_evaluation_citations
    from extract_bench.schemas.extract_output import FieldCitation

    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "diagnostics": {"type": "object", "properties": {"confidence": {"type": "number"}}},
                    },
                },
            }
        },
    }
    actual = {"rows": [{"amount": 10, "diagnostics": {"confidence": 0.2}}]}
    rules = [ExtractFieldTestRule(field_path="rows[].diagnostics", exclude_from_metrics=True)]
    paths = ["rows[0].amount", "rows[0].diagnostics.confidence", "rows[0].diagnostics_extra", "rows[0]"]
    raw = [{"field_path": ("value." if wrapped else "") + path, "page": 1} for path in paths]
    citations = raw if as_dict else [FieldCitation.model_validate(citation) for citation in raw]
    before = copy.deepcopy(citations)
    projected = project_evaluation_citations({"value": actual} if wrapped else actual, schema, rules, citations)
    retained = [citation["field_path"] if as_dict else citation.field_path for citation in projected]
    assert retained == [paths[0], paths[2], paths[3]]
    assert citations == before


@pytest.mark.parametrize("shape", ["object", "union", "array"])
@pytest.mark.parametrize("has_fact", [False, True])
def test_container_citations_follow_surviving_schema_branches(shape: str, has_fact: bool) -> None:
    from extract_bench.evaluation.metrics.extract.field_exclusions import project_evaluation_citations

    fields = {"confidence": {"type": "number"}}
    if has_fact:
        fields["amount"] = {"type": "number"}
    container = {"type": "object", "properties": fields}
    if shape == "union":
        container = {"anyOf": [container, {"type": "null"}]}
    if shape == "array":
        container = {"type": "array", "items": container}
    schema = {"type": "object", "properties": {"anchor": {"type": "string"}, "diagnostics": container}}
    rule_path = "diagnostics[].confidence" if shape == "array" else "diagnostics.confidence"
    paths = ["anchor", "diagnostics", "diagnostics[0]"] if shape == "array" else ["anchor", "diagnostics"]
    citations = [{"field_path": path, "page": 1} for path in paths]
    rules = [ExtractFieldTestRule(field_path=rule_path, exclude_from_metrics=True)]
    projected = project_evaluation_citations({}, schema, rules, citations)
    assert [citation["field_path"] for citation in projected] == (paths if has_fact else ["anchor"])
    assert [citation["field_path"] for citation in citations] == paths
