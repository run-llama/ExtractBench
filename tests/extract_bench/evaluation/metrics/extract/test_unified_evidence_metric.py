"""Tests for the unified evidence metric (array_record + OR-values + grounding)."""

from __future__ import annotations

import sys
from copy import deepcopy
from typing import Any

import pytest

from extract_bench.evaluation.metrics.extract import array_record_match_metric, unified_evidence_metric
from extract_bench.evaluation.metrics.extract.array_record_match_metric import (
    ArrayRecordMatchMetric,
)
from extract_bench.evaluation.metrics.extract.unified_evidence_metric import (
    build_rule_indexes,
    compute_unified_evidence_metrics,
    index_citations,
    iou_xywh,
    lookup,
    path_leaf,
)
from extract_bench.test_cases.schema import ExtractFieldTestRule, FieldEvidence


def test_path_leaf_strips_parent_and_trailing_index() -> None:
    assert path_leaf("account") == "account"
    assert path_leaf("holdings[0].security") == "security"
    assert path_leaf("entities[0].aliases[1].name") == "name"
    assert path_leaf("rows[2]") == "rows"


def _schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "as_of": {"type": ["string", "null"]},
            "holdings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "security": {"type": ["string", "null"]},
                        "coupon": {"type": ["number", "null"]},
                        "note": {"type": ["string", "null"]},
                    },
                },
            },
        },
    }


def _rule(
    path: str,
    *values: Any,
    page: int | None = None,
    bbox: list[float] | None = None,
    normalizers: list[str] | None = None,
) -> ExtractFieldTestRule:
    ev = [FieldEvidence(value=v, page=page, bbox=bbox) for v in values] or [FieldEvidence(value=None)]
    return ExtractFieldTestRule(field_path=path, evidence=ev, normalizers=normalizers or [])


def _leaf_rules_single(expected: dict[str, Any]) -> list[ExtractFieldTestRule]:
    """One single-evidence rule per leaf, value == expected (no alt, no bbox)."""
    rules: list[ExtractFieldTestRule] = [_rule("as_of", expected.get("as_of"))]
    for i, row in enumerate(expected["holdings"]):
        for key in ("security", "coupon", "note"):
            rules.append(_rule(f"holdings[{i}].{key}", row.get(key)))
    return rules


def _val(metrics: list[Any], name: str) -> float | None:
    return next((m.value for m in metrics if m.metric_name == name), None)


# --------------------------------------------------------------- reduction
def test_value_metrics_equal_array_record_on_single_evidence() -> None:
    expected = {
        "as_of": "2024-01-01",
        "holdings": [
            {"security": "AAA", "coupon": 5.0, "note": None},
            {"security": "BBB", "coupon": 6.0, "note": "x"},
        ],
    }
    actual = {  # one cell wrong, one row reordered -> exercises Hungarian + a miss
        "as_of": "2024-01-01",
        "holdings": [
            {"security": "BBB", "coupon": 6.0, "note": "x"},
            {"security": "AAA", "coupon": 9.9, "note": None},
        ],
    }
    arr = ArrayRecordMatchMetric(normalize_dates=True).compute(expected=expected, actual=actual, data_schema=_schema())
    uni = compute_unified_evidence_metrics(expected, actual, _leaf_rules_single(expected), [], _schema())
    assert _val(uni, "extract_unified_value_f1") == _val(arr, "array_record_f1")
    assert _val(uni, "extract_unified_value_recall") == _val(arr, "array_record_recall")
    assert _val(uni, "extract_unified_value_precision") == _val(arr, "array_record_precision")


def test_reserved_provenance_key_is_not_scored() -> None:
    # A reserved _provenance key (top-level + per record) is attribution metadata, not
    # an extracted cell. A perfect prediction carrying it must still score 1.0 — the
    # value metric must not count it in either the precision or recall denominator.
    expected = {
        "as_of": "2024-01-01",
        "holdings": [
            {"security": "AAA", "coupon": 5.0, "note": None},
            {"security": "BBB", "coupon": 6.0, "note": "x"},
        ],
    }
    with_prov = {
        **expected,
        "_provenance": {"page": 1},
        "holdings": [{**r, "_provenance": {"page": 2 + i}} for i, r in enumerate(expected["holdings"])],
    }
    uni = compute_unified_evidence_metrics(expected, with_prov, _leaf_rules_single(expected), [], _schema())
    assert _val(uni, "extract_unified_value_precision") == 1.0
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_f1") == 1.0


@pytest.mark.parametrize(
    ("gold", "prediction", "value_f1"),
    [
        ("2024-05-04", "04.05.2024", 1.0),
        ("4.5.2024", "2024-05-04", 1.0),
        ("2024-04-05", "04.05.2024", 0.0),
        ("2024-02-13", "02.13.2024", 0.0),
        ("2024-05-04", "04.05.2024.1", 0.0),
    ],
)
def test_german_dotted_dates_match_value_f1_in_day_month_order(gold: str, prediction: str, value_f1: float) -> None:
    metrics = compute_unified_evidence_metrics(
        {"as_of": gold},
        {"as_of": prediction},
        [_rule("as_of", gold)],
        [],
        _schema(),
    )

    assert _val(metrics, "extract_unified_value_f1") == value_f1


# ------------------------------------------------------------ OR-acceptance
def test_or_acceptable_alternate_value_passes() -> None:
    expected = {"as_of": None, "holdings": [{"security": "Acme Inc.", "coupon": 5.0, "note": None}]}
    actual = {"as_of": None, "holdings": [{"security": "Acme Incorporated", "coupon": 5.0, "note": None}]}
    # array_record sees a mismatch on `security`; the unified metric accepts the
    # alternate evidence value, so its recall is strictly higher.
    rules = _leaf_rules_single(expected)
    rules.append(_rule("holdings[0].security", "Acme Inc.", "Acme Incorporated"))
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=_schema())
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], _schema())
    assert _val(uni, "extract_unified_value_recall") > _val(arr, "array_record_recall")
    assert _val(uni, "extract_unified_value_recall") == 1.0


def test_alternate_evidence_values_use_full_assignment() -> None:
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "properties": {"name": {"type": ["string", "null"]}}},
            }
        },
    }
    expected = {"rows": [{"name": "apple"}, {"name": "apples"}]}
    actual = {"rows": [{"name": "apple"}, {"name": "applez"}]}
    rules = [
        _rule("rows[0].name", "apple", "applez"),
        _rule("rows[1].name", "apples", "apple"),
    ]

    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)

    assert _val(uni, "extract_unified_value_recall") == 1.0


def test_optional_terminal_punctuation_normalizer_is_field_scoped() -> None:
    expected = {"as_of": "1093' feet"}
    actual = {"as_of": "1093' feet."}
    schema = {"type": "object", "properties": {"as_of": {"type": ["string", "null"]}}}

    strict = compute_unified_evidence_metrics(expected, actual, [_rule("as_of", "1093' feet")], [], schema)
    normalized = compute_unified_evidence_metrics(
        expected,
        actual,
        [_rule("as_of", "1093' feet", normalizers=["optional_terminal_punctuation"])],
        [],
        schema,
    )

    assert _val(strict, "extract_unified_value_f1") == 0.0
    assert _val(normalized, "extract_unified_value_f1") == 1.0


def test_optional_terminal_punctuation_normalizer_does_not_drop_internal_punctuation() -> None:
    expected = {"as_of": "1,000 feet"}
    actual = {"as_of": "1000 feet."}
    schema = {"type": "object", "properties": {"as_of": {"type": ["string", "null"]}}}

    metrics = compute_unified_evidence_metrics(
        expected,
        actual,
        [_rule("as_of", "1,000 feet", normalizers=["optional_terminal_punctuation"])],
        [],
        schema,
    )

    assert _val(metrics, "extract_unified_value_f1") == 0.0


def test_optional_terminal_punctuation_normalizer_participates_in_array_alignment() -> None:
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "depth": {"type": ["string", "null"]},
                        "name": {"type": ["string", "null"]},
                    },
                },
            }
        },
    }
    expected = {"rows": [{"depth": "1093' feet", "name": "A"}, {"depth": "1073 feet", "name": "B"}]}
    actual = {"rows": [{"depth": "1073 feet.", "name": "B"}, {"depth": "1093' feet.", "name": "A"}]}
    rules = [
        _rule("rows[0].depth", "1093' feet", normalizers=["optional_terminal_punctuation"]),
        _rule("rows[0].name", "A"),
        _rule("rows[1].depth", "1073 feet", normalizers=["optional_terminal_punctuation"]),
        _rule("rows[1].name", "B"),
    ]

    metrics = compute_unified_evidence_metrics(expected, actual, rules, [], schema)

    assert _val(metrics, "extract_unified_value_f1") == 1.0


# -------------------------------------------------------- truncation / order
def test_truncation_penalized_no_vacuous_null_pass() -> None:
    # 3 GT rows, 2 of which have a null `note`. Prediction returns only 1 row.
    # The dropped rows' null cells must NOT pass: recall ~= 1/3, not inflated.
    expected = {
        "as_of": None,
        "holdings": [
            {"security": "AAA", "coupon": 1.0, "note": None},
            {"security": "BBB", "coupon": 2.0, "note": None},
            {"security": "CCC", "coupon": 3.0, "note": None},
        ],
    }
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": None}]}
    uni = compute_unified_evidence_metrics(expected, actual, _leaf_rules_single(expected), [], _schema())
    recall = _val(uni, "extract_unified_value_recall")
    assert recall is not None and 0.30 <= recall <= 0.40  # ~ 1 of 3 rows, not vacuously high


def test_reordered_rows_pass_without_match_by() -> None:
    expected = {
        "as_of": None,
        "holdings": [{"security": s, "coupon": float(i), "note": None} for i, s in enumerate("ABCDE")],
    }
    actual = {"as_of": None, "holdings": list(reversed(expected["holdings"]))}
    uni = compute_unified_evidence_metrics(expected, actual, _leaf_rules_single(expected), [], _schema())
    assert _val(uni, "extract_unified_value_recall") == 1.0  # Hungarian re-aligns; no match_by rule used


def test_unified_exact_peel_handles_large_shifted_array() -> None:
    rows = [{"id": str(i), "value": f"value-{i}"} for i in range(30_000)]
    expected = {"rows": rows}
    actual = {"rows": [{"id": "extra", "value": "extra"}, *rows]}
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "value": {"type": ["string", "null"]},
                    },
                },
            }
        },
    }

    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)

    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") == 60_000 / 60_002


def test_over_extraction_lowers_precision() -> None:
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": None}]}
    actual = {
        "as_of": None,
        "holdings": [
            {"security": "AAA", "coupon": 1.0, "note": None},
            {"security": "ZZZ", "coupon": 9.0, "note": "junk"},
        ],
    }
    uni = compute_unified_evidence_metrics(expected, actual, _leaf_rules_single(expected), [], _schema())
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") < 1.0  # extra row penalized


def test_bare_object_recurses_to_child_cells() -> None:
    schema = {
        "type": "object",
        "properties": {
            "vendor": {
                "type": "object",
                "properties": {
                    "name": {"type": ["string", "null"]},
                    "city": {"type": ["string", "null"]},
                },
            }
        },
    }
    expected = {"vendor": {"name": "Acme", "city": "Austin"}}
    actual = {"vendor": {"name": "Acme", "city": "Dallas"}}
    rules = [_rule("vendor.name", "Acme"), _rule("vendor.city", "Austin")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    # Two cells, one miss: recall 0.5, precision 0.5 (not one opaque 0).
    assert _val(uni, "extract_unified_value_recall") == 0.5
    assert _val(uni, "extract_unified_value_precision") == 0.5


def test_omitted_object_is_null_children_not_one_miss() -> None:
    schema = {
        "type": "object",
        "properties": {
            "vendor": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": ["string", "null"]},
                            "city": {"type": ["string", "null"]},
                        },
                    },
                    {"type": "null"},
                ]
            }
        },
    }
    expected = {"vendor": {"name": "Acme", "city": "Austin"}}
    actual: dict[str, Any] = {}
    rules = [_rule("vendor.name", "Acme"), _rule("vendor.city", "Austin")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    assert _val(uni, "extract_unified_value_recall") == 0.0
    # No field ``default`` → omit is not an implicit null prediction.
    explicit_nulls = compute_unified_evidence_metrics(
        expected, {"vendor": {"name": None, "city": None}}, rules, [], schema
    )
    omitted_meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_value_recall")
    explicit_meta = next(m.metadata for m in explicit_nulls if m.metric_name == "extract_unified_value_recall")
    assert omitted_meta["expected_cells"] == 2
    assert omitted_meta["predicted_cells"] == 0
    assert explicit_meta["predicted_cells"] == 2


def test_omitted_object_uses_schema_field_defaults() -> None:
    schema = {
        "type": "object",
        "$defs": {
            "Vendor": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "default": "Acme"},
                    "city": {"type": "string", "default": None},
                },
            }
        },
        "properties": {
            "vendor": {"anyOf": [{"$ref": "#/$defs/Vendor"}, {"type": "null"}], "default": None},
        },
    }
    expected = {"vendor": {"name": "Acme", "city": "Austin"}}
    actual: dict[str, Any] = {}
    rules = [_rule("vendor.name", "Acme"), _rule("vendor.city", "Austin")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    # name matches the explicit schema default; city default is null ≠ Austin.
    assert _val(uni, "extract_unified_value_recall") == 0.5
    assert _val(uni, "extract_unified_value_precision") == 0.5
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_value_recall")
    assert meta["expected_cells"] == 2
    assert meta["predicted_cells"] == 2


def test_null_object_matches_omitted_and_explicit_null() -> None:
    schema = {
        "type": "object",
        "properties": {"vendor": {"type": ["object", "null"], "default": None}},
    }
    expected = {"vendor": None}
    rules = [_rule("vendor", None)]
    omitted = compute_unified_evidence_metrics(expected, {}, rules, [], schema)
    explicit = compute_unified_evidence_metrics(expected, {"vendor": None}, rules, [], schema)
    assert _val(omitted, "extract_unified_value_f1") == 1.0
    assert _val(explicit, "extract_unified_value_f1") == 1.0


def test_nested_object_scalar_array_is_one_opaque_cell() -> None:
    # Schema-typed primitive arrays on nested objects are one opaque cell (same
    # as a string field), not a Hungarian table and not a skip. Disagreeing
    # lists are 0/0; matching lists are 1/1. Per-element scoring of ["a","b"] vs
    # ["a","c"] would be 0.5, so these bounds also pin "one cell".
    schema = {
        "type": "object",
        "properties": {
            "vendor": {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": ["string", "null"]},
                    }
                },
            }
        },
    }
    expected = {"vendor": {"tags": ["a", "b"]}}
    rules = [_rule("vendor.tags", ["a", "b"])]
    miss = compute_unified_evidence_metrics(expected, {"vendor": {"tags": ["a", "c"]}}, rules, [], schema)
    hit = compute_unified_evidence_metrics(expected, expected, rules, [], schema)
    assert _val(miss, "extract_unified_value_recall") == 0.0
    assert _val(miss, "extract_unified_value_precision") == 0.0
    assert _val(hit, "extract_unified_value_recall") == 1.0
    assert _val(hit, "extract_unified_value_precision") == 1.0


def test_object_inside_array_row_recurses_to_child_cells() -> None:
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "addr": {
                            "type": "object",
                            "properties": {
                                "city": {"type": ["string", "null"]},
                                "zip": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {"rows": [{"id": "1", "addr": {"city": "A", "zip": "1"}}]}
    actual = {"rows": [{"id": "1", "addr": {"city": "A", "zip": "2"}}]}
    rules = [
        _rule("rows[0].id", "1"),
        _rule("rows[0].addr.city", "A"),
        _rule("rows[0].addr.zip", "1"),
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=schema)
    # id + city match, zip misses: 2/3. array_record still treats addr as one cell (1/2).
    assert _val(uni, "extract_unified_value_recall") == 2 / 3
    assert _val(uni, "extract_unified_value_precision") == 2 / 3
    assert _val(arr, "array_record_recall") == 0.5
    assert _val(uni, "extract_unified_value_recall") > _val(arr, "array_record_recall")


# ----------------------------------------------------- nested object arrays
def test_object_array_subfield_gets_per_child_credit() -> None:
    # `tags` is a list of objects. array_record scores it as one
    # opaque cell (whole list mismatches -> 1 of 2 subfields correct -> 0.5);
    # the unified metric recurses, so only tags[1].name is wrong -> 4 of 5
    # cells -> 0.8. This is the depth array_record cannot give.
    schema = {
        "type": "object",
        "properties": {
            "holdings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "security": {"type": ["string", "null"]},
                        "tags": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": ["string", "null"]},
                                    "kind": {"type": ["string", "null"]},
                                },
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {"holdings": [{"security": "AAA", "tags": [{"name": "x", "kind": "a"}, {"name": "y", "kind": "b"}]}]}
    actual = {"holdings": [{"security": "AAA", "tags": [{"name": "x", "kind": "a"}, {"name": "WRONG", "kind": "b"}]}]}
    rules = [
        _rule("holdings[0].security", "AAA"),
        _rule("holdings[0].tags[0].name", "x"),
        _rule("holdings[0].tags[0].kind", "a"),
        _rule("holdings[0].tags[1].name", "y"),
        _rule("holdings[0].tags[1].kind", "b"),
    ]
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=schema)
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    assert _val(arr, "array_record_recall") == 0.5  # tags is one opaque cell that mismatches
    assert _val(uni, "extract_unified_value_recall") == 0.8  # recursed: only tags[1].name wrong
    assert _val(uni, "extract_unified_value_recall") > _val(arr, "array_record_recall")


def test_empty_gt_object_array_expands_predicted_children() -> None:
    """Empty (or null) gold object-array still expands invented predicted rows.

    Schema says ``equipment_adjustments`` is an array of objects. Gold is ``[]``;
    the prediction invents two rows / four child values. Those must be four
    precision misses, not one opaque cell.
    """
    schema = {
        "type": "object",
        "properties": {
            "vehicles": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "year": {"type": ["string", "null"]},
                        "equipment_adjustments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": ["string", "null"]},
                                    "amount": {"type": ["number", "null"]},
                                },
                            },
                        },
                    },
                },
            }
        },
    }
    expected_empty = {"vehicles": [{"year": "2020", "equipment_adjustments": []}]}
    expected_null = {"vehicles": [{"year": "2020", "equipment_adjustments": None}]}
    actual = {
        "vehicles": [
            {
                "year": "2020",
                "equipment_adjustments": [
                    {"name": "A", "amount": 1},
                    {"name": "B", "amount": 2},
                ],
            }
        ]
    }
    for expected in (expected_empty, expected_null):
        uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
        assert _val(uni, "extract_unified_value_recall") == 1.0
        assert _val(uni, "extract_unified_value_precision") == 0.2


def test_gold_list_does_not_make_a_string_field_an_array() -> None:
    """Eval shape comes from schema, not the gold value's Python type."""
    schema = {"type": "object", "properties": {"note": {"type": ["string", "null"]}}}
    expected = {"note": [{"text": "a"}, {"text": "b"}]}
    actual = {"note": [{"text": "a"}, {"text": "b"}]}
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    # One opaque string-field cell (the lists compare equal), not 2 Hungarian rows.
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") == 1.0


def test_gold_dict_does_not_make_a_string_field_an_object() -> None:
    schema = {"type": "object", "properties": {"note": {"type": ["string", "null"]}}}
    expected = {"note": {"text": "a"}}
    actual = {"note": {"text": "b"}}
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    # One opaque miss, not a child-cell recurse into ``text``.
    assert _val(uni, "extract_unified_value_recall") == 0.0
    assert _val(uni, "extract_unified_value_precision") == 0.0


def test_object_wrapping_array_of_records_with_nested_object_arrays() -> None:
    """Root object → child object → array of records → nested object-array.

    Inner service rows are reordered; Hungarian at that depth still pairs them.
    One paid miss: 6 leaves, 5 correct.
    """
    schema = {
        "type": "object",
        "properties": {
            "packet": {
                "type": "object",
                "properties": {
                    "title": {"type": ["string", "null"]},
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim_id": {"type": ["string", "null"]},
                                "services": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "code": {"type": ["string", "null"]},
                                            "paid": {"type": ["number", "null"]},
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "packet": {
            "title": "EOB",
            "claims": [
                {
                    "claim_id": "C1",
                    "services": [{"code": "A", "paid": 1.0}, {"code": "B", "paid": 2.0}],
                }
            ],
        }
    }
    actual = {
        "packet": {
            "title": "EOB",
            "claims": [
                {
                    "claim_id": "C1",
                    "services": [{"code": "B", "paid": 2.0}, {"code": "A", "paid": 9.0}],
                }
            ],
        }
    }
    rules = [
        _rule("packet.title", "EOB"),
        _rule("packet.claims[0].claim_id", "C1"),
        _rule("packet.claims[0].services[0].code", "A"),
        _rule("packet.claims[0].services[0].paid", 1.0),
        _rule("packet.claims[0].services[1].code", "B"),
        _rule("packet.claims[0].services[1].paid", 2.0),
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=schema)
    assert _val(uni, "extract_unified_value_recall") == 5 / 6
    assert _val(uni, "extract_unified_value_precision") == 5 / 6
    # No top-level array, so array_record does not emit. Unified still walks the
    # nested claims/services arrays.
    assert arr == []


def test_array_records_with_nested_object_and_nested_object_array() -> None:
    """Array of records whose columns mix a nested object and a nested object-array."""
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "addr": {
                            "type": "object",
                            "properties": {
                                "city": {"type": ["string", "null"]},
                                "geo": {
                                    "type": "object",
                                    "properties": {
                                        "lat": {"type": ["string", "null"]},
                                        "lon": {"type": ["string", "null"]},
                                    },
                                },
                            },
                        },
                        "tags": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"name": {"type": ["string", "null"]}},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "rows": [
            {
                "id": "1",
                "addr": {"city": "A", "geo": {"lat": "1", "lon": "2"}},
                "tags": [{"name": "x"}, {"name": "y"}],
            }
        ]
    }
    actual = {
        "rows": [
            {
                "id": "1",
                "addr": {"city": "A", "geo": {"lat": "1", "lon": "WRONG"}},
                "tags": [{"name": "y"}, {"name": "x"}],
            }
        ]
    }
    rules = [
        _rule("rows[0].id", "1"),
        _rule("rows[0].addr.city", "A"),
        _rule("rows[0].addr.geo.lat", "1"),
        _rule("rows[0].addr.geo.lon", "2"),
        _rule("rows[0].tags[0].name", "x"),
        _rule("rows[0].tags[1].name", "y"),
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=schema)
    # id, city, lat match; lon misses; tags Hungarian-match both names.
    assert _val(uni, "extract_unified_value_recall") == 5 / 6
    assert _val(uni, "extract_unified_value_precision") == 5 / 6
    # array_record: id matches; addr and tags are opaque mismatches → 1/3.
    assert _val(arr, "array_record_recall") == 1 / 3
    assert _val(uni, "extract_unified_value_recall") > _val(arr, "array_record_recall")


def test_hungarian_pairs_rows_by_nested_object_children() -> None:
    """Same opaque scalars, nested objects that only partially overlap.

    Whole-dict pairing cost is 1 for every gold/pred pair (no issuer dict is
    identical), so Hungarian can follow list order and score children under the
    wrong partner: 2 scalar hits, 0 nested hits → 2/6. Child-level cost prefers
    the crossed pairing (each row matches city, misses zip) → 4/6.
    """
    schema = {
        "type": "object",
        "properties": {
            "holdings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": ["string", "null"]},
                        "issuer": {
                            "type": "object",
                            "properties": {
                                "city": {"type": ["string", "null"]},
                                "zip": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "holdings": [
            {"class": "equity", "issuer": {"city": "NYC", "zip": "10001"}},
            {"class": "equity", "issuer": {"city": "SF", "zip": "94105"}},
        ]
    }
    actual = {
        "holdings": [
            {"class": "equity", "issuer": {"city": "SF", "zip": "00000"}},
            {"class": "equity", "issuer": {"city": "NYC", "zip": "00000"}},
        ]
    }
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_recall") == 4 / 6
    assert _val(uni, "extract_unified_value_precision") == 4 / 6
    arr = ArrayRecordMatchMetric().compute(expected=expected, actual=actual, data_schema=schema)
    # array_record still treats issuer as one opaque cell: list-order pairing,
    # class matches, issuer dicts all miss → 2/4.
    assert _val(arr, "array_record_recall") == 2 / 4


def test_hungarian_pairing_fills_omitted_nested_defaults() -> None:
    """Pairing must read omitted nested keys as schema defaults, not ``None``.

    Gold row 0 omits ``city`` (default Austin); gold row 1 sets ``city`` to
    explicit null. Pred list-order swaps those two issuer objects. A ``.get``
    walk sees ``None`` on every city cell, so Hungarian keeps list order and
    scores Austin vs null on both pairs (2/4). Lookup pairing crosses the
    rows: omit matches omit, null matches null (4/4).
    """
    schema = {
        "type": "object",
        "properties": {
            "holdings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": ["string", "null"]},
                        "issuer": {
                            "type": "object",
                            "properties": {
                                "city": {"type": ["string", "null"], "default": "Austin"},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "holdings": [
            {"class": "equity", "issuer": {}},
            {"class": "equity", "issuer": {"city": None}},
        ]
    }
    actual = {
        "holdings": [
            {"class": "equity", "issuer": {"city": None}},
            {"class": "equity", "issuer": {}},
        ]
    }
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") == 1.0


def test_hungarian_pairs_zero_and_null_as_distinct_cells() -> None:
    """Reversed rows that differ only by 0 vs null pair on those values.

    List-order pairing misses both numeric cells (2/4). Crossing matches 0 to 0
    and null to null (4/4).
    """
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "k": {"type": ["string", "null"]},
                        "n": {"type": ["number", "null"]},
                    },
                },
            }
        },
    }
    expected = {"rows": [{"k": "a", "n": 0}, {"k": "a", "n": None}]}
    actual = {"rows": [{"k": "a", "n": None}, {"k": "a", "n": 0}]}
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_f1") == 1.0


def test_hungarian_pairs_omitted_nested_key_as_distinct_from_null() -> None:
    """Same class, nested objects that differ in which child is explicit null.

    Crossing: null matches null, absent matches absent. List order treats each
    explicit null as a one-sided miss against the other child's omit.
    """
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "cls": {"type": ["string", "null"]},
                        "obj": {
                            "type": "object",
                            "properties": {
                                "a": {"type": ["string", "null"]},
                                "b": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "rows": [
            {"cls": "x", "obj": {"a": None}},
            {"cls": "x", "obj": {"b": None}},
        ]
    }
    actual = {
        "rows": [
            {"cls": "x", "obj": {"b": None}},
            {"cls": "x", "obj": {"a": None}},
        ]
    }
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_f1") == 1.0


def test_hungarian_pairs_omitted_default_with_explicit_default_on_array_columns() -> None:
    """Omit with ``default: 0`` pairs with an explicit 0 on a reversed row."""
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "k": {"type": ["string", "null"]},
                        "n": {"type": ["number", "null"], "default": 0},
                    },
                },
            }
        },
    }
    expected = {"rows": [{"k": "x"}, {"k": "x", "n": 1}]}
    actual = {"rows": [{"k": "x", "n": 1}, {"k": "x", "n": 0}]}
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_f1") == 1.0


def test_pairing_walks_schema_keys_that_contain_dots() -> None:
    """A key named ``a.b`` is one field, not a nested ``a`` then ``b``.

    Same opaque scalar, nested objects that only overlap on that dotted key.
    Splitting the path on ``.`` would read missing children and list-order pair
    (2/6). Segment walks pair on ``a.b`` (4/6).
    """
    schema = {
        "type": "object",
        "properties": {
            "holdings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": ["string", "null"]},
                        "issuer": {
                            "type": "object",
                            "properties": {
                                "a.b": {"type": ["string", "null"]},
                                "zip": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "holdings": [
            {"class": "equity", "issuer": {"a.b": "NYC", "zip": "10001"}},
            {"class": "equity", "issuer": {"a.b": "SF", "zip": "94105"}},
        ]
    }
    actual = {
        "holdings": [
            {"class": "equity", "issuer": {"a.b": "SF", "zip": "00000"}},
            {"class": "equity", "issuer": {"a.b": "NYC", "zip": "00000"}},
        ]
    }
    uni = compute_unified_evidence_metrics(expected, actual, [], [], schema)
    assert _val(uni, "extract_unified_value_recall") == 4 / 6
    assert _val(uni, "extract_unified_value_precision") == 4 / 6


def test_nested_object_array_alts_participate_in_parent_pairing() -> None:
    """Alts on nested object-array leaves must affect parent Hungarian cost.

    Parent scalars tie. Without alts, list-order nested cost is worse than the
    crossed pairing, so the solver swaps and gold[1] misses applez (3/4). With
    alts in the nested cost, list order is free and both names match (4/4).
    """
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "cls": {"type": ["string", "null"]},
                        "loc": {
                            "type": "object",
                            "properties": {
                                "aliases": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {"name": {"type": ["string", "null"]}},
                                    },
                                }
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {
        "rows": [
            {"cls": "x", "loc": {"aliases": [{"name": "apple"}]}},
            {"cls": "x", "loc": {"aliases": [{"name": "apples"}]}},
        ]
    }
    actual = {
        "rows": [
            {"cls": "x", "loc": {"aliases": [{"name": "applez"}]}},
            {"cls": "x", "loc": {"aliases": [{"name": "apple"}]}},
        ]
    }
    rules = [
        _rule("rows[0].cls", "x"),
        _rule("rows[0].loc.aliases[0].name", "apple", "applez"),
        _rule("rows[1].cls", "x"),
        _rule("rows[1].loc.aliases[0].name", "apples", "apple"),
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") == 1.0


# ------------------------------------------------------------- grounding
def _bbox_rules(expected: dict[str, Any], page: int, bbox: list[float]) -> list[ExtractFieldTestRule]:
    rules = [_rule("as_of", expected.get("as_of"))]
    for i, row in enumerate(expected["holdings"]):
        for key in ("security", "coupon", "note"):
            rules.append(_rule(f"holdings[{i}].{key}", row.get(key), page=page, bbox=bbox))
    return rules


def test_grounded_requires_matching_bbox() -> None:
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    gt_box = [0.1, 0.1, 0.2, 0.05]
    rules = _bbox_rules(expected, page=1, bbox=gt_box)
    # Citation on the right page/box -> grounded passes.
    good_cit = [{"field_path": f"holdings[0].{k}", "page": 1, "bbox": gt_box} for k in ("security", "coupon", "note")]
    uni_good = compute_unified_evidence_metrics(expected, actual, rules, good_cit, _schema())
    assert _val(uni_good, "extract_unified_grounded_recall") == 1.0
    # Citation on the wrong page -> value still right, grounded fails.
    bad_cit = [{"field_path": f"holdings[0].{k}", "page": 2, "bbox": gt_box} for k in ("security", "coupon", "note")]
    uni_bad = compute_unified_evidence_metrics(expected, actual, rules, bad_cit, _schema())
    assert _val(uni_bad, "extract_unified_value_recall") == 1.0
    assert _val(uni_bad, "extract_unified_grounded_recall") == 0.0


def test_indexers_emit_validated_xywh_tuples() -> None:
    box = [0.1, 0.2, 0.3, 0.4, 99.0]
    rules = [_rule("as_of", "x", page=1, bbox=box)]
    _, ev_boxes, _, *_ = build_rule_indexes(rules)
    pred_boxes, _ = index_citations([{"field_path": "as_of", "page": 1, "bbox": box}])
    assert ev_boxes["as_of"] == [(1, (0.1, 0.2, 0.3, 0.4))]
    assert pred_boxes["as_of"] == [(1, (0.1, 0.2, 0.3, 0.4))]


def test_iou_xywh_clamps_identical_non_dyadic_boxes_to_one() -> None:
    box = (0.1, 0.2, 0.3, 0.4)
    assert iou_xywh(box, box) == 1.0
    assert iou_xywh(box, (0.9, 0.9, 0.05, 0.05)) == 0.0


def test_iou_xywh_identical_malformed_boxes_are_not_perfect_hits() -> None:
    nan = float("nan")
    inf = float("inf")
    assert iou_xywh((nan, nan, nan, nan), (nan, nan, nan, nan)) == 0.0
    assert iou_xywh((0.0, 0.0, inf, inf), (0.0, 0.0, inf, inf)) == 0.0
    assert iou_xywh((0.1, 0.2, 0.0, 0.4), (0.1, 0.2, 0.0, 0.4)) == 0.0
    assert iou_xywh((0.1, 0.2, 0.3, 0.0), (0.1, 0.2, 0.3, 0.0)) == 0.0


def test_indexers_drop_non_finite_or_non_positive_bboxes() -> None:
    nan = float("nan")
    inf = float("inf")
    rules = [
        _rule("as_of", "x", page=1, bbox=[0.1, 0.2, nan, 0.4]),
        _rule("holdings[0].security", "AAA", page=1, bbox=[0.1, 0.2, inf, 0.4]),
        _rule("holdings[0].coupon", 1.0, page=1, bbox=[0.1, 0.2, 0.0, 0.4]),
        _rule("holdings[0].note", "n", page=1, bbox=[0.1, 0.2, 0.3, -0.1]),
    ]
    _, ev_boxes, _, *_ = build_rule_indexes(rules)
    pred_boxes, _ = index_citations(
        [
            {"field_path": "as_of", "page": 1, "bbox": [0.1, 0.2, nan, 0.4]},
            {"field_path": "holdings[0].security", "page": 1, "bbox": [0.1, 0.2, inf, 0.4]},
            {"field_path": "holdings[0].coupon", "page": 1, "bbox": [0.1, 0.2, 0.0, 0.4]},
            {"field_path": "holdings[0].note", "page": 1, "bbox": [0.1, 0.2, 0.3, -0.1]},
        ]
    )
    assert ev_boxes == {}
    assert pred_boxes == {}


def test_no_citations_yields_zero_grounded() -> None:
    # GT carries bboxes (grounding IS applicable) but the prediction emits no
    # citation: a real grounding miss -> grounded F1 is emitted as 0.0.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _bbox_rules(expected, page=1, bbox=[0.1, 0.1, 0.2, 0.05])
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], _schema())
    assert _val(uni, "extract_unified_value_f1") == 1.0
    assert _val(uni, "extract_unified_grounded_f1") == 0.0


def test_no_gt_bbox_omits_grounded_metrics() -> None:
    # When the ground truth carries NO evidence bbox, grounding is undefined:
    # the *_grounded_* metrics are omitted entirely (so the runner excludes the
    # document from the grounded average) even if the prediction emits boxes.
    # The *_value_* metrics are unaffected. This is the fix for a dataset whose
    # GT lacks bboxes scoring a misleading ~0 grounded F1 instead of being
    # excluded.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _leaf_rules_single(expected)  # no bbox on any GT evidence
    cits = [
        {"field_path": f"holdings[0].{k}", "page": 1, "bbox": [0.1, 0.1, 0.2, 0.05]}
        for k in ("security", "coupon", "note")
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(uni, "extract_unified_value_f1") == 1.0
    assert _val(uni, "extract_unified_grounded_f1") is None
    assert _val(uni, "extract_unified_grounded_precision") is None
    assert _val(uni, "extract_unified_grounded_recall") is None


def test_sparse_gt_bbox_does_not_punish_unannotated_claims() -> None:
    # Sparsely annotated GT: only ONE cell carries an evidence bbox while the
    # rest are value-only (the sec_13f shape: one cover field annotated, 30k
    # value-only cells). A pipeline that cites EVERY cell must not have its
    # grounded precision divided by all those ungradeable claims -- only the
    # claim on the bbox-bearing cell is gradeable. Correct grounding there
    # means grounded P/R/F1 == 1.0.
    expected = {"as_of": "2024-01-01", "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": "2024-01-01", "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    gt_box = [0.1, 0.1, 0.2, 0.05]
    rules = _leaf_rules_single(expected)  # value-only everywhere...
    rules.append(_rule("as_of", "2024-01-01", page=1, bbox=gt_box))  # ...except the one cover scalar
    cits = [{"field_path": "as_of", "page": 1, "bbox": gt_box}] + [
        {"field_path": f"holdings[0].{k}", "page": 1, "bbox": [0.5, 0.5, 0.1, 0.05]}
        for k in ("security", "coupon", "note")
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(uni, "extract_unified_grounded_recall") == 1.0
    assert _val(uni, "extract_unified_grounded_precision") == 1.0  # 3 unannotated claims excluded, not counted wrong
    assert _val(uni, "extract_unified_grounded_f1") == 1.0
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_grounded_f1")
    assert meta["grounded_expected_cells"] == 1
    assert meta["grounded_pred_claims"] == 1


def test_extra_predicted_rows_claims_stay_out_of_grounded_precision() -> None:
    # An extra predicted row has no GT counterpart, so its citation bboxes are
    # ungradeable: they must not enter the grounded precision denominator (they
    # still hurt VALUE precision as always).
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {
        "as_of": None,
        "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}, {"security": "ZZZ", "coupon": 9.0, "note": "z"}],
    }
    gt_box = [0.1, 0.1, 0.2, 0.05]
    rules = _bbox_rules(expected, page=1, bbox=gt_box)
    cits = [{"field_path": f"holdings[{j}].{k}", "page": 1, "bbox": gt_box} for j in (0, 1) for k in ("security",)]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_grounded_f1")
    assert meta["grounded_pred_claims"] == 1  # only the claim aligned to GT row 0's bbox-bearing cell
    assert _val(uni, "extract_unified_grounded_precision") == 1.0
    assert _val(uni, "extract_unified_value_precision") < 1.0  # the extra row still costs value precision


# --------------------------------------------------------------- page grounding
def _page_rules(expected: dict[str, Any], page: int) -> list[ExtractFieldTestRule]:
    """One rule per leaf carrying a page but NO bbox (page-only grounding)."""
    rules = [_rule("as_of", expected.get("as_of"))]
    for i, row in enumerate(expected["holdings"]):
        for key in ("security", "coupon", "note"):
            rules.append(_rule(f"holdings[{i}].{key}", row.get(key), page=page))
    return rules


def test_page_correct_but_bbox_wrong_nests_between_value_and_grounded() -> None:
    # The core of the page family: a citation on the RIGHT page but with a
    # non-overlapping bbox is value-correct and page-correct, yet bbox-wrong.
    # So value_f1 == page_f1 == 1.0 while grounded_f1 == 0.0, and the three
    # nest: value_f1 >= page_f1 >= grounded_f1.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _bbox_rules(expected, page=1, bbox=[0.1, 0.1, 0.2, 0.05])
    cits = [
        {"field_path": f"holdings[0].{k}", "page": 1, "bbox": [0.8, 0.8, 0.1, 0.05]}  # right page, disjoint box
        for k in ("security", "coupon", "note")
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    vf1 = _val(uni, "extract_unified_value_f1")
    pf1 = _val(uni, "extract_unified_page_f1")
    gf1 = _val(uni, "extract_unified_grounded_f1")
    assert vf1 == 1.0
    assert pf1 == 1.0
    assert gf1 == 0.0
    assert vf1 >= pf1 >= gf1


def test_page_only_gt_emits_page_metrics_but_omits_grounded() -> None:
    # GT evidence carries a page but no bbox: the page family is defined (and
    # passes) while the bbox/grounded family is undefined and omitted -- page is
    # the coarser, more widely-applicable signal.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _page_rules(expected, page=3)
    cits = [{"field_path": f"holdings[0].{k}", "page": 3} for k in ("security", "coupon", "note")]  # page-only cites
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(uni, "extract_unified_page_recall") == 1.0
    assert _val(uni, "extract_unified_page_precision") == 1.0
    assert _val(uni, "extract_unified_page_f1") == 1.0
    assert _val(uni, "extract_unified_grounded_f1") is None  # no GT bbox -> grounded undefined
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_page_f1")
    assert meta["page_expected_cells"] == 3
    assert meta["page_pred_claims"] == 3


def test_wrong_page_fails_page_metric() -> None:
    # Value right, but the citation names a page the GT evidence never claims:
    # page_recall drops to 0 while value_recall stays 1.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _page_rules(expected, page=1)
    cits = [{"field_path": f"holdings[0].{k}", "page": 7} for k in ("security", "coupon", "note")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_page_recall") == 0.0


def test_no_gt_page_omits_page_metrics() -> None:
    # When the GT carries NO page anywhere, page grounding is undefined: the
    # *_page_* metrics are omitted (excluded from the dataset average), mirroring
    # how *_grounded_* is omitted when the GT carries no bbox.
    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    actual = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    rules = _leaf_rules_single(expected)  # no page, no bbox on any GT evidence
    cits = [{"field_path": f"holdings[0].{k}", "page": 1} for k in ("security", "coupon", "note")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(uni, "extract_unified_value_f1") == 1.0
    assert _val(uni, "extract_unified_page_f1") is None
    assert _val(uni, "extract_unified_page_precision") is None
    assert _val(uni, "extract_unified_page_recall") is None


def test_nested_grounding_survives_outer_array_reorder() -> None:
    # Regression for the gt/pred path bug: when the outer object-array is
    # reordered, nested object-array citations must be looked up at the *matched
    # predicted* index, not the GT index. With correct citations on the actual
    # prediction paths, grounded recall must stay 1.0.
    schema = {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "aliases": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"name": {"type": ["string", "null"]}}},
                        },
                    },
                },
            }
        },
    }
    box_a = [0.1, 0.1, 0.2, 0.05]
    box_b = [0.5, 0.5, 0.2, 0.05]
    expected = {
        "entities": [
            {"id": "E1", "aliases": [{"name": "alpha"}]},
            {"id": "E2", "aliases": [{"name": "beta"}]},
        ]
    }
    actual = {"entities": list(reversed(expected["entities"]))}  # E2 first, E1 second
    rules = [
        ExtractFieldTestRule(field_path="entities[0].id", evidence=[FieldEvidence(value="E1", page=1, bbox=box_a)]),
        ExtractFieldTestRule(
            field_path="entities[0].aliases[0].name", evidence=[FieldEvidence(value="alpha", page=1, bbox=box_a)]
        ),
        ExtractFieldTestRule(field_path="entities[1].id", evidence=[FieldEvidence(value="E2", page=1, bbox=box_b)]),
        ExtractFieldTestRule(
            field_path="entities[1].aliases[0].name", evidence=[FieldEvidence(value="beta", page=1, bbox=box_b)]
        ),
    ]
    # Citations sit at the PREDICTED paths: entities[0]=E2 -> box_b, entities[1]=E1 -> box_a.
    cits = [
        {"field_path": "entities[0].id", "page": 1, "bbox": box_b},
        {"field_path": "entities[0].aliases[0].name", "page": 1, "bbox": box_b},
        {"field_path": "entities[1].id", "page": 1, "bbox": box_a},
        {"field_path": "entities[1].aliases[0].name", "page": 1, "bbox": box_a},
    ]
    uni = compute_unified_evidence_metrics(expected, actual, rules, cits, schema)
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_grounded_recall") == 1.0  # would be 0.5 with the gt/pred path bug


# --------------------------------------------------------------- degenerate
def test_non_dict_inputs_return_empty() -> None:
    assert compute_unified_evidence_metrics(["a"], {"x": 1}, [], [], {}) == []
    assert compute_unified_evidence_metrics({"x": 1}, "nope", [], [], {}) == []


# ------------------------------------------------------- evaluator wiring
def test_extract_evaluator_emits_unified_metrics() -> None:
    """End-to-end: the metric flows through ExtractEvaluator and matches array_record."""
    from datetime import datetime
    from pathlib import Path

    from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
    from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
    from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult
    from extract_bench.schemas.product import ProductType
    from extract_bench.test_cases.schema import ExtractTestCase

    expected = {"as_of": None, "holdings": [{"security": "AAA", "coupon": 1.0, "note": "n"}]}
    box = [0.1, 0.1, 0.2, 0.05]
    test_case = ExtractTestCase(
        test_id="longarray/example",
        group="longarray",
        file_path=Path("example.pdf"),
        data_schema=_schema(),
        expected_output=expected,
        test_rules=[r.model_dump() for r in _bbox_rules(expected, page=1, bbox=box)],
    )
    inference_result = InferenceResult(
        request=InferenceRequest(example_id="ex", source_file_path="example.pdf", product_type=ProductType.EXTRACT),
        pipeline_name="candidate",
        product_type=ProductType.EXTRACT,
        raw_output={},
        output=ExtractOutput(
            example_id="ex",
            pipeline_name="candidate",
            extracted_data=expected,
            field_citations=[
                FieldCitation(field_path=f"holdings[0].{k}", page=1, bbox=box) for k in ("security", "coupon", "note")
            ],
        ),
        started_at=datetime.now(),
        completed_at=datetime.now(),
        latency_in_ms=1,
    )
    metrics = {
        m.metric_name: m.value
        for m in ExtractEvaluator(auxiliary_metrics=True).evaluate(inference_result, test_case).metrics
    }
    assert metrics["extract_unified_value_f1"] == metrics["array_record_f1"] == 1.0
    assert metrics["extract_unified_grounded_recall"] == 1.0  # citations match the evidence boxes


# ----------------------------------------- exact-row peel is pairing-safe only
# The exact-row peel preserves array_record's value score (pairing-independent:
# correct == n_pairs*k - total_cost). But the unified score is *pairing-sensitive*
# whenever it recurses into nested object arrays or scores per-cell grounding, since
# both key off the matched predicted index. There the peel could select a
# different (equal-cost) pairing than the full assignment and shift grounded /
# nested true positives, so it must fall back to full assignment.
_FLAT_PEEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["string", "null"]},
                    "value": {"type": ["string", "null"]},
                },
            },
        }
    },
}
_NESTED_PEEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": ["string", "null"]},
                    "kids": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"v": {"type": ["string", "null"]}}},
                    },
                },
            },
        }
    },
}


def _spy_on_peel(monkeypatch: Any) -> list[list[Any]]:
    """Record the cost-subfields each exact-row peel call aligned on."""
    calls: list[list[Any]] = []
    original = unified_evidence_metric.peel_exact_row_matches

    def _spy(
        act_rows: Any,
        exp_rows: Any,
        *,
        subfields: Any,
        fuzzy_field_thresholds: Any,
    ) -> Any:
        calls.append(list(subfields))
        return original(
            act_rows,
            exp_rows,
            subfields=subfields,
            fuzzy_field_thresholds=fuzzy_field_thresholds,
        )

    monkeypatch.setattr(unified_evidence_metric, "peel_exact_row_matches", _spy)
    return calls


def test_exact_peel_used_for_flat_ungrounded_arrays(monkeypatch: Any) -> None:
    calls = _spy_on_peel(monkeypatch)
    rows = [{"id": "1", "value": "a"}, {"id": "2", "value": "b"}]
    compute_unified_evidence_metrics({"rows": rows}, {"rows": rows}, [], [], _FLAT_PEEL_SCHEMA)
    assert [("id",), ("value",)] in calls, "flat un-grounded arrays take the exact-row peel"


def test_exact_peel_skipped_for_object_array_subfields(monkeypatch: Any) -> None:
    calls = _spy_on_peel(monkeypatch)
    rows = [{"id": "A", "kids": [{"v": "x"}]}, {"id": "B", "kids": [{"v": "y"}]}]
    compute_unified_evidence_metrics({"rows": rows}, {"rows": rows}, [], [], _NESTED_PEEL_SCHEMA)
    # The outer array (identity cell "id") has a nested object array, so its
    # alignment uses full assignment -- the peel does not see [("id",)].
    assert [("id",)] not in calls, "outer array with object-array subfields uses full assignment"
    # The inner flat "kids" arrays are opaque-cell-only, so they peel.
    assert [("v",)] in calls, "flat inner sub-arrays take the exact-row peel"


def test_exact_peel_skipped_when_cell_grounding_present(monkeypatch: Any) -> None:
    calls = _spy_on_peel(monkeypatch)
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "properties": {"id": {"type": ["string", "null"]}}},
            }
        },
    }
    rows = [{"id": "A"}, {"id": "B"}]
    box = [0.0, 0.0, 10.0, 10.0]
    rules = [
        _rule("rows[0].id", "A", page=1, bbox=box),
        _rule("rows[1].id", "B", page=1, bbox=box),
    ]
    citations = [
        {"field_path": "rows[0].id", "page": 1, "bbox": box},
        {"field_path": "rows[1].id", "page": 1, "bbox": box},
    ]
    compute_unified_evidence_metrics({"rows": rows}, {"rows": rows}, rules, citations, schema)
    assert calls == [], "per-cell grounding makes scoring pairing-sensitive; must use full assignment"


def test_undeclared_deep_child_field_does_not_prevent_matching() -> None:
    extra: Any = None
    for _ in range(sys.getrecursionlimit() // 2):
        extra = [extra]
    gold = {"rows": [{"kids": [{"v": "a"}]}, {"kids": [{"v": "b"}]}]}
    pred = {"rows": [{"kids": [{"v": "b", "extra": extra}]}, {"kids": [{"v": "a"}]}]}
    metrics = compute_unified_evidence_metrics(gold, pred, [], [], _NESTED_PEEL_SCHEMA)
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_repeated_child_arrays_keep_parent_positions_and_typed_values() -> None:
    """Two matching children outweigh one matching parent ID, even though False == 0 in Python."""
    flags = [{"v": False}, {"v": False}]
    zeros = [{"v": 0}, {"v": 0}]
    gold = {"rows": [{"id": "A", "kids": zeros}, {"id": "B", "kids": flags}, {"id": "C", "kids": flags}]}
    pred = {"rows": [{"id": "A", "kids": flags}, {"id": "B", "kids": zeros}, {"id": "C", "kids": flags}]}
    metrics = compute_unified_evidence_metrics(gold, pred, [], [], _NESTED_PEEL_SCHEMA)
    # Swapping A and B matches all six children and C's ID. Pairing on IDs alone matches only five fields.
    assert _val(metrics, "extract_unified_value_f1") == 7 / 9


def test_unmatched_child_penalty_counts_populated_leaves() -> None:
    schema = deepcopy(_NESTED_PEEL_SCHEMA)
    fields = schema["properties"]["rows"]["items"]["properties"]["kids"]["items"]["properties"]
    fields.update({"a": {"type": "string"}, "b": {"type": "string"}})
    short = [{"v": "x"}]
    long = [{"v": "x"}, {"v": "y", "a": "z", "b": "w"}]
    gold = {"rows": [{"id": "A", "kids": short}, {"id": "B", "kids": long}]}
    pred = {"rows": [{"id": "A", "kids": long}, {"id": "B", "kids": short}]}
    metrics = compute_unified_evidence_metrics(gold, pred, [], [], schema)
    # Pairing by ID matches four fields. Swapping the parents matches all five child values.
    assert _val(metrics, "extract_unified_value_f1") == 5 / 7


def test_object_array_full_assignment_scores_perfect_match() -> None:
    # Sanity: the full-assignment fallback still scores a perfect nested match.
    rows = [{"id": "A", "kids": [{"v": "x"}]}, {"id": "B", "kids": [{"v": "y"}]}]
    uni = compute_unified_evidence_metrics({"rows": rows}, {"rows": rows}, [], [], _NESTED_PEEL_SCHEMA)
    assert _val(uni, "extract_unified_value_recall") == 1.0
    assert _val(uni, "extract_unified_value_precision") == 1.0


def _scalar_schema(field: str, typ: str = "string") -> dict[str, Any]:
    return {"type": "object", "properties": {field: {"type": [typ, "null"]}}}


def test_null_equals_false_normalizer_accepts_blank_checkbox_both_ways() -> None:
    schema = {
        "type": "object",
        "properties": {"swr37_bw_hearing": {"type": ["boolean", "null"], "default": None}},
    }

    # GT False, model omitted the field entirely.
    omitted = compute_unified_evidence_metrics(
        {"swr37_bw_hearing": False},
        {},
        [_rule("swr37_bw_hearing", False, normalizers=["null_equals_false"])],
        [],
        schema,
    )
    # GT null, model asserted False.
    asserted = compute_unified_evidence_metrics(
        {"swr37_bw_hearing": None},
        {"swr37_bw_hearing": False},
        [_rule("swr37_bw_hearing", None, normalizers=["null_equals_false"])],
        [],
        schema,
    )
    strict = compute_unified_evidence_metrics(
        {"swr37_bw_hearing": False},
        {},
        [_rule("swr37_bw_hearing", False)],
        [],
        schema,
    )

    assert _val(omitted, "extract_unified_value_f1") == 1.0
    assert _val(asserted, "extract_unified_value_f1") == 1.0
    assert _val(strict, "extract_unified_value_f1") == 0.0


def test_null_equals_false_normalizer_rejects_true_and_zero() -> None:
    schema = _scalar_schema("swr37_bw_hearing", "boolean")

    true_vs_null = compute_unified_evidence_metrics(
        {"swr37_bw_hearing": True},
        {},
        [_rule("swr37_bw_hearing", True, normalizers=["null_equals_false"])],
        [],
        schema,
    )
    zero_vs_false = compute_unified_evidence_metrics(
        {"swr37_bw_hearing": False},
        {"swr37_bw_hearing": 0},
        [_rule("swr37_bw_hearing", False, normalizers=["null_equals_false"])],
        [],
        schema,
    )

    assert _val(true_vs_null, "extract_unified_value_f1") == 0.0
    # The explicit null/false equivalence does not give credit to integer zero.
    assert _val(zero_vs_false, "extract_unified_value_f1") == 0.0


def test_case_insensitive_normalizer_is_field_scoped() -> None:
    schema = _scalar_schema("time_point")

    strict = compute_unified_evidence_metrics(
        {"time_point": "INITIAL"},
        {"time_point": "Initial"},
        [_rule("time_point", "INITIAL")],
        [],
        schema,
    )
    normalized = compute_unified_evidence_metrics(
        {"time_point": "INITIAL"},
        {"time_point": "Initial"},
        [_rule("time_point", "INITIAL", normalizers=["case_insensitive"])],
        [],
        schema,
    )

    assert _val(strict, "extract_unified_value_f1") == 0.0
    assert _val(normalized, "extract_unified_value_f1") == 1.0


def test_phone_digits_normalizer_matches_formatting_variants_only() -> None:
    schema = _scalar_schema("phone")
    rule = [_rule("phone", "( 713 ) 372-2430", normalizers=["phone_digits"])]

    same_digits = compute_unified_evidence_metrics(
        {"phone": "( 713 ) 372-2430"}, {"phone": "713-372-2430"}, rule, [], schema
    )
    other_digits = compute_unified_evidence_metrics(
        {"phone": "( 713 ) 372-2430"}, {"phone": "(713) 372-2431"}, rule, [], schema
    )
    area_code_only = compute_unified_evidence_metrics(
        {"phone": "( 512 )"},
        {"phone": "512"},
        [_rule("phone", "( 512 )", normalizers=["phone_digits"])],
        [],
        schema,
    )

    assert _val(same_digits, "extract_unified_value_f1") == 1.0
    assert _val(other_digits, "extract_unified_value_f1") == 0.0
    assert _val(area_code_only, "extract_unified_value_f1") == 1.0


def test_lenient_date_normalizer_joins_split_preprinted_years() -> None:
    schema = _scalar_schema("p2_date_well_plugged")
    rule = [_rule("p2_date_well_plugged", "1955-05-11", normalizers=["lenient_date"])]

    split_year = compute_unified_evidence_metrics(
        {"p2_date_well_plugged": "1955-05-11"}, {"p2_date_well_plugged": "May 11 , 19 55"}, rule, [], schema
    )
    two_digit_year = compute_unified_evidence_metrics(
        {"p2_date_well_plugged": "1955-05-11"}, {"p2_date_well_plugged": "May 11, 55"}, rule, [], schema
    )
    wrong_day = compute_unified_evidence_metrics(
        {"p2_date_well_plugged": "1955-05-11"}, {"p2_date_well_plugged": "May 12, 19 55"}, rule, [], schema
    )

    assert _val(split_year, "extract_unified_value_f1") == 1.0
    assert _val(two_digit_year, "extract_unified_value_f1") == 1.0
    assert _val(wrong_day, "extract_unified_value_f1") == 0.0


@pytest.mark.parametrize(
    ("expected", "prediction", "lenient", "score"),
    [
        ("July 13th, 1955", "July 13th 1955", True, 1.0),
        ("July 13th, 1955", "July 13th, 19 55", True, 1.0),
        ("July 1, 1955", "July 1th, 1955", True, 0.0),
        ("July 2, 1955", "July 2th, 1955", True, 0.0),
        ("July 3, 1955", "July 3th, 1955", True, 0.0),
        ("July 4, 1955", "July 4rd, 1955", True, 0.0),
        ("July 11, 1955", "July 11th, 1955", True, 1.0),
        ("July 21, 1955", "July 21st, 1955", True, 1.0),
        ("July 13th, 1955", "July 14th, 1955", True, 0.0),
        ("July 13th, 1955", "July 13th", True, 0.0),
        ("Permit 13th, 1955", "Permit 13, 1955", True, 0.0),
        ("July 13th, 1955", "July 13th 1955", False, 0.0),
    ],
)
def test_lenient_date_normalizer_parses_ordinal_days(
    expected: str,
    prediction: str,
    lenient: bool,
    score: float,
) -> None:
    rules = [_rule("date", expected, normalizers=["lenient_date"] if lenient else None)]
    metrics = compute_unified_evidence_metrics(
        {"date": expected},
        {"date": prediction},
        rules,
        [],
        _scalar_schema("date"),
    )

    assert _val(metrics, "extract_unified_value_f1") == score


@pytest.mark.parametrize(
    ("prediction", "normalizers", "score"),
    [
        ("4 - 3 - 98", ["lenient_date"], 1.0),
        ("4 - 3 - 98", None, 0.0),
        ("4 - 4 - 98", ["lenient_date"], 0.0),
    ],
)
def test_lenient_date_normalizer_accepts_spaces_around_numeric_hyphens(
    prediction: str,
    normalizers: list[str] | None,
    score: float,
) -> None:
    field = "date"
    expected = "4-3-98"
    metrics = compute_unified_evidence_metrics(
        {field: expected},
        {field: prediction},
        [_rule(field, expected, normalizers=normalizers)],
        [],
        _scalar_schema(field),
    )

    assert _val(metrics, "extract_unified_value_f1") == score


def test_lenient_date_normalizer_does_not_equate_different_values() -> None:
    """Rewrites are guarded: no century expansion without a day, no split-year
    join without a preceding day, and unparseable rewrites never match."""
    schema = _scalar_schema("d")

    def _f1(gt: str, pred: str) -> float | None:
        rule = [_rule("d", gt, normalizers=["lenient_date"])]
        return _val(
            compute_unified_evidence_metrics({"d": gt}, {"d": pred}, rule, [], schema), "extract_unified_value_f1"
        )

    # A day-only value must not be read as a 2-digit year ("May 11" != May 2011).
    assert _f1("May 11", "May 2011") == 0.0
    # "19" here is the day, not a split decade: "June 19 44" is June 19, 1944.
    assert _f1("1944-06-19", "June 19 44") == 1.0
    assert _f1("June 19 44", "June 1944") == 0.0
    # Non-date text must never match through a fabricated rewrite.
    assert _f1("Permit 12-34", "Permit 12-19 34") == 0.0


def test_optional_terminal_punctuation_normalizer_strips_one_char_only() -> None:
    schema = _scalar_schema("f")

    def _f1(gt: str, pred: str) -> float | None:
        rule = [_rule("f", gt, normalizers=["optional_terminal_punctuation"])]
        return _val(
            compute_unified_evidence_metrics({"f": gt}, {"f": pred}, rule, [], schema), "extract_unified_value_f1"
        )

    assert _f1("item 5.", "item 5") == 1.0
    # Only ONE terminal char is optional; a punctuation run is real content.
    assert _f1("item 5.", "item 5;,,.") == 0.0
    # Punctuation-only values must not collapse to '' and match each other.
    assert _f1(".", ";") == 0.0


def test_punctuation_spacing_normalizer_is_opt_in() -> None:
    schema = _scalar_schema("address")
    gt = {"address": "P.O. Box 978"}
    pred = {"address": "P.O.Box 978"}

    strict = compute_unified_evidence_metrics(gt, pred, [_rule("address", "P.O. Box 978")], [], schema)
    lenient = compute_unified_evidence_metrics(
        gt, pred, [_rule("address", "P.O. Box 978", normalizers=["punctuation_spacing"])], [], schema
    )
    different = compute_unified_evidence_metrics(
        gt,
        {"address": "P.O. Box 979"},
        [_rule("address", "P.O. Box 978", normalizers=["punctuation_spacing"])],
        [],
        schema,
    )

    assert _val(strict, "extract_unified_value_f1") == 0.0
    assert _val(lenient, "extract_unified_value_f1") == 1.0
    assert _val(different, "extract_unified_value_f1") == 0.0


def test_omitted_scalar_without_default_is_not_implicit_null() -> None:
    """A missing key with no schema ``default`` is absent, not predicted null."""
    schema = {
        "type": "object",
        "properties": {"a": {"type": ["string", "null"]}, "b": {"type": ["string", "null"]}},
    }
    rules = [_rule("a", "x"), _rule("b", None)]
    omitted = compute_unified_evidence_metrics({"a": "x", "b": None}, {}, rules, [], schema)
    explicit = compute_unified_evidence_metrics({"a": "x", "b": None}, {"a": None, "b": None}, rules, [], schema)
    omitted_meta = next(m.metadata for m in omitted if m.metric_name == "extract_unified_value_recall")
    explicit_meta = next(m.metadata for m in explicit if m.metric_name == "extract_unified_value_recall")
    assert omitted_meta["expected_cells"] == 2
    assert omitted_meta["predicted_cells"] == 0
    assert explicit_meta["predicted_cells"] == 2


def test_omitted_scalar_with_null_default_matches_explicit_null() -> None:
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": ["string", "null"], "default": None},
            "b": {"type": ["string", "null"], "default": None},
        },
    }
    rules = [_rule("a", "x"), _rule("b", None)]
    omitted = compute_unified_evidence_metrics({"a": "x", "b": None}, {}, rules, [], schema)
    explicit = compute_unified_evidence_metrics({"a": "x", "b": None}, {"a": None, "b": None}, rules, [], schema)
    assert _val(omitted, "extract_unified_value_precision") == 0.5
    assert _val(omitted, "extract_unified_value_precision") == _val(explicit, "extract_unified_value_precision")
    assert _val(omitted, "extract_unified_value_recall") == _val(explicit, "extract_unified_value_recall")


def test_lookup_present_key_wins_including_explicit_null() -> None:
    schema = {"type": ["string", "null"], "default": "x"}
    assert lookup({"a": None}, "a", schema) == (True, None)
    assert lookup({"a": "y"}, "a", schema) == (True, "y")
    assert lookup({}, "a", schema) == (True, "x")
    assert lookup({}, "a", {"type": "string"}) == (False, None)
    assert lookup({}, "a", {"default": None}) == (True, None)


def test_explicit_null_vs_omit_without_default_is_one_sided() -> None:
    schema = {"type": "object", "properties": {"a": {"type": ["string", "null"]}}}
    rules = [_rule("a", None)]
    omit_pred = compute_unified_evidence_metrics({"a": None}, {}, rules, [], schema)
    omit_gold = compute_unified_evidence_metrics({}, {"a": None}, rules, [], schema)
    both = compute_unified_evidence_metrics({"a": None}, {"a": None}, rules, [], schema)
    omit_pred_meta = next(m.metadata for m in omit_pred if m.metric_name == "extract_unified_value_recall")
    omit_gold_meta = next(m.metadata for m in omit_gold if m.metric_name == "extract_unified_value_recall")
    assert omit_pred_meta["expected_cells"] == 1
    assert omit_pred_meta["predicted_cells"] == 0
    assert omit_gold_meta["expected_cells"] == 0
    assert omit_gold_meta["predicted_cells"] == 1
    assert _val(both, "extract_unified_value_f1") == 1.0


def test_omitted_scalar_with_non_null_default_is_a_real_value() -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string", "default": "Acme"}}}
    match = compute_unified_evidence_metrics({"name": "Acme"}, {}, [_rule("name", "Acme")], [], schema)
    miss = compute_unified_evidence_metrics({"name": "Beta"}, {}, [_rule("name", "Beta")], [], schema)
    assert _val(match, "extract_unified_value_f1") == 1.0
    assert _val(miss, "extract_unified_value_recall") == 0.0
    assert _val(miss, "extract_unified_value_precision") == 0.0
    miss_meta = next(m.metadata for m in miss if m.metric_name == "extract_unified_value_recall")
    assert miss_meta["expected_cells"] == 1
    assert miss_meta["predicted_cells"] == 1


def test_both_sides_omit_defaulted_root_field() -> None:
    """Schema names, not instance keys, are the cell universe (plus lookup)."""
    schema = {"type": "object", "properties": {"name": {"type": "string", "default": "Acme"}}}
    uni = compute_unified_evidence_metrics({}, {}, [_rule("name", "Acme")], [], schema)
    assert _val(uni, "extract_unified_value_f1") == 1.0
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_value_recall")
    assert meta["expected_cells"] == 1
    assert meta["predicted_cells"] == 1


def test_both_sides_omit_root_field_without_default_is_not_a_cell() -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    uni = compute_unified_evidence_metrics({}, {}, [_rule("name", "Acme")], [], schema)
    assert uni == []


def test_nested_object_child_omit_uses_field_default() -> None:
    schema = {
        "type": "object",
        "properties": {
            "vendor": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "default": "Acme"},
                    "city": {"type": ["string", "null"]},
                },
            }
        },
    }
    expected = {"vendor": {"name": "Acme", "city": "Austin"}}
    actual = {"vendor": {}}
    rules = [_rule("vendor.name", "Acme"), _rule("vendor.city", "Austin")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_value_recall")
    # name defaulted to Acme (match); city absent (recall-only, not a null prediction).
    assert meta["expected_cells"] == 2
    assert meta["predicted_cells"] == 1
    assert _val(uni, "extract_unified_value_recall") == 0.5
    assert _val(uni, "extract_unified_value_precision") == 1.0


def test_in_row_object_child_omit_uses_schema_default() -> None:
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "addr": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string", "default": "Austin"},
                                "zip": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    }
    expected = {"rows": [{"id": "1", "addr": {"city": "Austin", "zip": "1"}}]}
    actual = {"rows": [{"id": "1", "addr": {}}]}
    rules = [_rule("rows[0].id", "1"), _rule("rows[0].addr.city", "Austin"), _rule("rows[0].addr.zip", "1")]
    uni = compute_unified_evidence_metrics(expected, actual, rules, [], schema)
    meta = next(m.metadata for m in uni if m.metric_name == "extract_unified_value_recall")
    # id match + city default match; zip absent (recall-only).
    assert meta["expected_cells"] == 3
    assert meta["predicted_cells"] == 2
    assert _val(uni, "extract_unified_value_recall") == 2 / 3
    assert _val(uni, "extract_unified_value_precision") == 1.0


def test_omitted_number_equals_zero_only_with_schema_default() -> None:
    with_default = {
        "type": "object",
        "properties": {"n": {"type": ["number", "null"], "default": 0}},
    }
    without_default = {
        "type": "object",
        "properties": {"n": {"type": ["number", "null"]}},
    }
    rules = [_rule("n", 0)]
    match = compute_unified_evidence_metrics({"n": 0}, {}, rules, [], with_default)
    assert _val(match, "extract_unified_value_f1") == 1.0
    miss = compute_unified_evidence_metrics({"n": 0}, {}, rules, [], without_default)
    miss_meta = next(m.metadata for m in miss if m.metric_name == "extract_unified_value_recall")
    assert miss_meta["expected_cells"] == 1
    assert miss_meta["predicted_cells"] == 0
    assert _val(miss, "extract_unified_value_recall") == 0.0
    explicit_null = compute_unified_evidence_metrics({"n": 0}, {"n": None}, rules, [], with_default)
    assert _val(explicit_null, "extract_unified_value_f1") == 0.0


def test_array_row_omit_matches_object_lookup_rules() -> None:
    """Schema-typed array item properties use the same lookup as objects."""
    name_schema = {"type": ["string", "null"]}
    object_schema = {"type": "object", "properties": {"name": name_schema}}
    array_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "properties": {"name": name_schema}},
            }
        },
    }
    obj = compute_unified_evidence_metrics({"name": None}, {}, [_rule("name", None)], [], object_schema)
    arr = compute_unified_evidence_metrics(
        {"rows": [{"name": None}]}, {"rows": [{}]}, [_rule("rows[0].name", None)], [], array_schema
    )
    obj_meta = next(m.metadata for m in obj if m.metric_name == "extract_unified_value_recall")
    arr_meta = next(m.metadata for m in arr if m.metric_name == "extract_unified_value_recall")
    assert obj_meta["expected_cells"] == 1
    assert arr_meta["expected_cells"] == 1
    assert obj_meta["predicted_cells"] == 0
    assert arr_meta["predicted_cells"] == 0
    assert _val(obj, "extract_unified_value_f1") == _val(arr, "extract_unified_value_f1")

    name_default = {"type": ["string", "null"], "default": None}
    object_default = {"type": "object", "properties": {"name": name_default}}
    array_default = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "properties": {"name": name_default}},
            }
        },
    }
    obj_d = compute_unified_evidence_metrics({"name": None}, {}, [_rule("name", None)], [], object_default)
    arr_d = compute_unified_evidence_metrics(
        {"rows": [{"name": None}]}, {"rows": [{}]}, [_rule("rows[0].name", None)], [], array_default
    )
    assert _val(obj_d, "extract_unified_value_f1") == 1.0
    assert _val(arr_d, "extract_unified_value_f1") == 1.0


def test_one_sided_object_miss_skips_unasserted_schema_children() -> None:
    """Gold never asserted ``tags``, so a missing vendor does not emit that cell."""
    schema = {
        "type": "object",
        "properties": {
            "vendor": {
                "type": "object",
                "properties": {
                    "name": {"type": ["string", "null"]},
                    "tags": {"type": "array", "items": {"type": ["string", "null"]}},
                },
            }
        },
    }
    gold_name = {"vendor": {"name": "Acme"}}
    pred: dict[str, Any] = {}
    name_only = compute_unified_evidence_metrics(gold_name, pred, [_rule("vendor.name", "Acme")], [], schema)
    empty_vendor = compute_unified_evidence_metrics({"vendor": {}}, pred, [], [], schema)
    name_meta = next(m.metadata for m in name_only if m.metric_name == "extract_unified_value_recall")
    assert name_meta["expected_cells"] == 1
    assert name_meta["predicted_cells"] == 0
    assert empty_vendor == []
    both_asserted = compute_unified_evidence_metrics(
        {"vendor": {"name": "Acme", "tags": ["x"]}},
        pred,
        [_rule("vendor.name", "Acme"), _rule("vendor.tags", ["x"])],
        [],
        schema,
    )
    both_meta = next(m.metadata for m in both_asserted if m.metric_name == "extract_unified_value_recall")
    assert both_meta["expected_cells"] == 2
    assert both_meta["predicted_cells"] == 0


def test_supported_normalizers_match_schema_vocabulary() -> None:
    from extract_bench.test_cases.schema import EXTRACT_FIELD_NORMALIZERS

    assert unified_evidence_metric.SUPPORTED_NORMALIZERS == EXTRACT_FIELD_NORMALIZERS


def test_large_array_grades_citations_when_residual_assignment_fits(monkeypatch: Any) -> None:
    box = [0.0, 0.0, 10.0, 10.0]
    expected = {
        "as_of": None,
        "holdings": [{"security": f"S{i}", "coupon": float(i), "note": f"n{i}"} for i in range(6)],
    }
    actual = {  # one reorder + one wrong cell so value scoring is non-trivial
        "as_of": None,
        "holdings": [{"security": f"S{i}", "coupon": float(i), "note": f"n{i}"} for i in (1, 0, 2, 3, 4, 5)],
    }
    actual["holdings"][2]["coupon"] = 999.0
    rules = _bbox_rules(expected, page=1, bbox=box)
    cits = [
        {"field_path": f"holdings[{i}].{k}", "page": 1, "bbox": box}
        for i in range(6)
        for k in ("security", "coupon", "note")
    ]

    # Full-matrix reference (skip disabled): grounding present, value computed.
    full = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert _val(full, "extract_unified_grounded_f1") is not None

    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 1)
    bounded = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())

    assert {metric.metric_name: metric.value for metric in bounded} == {
        metric.metric_name: metric.value for metric in full
    }
    assert bounded[0].metadata["grounded_incomplete"] is False

    # A second changed row leaves four candidate pairs, above the one-pair budget.
    actual["holdings"][3]["coupon"] = 998.0
    sparse = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    monkeypatch.undo()
    dense = compute_unified_evidence_metrics(expected, actual, rules, cits, _schema())
    assert {m.metric_name: (m.value, m.metadata) for m in sparse} == {
        m.metric_name: (m.value, m.metadata) for m in dense
    }


@pytest.mark.parametrize("duplicate", [False, True])
def test_assignment_backends_choose_the_same_cited_rows_in_value_ties(monkeypatch: Any, duplicate: bool) -> None:
    rows = [{"security": "A", "coupon": 1, "note": "X"}] * 2
    actual = rows if duplicate else [dict(rows[0], coupon=2, note="Y"), dict(rows[1], coupon=3)]
    expected = {"holdings": rows}
    # Both boxes overlap on page 1. Only the crossed pairing clears IoU 0.5.
    boxes = [[0.0, 0.0, 10.0, 10.0], [8.0, 0.0, 10.0, 10.0]]
    rules = [_rule(f"holdings[{i}].security", "A", page=1, bbox=box) for i, box in enumerate(boxes)]
    citations = [
        {"field_path": f"holdings[{i}].security", "page": 1, "bbox": box} for i, box in enumerate(reversed(boxes))
    ]
    outputs = []
    for budget in (1, 100_000_000):
        monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", budget)
        cells = []
        metrics = compute_unified_evidence_metrics(
            expected, {"holdings": actual}, rules, citations, _schema(), value_cells=cells
        )
        assert _val(metrics, "extract_unified_grounded_f1") == 1.0
        assert _val(metrics, "extract_unified_page_f1") == 1.0
        assert _val(metrics, "extract_unified_value_f1") == (1.0 if duplicate else 0.5)
        outputs.append((metrics, cells))
    assert outputs[0] == outputs[1]


def test_sparse_assignment_preserves_global_optimum_or_reports_budget_exhaustion(monkeypatch: Any) -> None:
    # Taking the first two-cell match strands the second prediction. Crossing
    # the pairs earns three cells total. The extra prediction earns no credit.
    expected = {
        "holdings": [
            {"security": "A", "coupon": 1, "note": "x"},
            {"security": "B", "coupon": 2, "note": "y"},
        ]
    }
    actual = {
        "holdings": [
            {"security": "A", "coupon": 1, "note": "y"},
            {"security": "A", "coupon": 3, "note": "x"},
            {"security": "C", "coupon": 4, "note": "z"},
        ]
    }
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 1)
    metrics = compute_unified_evidence_metrics(expected, actual, [], [], _schema())
    assert _val(metrics, "extract_unified_value_f1") == pytest.approx(2 * 3 / (6 + 9))
    monkeypatch.setattr(array_record_match_metric, "_MAX_SPARSE_EDGES", 3)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 1)
    with pytest.raises(ValueError, match=r"holdings.*3 predicted × 2 expected.*edge memory budget"):
        compute_unified_evidence_metrics(expected, actual, [], [], _schema())


def test_larger_sparse_budget_preserves_page_score_when_dense_assignment_fits(monkeypatch: Any) -> None:
    # Two real edges plus two dummy edges. Dense and sparse LAP resolve this
    # value tie differently, so Page F1 detects a change to the dense crossover.
    def rows(codes: tuple[int, int], note: str) -> dict[str, Any]:
        return {"holdings": [{"security": "A", "coupon": code, "note": note} for code in codes]}

    gold = rows((1, 1), "gold")
    pred = rows((2, 1), "pred")
    rules = [_rule(f"holdings[{i}].security", "A", page=i + 1) for i in range(2)]
    citations = [{"field_path": rule.field_path, "page": i + 1} for i, rule in enumerate(rules)]
    monkeypatch.setattr(array_record_match_metric, "_DENSE_SOLVER_CROSSOVER_EDGES", 3)
    monkeypatch.setattr(array_record_match_metric, "_MAX_SPARSE_EDGES", 4)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 4)
    metrics = compute_unified_evidence_metrics(gold, pred, rules, citations, _schema())
    assert _val(metrics, "extract_unified_page_f1") == 1.0
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 3)
    metrics = compute_unified_evidence_metrics(gold, pred, rules, citations, _schema())
    assert _val(metrics, "extract_unified_value_f1") == 0.5


def test_giant_threshold_does_not_touch_nested_or_below_threshold(monkeypatch: Any) -> None:
    """The skip must not fire for arrays with nested object arrays (peel would shift
    nested TP), nor below the threshold."""
    box = [0.0, 0.0, 10.0, 10.0]
    expected = {"as_of": None, "holdings": [{"security": "A", "coupon": 1.0, "note": "n"}]}
    rules = _bbox_rules(expected, page=1, bbox=box)
    cits = [{"field_path": f"holdings[0].{k}", "page": 1, "bbox": box} for k in ("security", "coupon", "note")]
    # Below threshold (default 100M): grounding kept.
    kept = compute_unified_evidence_metrics(expected, expected, rules, cits, _schema())
    assert _val(kept, "extract_unified_grounded_f1") == 1.0
    assert next(m for m in kept if m.metric_name == "extract_unified_value_f1").metadata["grounded_incomplete"] is False

    # An object-array nested over the threshold must NOT skip (stays grounded via
    # full assignment) because the peel there could shift nested TP.
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 1)
    nested = {"rows": [{"id": "A", "kids": [{"v": "x"}]}]}
    nrules = [
        _rule("rows[0].id", "A", page=1, bbox=box),
        _rule("rows[0].kids[0].v", "x", page=1, bbox=box),
    ]
    ncits = [
        {"field_path": "rows[0].id", "page": 1, "bbox": box},
        {"field_path": "rows[0].kids[0].v", "page": 1, "bbox": box},
    ]
    out = compute_unified_evidence_metrics(nested, nested, nrules, ncits, _NESTED_PEEL_SCHEMA)
    # Outer array has an object-array subfield -> not eligible for the skip -> grounding kept.
    assert _val(out, "extract_unified_grounded_f1") == 1.0


_HEADLINE_UNIFIED_PREFIXES = (
    "extract_unified_value_",
    "extract_unified_page_",
    "extract_unified_grounded_",
)


def _is_headline_unified(name: str) -> bool:
    return name.startswith(_HEADLINE_UNIFIED_PREFIXES) and "_word_" not in name and "_structural_" not in name


# --- Grounding for values printed on several lines --------------------------

_L1 = [0.1, 0.10, 0.5, 0.02]
_L2 = [0.1, 0.12, 0.5, 0.02]
_L3 = [0.1, 0.14, 0.5, 0.02]
_ENV3 = [0.1, 0.10, 0.5, 0.06]  # union of the three lines


def _wrapped_rules(*entries: FieldEvidence) -> list[ExtractFieldTestRule]:
    return [ExtractFieldTestRule(field_path="as_of", evidence=list(entries))]


def _grounded(rules: list[ExtractFieldTestRule], boxes: list[list[float]], page: int = 1) -> float | None:
    expected = {"as_of": "n", "holdings": []}
    cits = [{"field_path": "as_of", "page": page, "bbox": b} for b in boxes]
    return _val(
        compute_unified_evidence_metrics(expected, expected, rules, cits, _schema()),
        "extract_unified_grounded_recall",
    )


def _three_line_rules() -> list[ExtractFieldTestRule]:
    return _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=_L3, value="n"),
        FieldEvidence(page=1, bbox=_ENV3, value="n", coarse=True),
    )


def test_bbox_area_scores_weight_fields_equally_and_count_missing_citations() -> None:
    expected = {"large": 1, "small": 2, "missing": 3, "wrong": 4, "page_only": 5}
    rules = [
        _rule("large", 1, page=1, bbox=[0, 0, 1, 1]),
        _rule("small", 2, page=1, bbox=[0, 0, 0.1, 0.1]),
        _rule("missing", 3, page=1, bbox=_L1),
        _rule("wrong", 4, page=1, bbox=_L1),
        _rule("page_only", 5, page=1),
    ]
    metrics = compute_unified_evidence_metrics(
        expected,
        {**expected, "wrong": 99},
        rules,
        [
            {"field_path": "large", "page": 1, "bbox": [0, 0, 0.5, 1]},
            {"field_path": "small", "page": 1, "bbox": [0, 0, 0.4, 0.1]},
            {"field_path": "wrong", "page": 1, "bbox": _L1},
        ],
    )
    assert _val(metrics, "extract_unified_bbox_precision") == pytest.approx((1 + 0.25) / 3)
    assert _val(metrics, "extract_unified_bbox_recall") == pytest.approx((0.5 + 1) / 3)


def test_bbox_area_counts_overlaps_once_and_charges_wrong_page_area() -> None:
    expected = {"as_of": "n"}
    metrics = compute_unified_evidence_metrics(
        expected,
        expected,
        _three_line_rules(),
        [
            {"field_path": "as_of", "page": 1, "bbox": _L1},
            {"field_path": "as_of", "page": 1, "bbox": _L1},
            {"field_path": "as_of", "page": 1, "bbox": _L3},
            {"field_path": "as_of", "page": 2, "bbox": _L3},
        ],
    )
    assert _val(metrics, "extract_unified_bbox_precision") == pytest.approx(2 / 3)
    assert _val(metrics, "extract_unified_bbox_recall") == pytest.approx(2 / 3)


def test_bbox_area_only_uses_eligible_locations_and_accepts_repeated_sources() -> None:
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, min=1, max=3),
        FieldEvidence(page=2, bbox=_L1, min=1, max=3),
        FieldEvidence(page=3, bbox=_L1, min=4, max=6),
        FieldEvidence(page=4, bbox=_L1),
    )
    metrics = compute_unified_evidence_metrics(
        {"as_of": 1},
        {"as_of": 2},
        rules,
        [{"field_path": "as_of", "page": page, "bbox": _L1} for page in (1, 3, 4)],
    )
    assert _val(metrics, "extract_unified_bbox_precision") == pytest.approx(2 / 3)
    assert _val(metrics, "extract_unified_bbox_recall") == pytest.approx(1)


def test_bbox_area_omitted_when_only_matching_reading_is_page_only() -> None:
    metrics = compute_unified_evidence_metrics(
        {"as_of": "A"},
        {"as_of": "B"},
        _wrapped_rules(FieldEvidence(page=1, bbox=_L1, value="A"), FieldEvidence(page=2, value="B")),
    )
    assert _val(metrics, "extract_unified_bbox_precision") is None
    assert _val(metrics, "extract_unified_bbox_recall") is None


def test_envelope_requires_the_whole_wrapped_value() -> None:
    """Per-line entries plus a coarse envelope are an AND: a citation of one
    line, or of two of three lines, is not grounded; one box around the value
    or one box per line is."""
    rules = _three_line_rules()
    assert _grounded(rules, [_L1]) == 0.0
    assert _grounded(rules, [[0.1, 0.10, 0.5, 0.04]]) == 0.0  # lines 1-2 (IoU 2/3 with the envelope)
    assert _grounded(rules, [_ENV3]) == 1.0
    assert _grounded(rules, [_L1, _L2, _L3]) == 1.0
    assert _grounded(rules, [[0.1, 0.10, 0.5, 0.04], _L3]) == 1.0  # lines 1-2 merged, line 3 alone


def test_envelope_rejects_a_single_row_even_at_iou_one_half() -> None:
    """Two equally wide rows: the first row alone has IoU exactly 0.5 with the
    envelope, which the threshold would accept. The uncovered second line
    still fails it."""
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=[0.1, 0.10, 0.5, 0.04], value="n", coarse=True),
    )
    assert abs(unified_evidence_metric.iou_xywh(tuple(_L1), (0.1, 0.10, 0.5, 0.04)) - 0.5) < 1e-9  # type: ignore[arg-type]
    assert _grounded(rules, [_L1]) == 0.0
    assert _grounded(rules, [_L1, _L2]) == 1.0


def test_envelope_keeps_a_separate_occurrence_as_its_own_alternative() -> None:
    """A precise entry outside every envelope on its page is still an OR
    alternative: the same value printed once more as a single line."""
    solo = [0.1, 0.50, 0.5, 0.02]
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=[0.1, 0.10, 0.5, 0.04], value="n", coarse=True),
        FieldEvidence(page=1, bbox=solo, value="n"),
    )
    assert _grounded(rules, [solo]) == 1.0
    assert _grounded(rules, [_L1]) == 0.0


def test_precise_entries_without_an_envelope_are_alternative_locations() -> None:
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=_L3, value="n"),
    )
    assert _grounded(rules, [_L2]) == 1.0
    assert _grounded(rules, [_ENV3]) == 0.0  # IoU 1/3 with every line


def test_envelope_coarse_entry_without_parts_is_a_plain_iou_target() -> None:
    """A coarse box enclosing no precise entry (a block-level or row-level
    cite) matches one citation box at IoU >= threshold."""
    rules = _wrapped_rules(FieldEvidence(page=1, bbox=_ENV3, value="n", coarse=True))
    assert _grounded(rules, [_ENV3]) == 1.0
    assert _grounded(rules, [_L1]) == 0.0
    assert _grounded(rules, [_L1, _L2, _L3]) == 0.0  # no parts: no union of boxes either


def test_envelope_folds_a_precise_duplicate_of_the_envelope() -> None:
    """The envelope annotated twice (precise and coarse) is one target whose
    parts are the lines, not a part that a per-line citation could never cover."""
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=_L3, value="n"),
        FieldEvidence(page=1, bbox=_ENV3, value="n"),
        FieldEvidence(page=1, bbox=_ENV3, value="n", coarse=True),
    )
    assert _grounded(rules, [_L1, _L2, _L3]) == 1.0
    assert _grounded(rules, [_ENV3]) == 1.0
    assert _grounded(rules, [_L1]) == 0.0


def test_envelope_cross_page_value_accepts_each_page_envelope() -> None:
    """A value that continues on the next page carries one envelope per page;
    each is an alternative, and each demands its own lines."""
    p2_l1 = [0.1, 0.10, 0.5, 0.02]
    p2_l2 = [0.1, 0.12, 0.5, 0.02]
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=[0.1, 0.10, 0.5, 0.04], value="n", coarse=True),
        FieldEvidence(page=2, bbox=p2_l1, value="n"),
        FieldEvidence(page=2, bbox=p2_l2, value="n"),
        FieldEvidence(page=2, bbox=[0.1, 0.10, 0.5, 0.04], value="n", coarse=True),
    )
    assert _grounded(rules, [[0.1, 0.10, 0.5, 0.04]], page=2) == 1.0
    assert _grounded(rules, [p2_l1], page=2) == 0.0


def test_build_evidence_targets_groups_lines_under_their_envelope() -> None:
    solo = [0.1, 0.50, 0.5, 0.02]
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=[0.1, 0.10, 0.5, 0.04], value="n", coarse=True),
        FieldEvidence(page=1, bbox=solo, value="n"),
        FieldEvidence(page=2, bbox=solo, value="n", coarse=True),
        FieldEvidence(page=3, value="n"),  # page-only: no target
    )
    targets = unified_evidence_metric.build_evidence_targets(rules)
    assert [(page, len(parts)) for page, _, parts in targets["as_of"]] == [(1, 2), (1, 0), (2, 0)]
    assert targets["as_of"][0][2] == (tuple(_L1), tuple(_L2))


def test_geometry_helpers_are_nan_safe() -> None:
    nan = float("nan")
    good = (0.1, 0.1, 0.5, 0.02)
    bad = (nan, 0.1, 0.5, 0.02)
    assert unified_evidence_metric.contained_fraction_xywh(bad, good) == 0.0
    assert unified_evidence_metric.contained_fraction_xywh(good, bad) == 0.0
    assert unified_evidence_metric.iou_xywh(bad, good) == 0.0
    union = unified_evidence_metric.union_xywh([bad, good])  # a leading NaN box is skipped, not propagated
    assert union is not None and all(abs(u - g) < 1e-12 for u, g in zip(union, good, strict=True))
    assert unified_evidence_metric.union_xywh([bad]) is None
    assert unified_evidence_metric.union_xywh([]) is None


@pytest.mark.parametrize(
    ("value", "slide", "correct"),
    [(7700, 5, True), (7681, 39, True), (7700, 39, False), (7681, 5, False)],
)
def test_alternate_values_require_their_own_citations(
    value: int,
    slide: int,
    correct: bool,
) -> None:
    field = "adjusted_ebitda"
    box = [0.2, 0.3, 0.1, 0.07]
    rules = [
        ExtractFieldTestRule(
            field_path=field,
            evidence=[
                FieldEvidence(page=39, bbox=box, value=7681),
                FieldEvidence(page=5, bbox=box, value=7700),
            ],
        ),
    ]
    cells: list[unified_evidence_metric.ValueCell] = []
    metrics = compute_unified_evidence_metrics(
        {field: 7681},
        {field: value},
        rules,
        [{"field_path": field, "page": slide, "bbox": box}],
        value_cells=cells,
    )
    assert len(cells) == 1 and cells[0].eligible_evidence is not None
    assert [group.value for group in cells[0].eligible_evidence] == [value]
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_page_f1") == float(correct)
    assert _val(metrics, "extract_unified_grounded_f1") == float(correct)


def test_alternate_values_on_same_page_keep_separate_envelopes() -> None:
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="n"),
        FieldEvidence(page=1, bbox=_L2, value="n"),
        FieldEvidence(page=1, bbox=_ENV3, value="n", coarse=True),
        FieldEvidence(page=1, bbox=_L3, value="alternate"),
    )
    metrics = compute_unified_evidence_metrics(
        {"as_of": "n"},
        {"as_of": "n"},
        rules,
        [{"field_path": "as_of", "page": 1, "bbox": box} for box in (_L1, _L2)],
        _schema(),
    )
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


def test_value_only_alternate_retains_existing_grounding() -> None:
    rules = _wrapped_rules(
        FieldEvidence(page=1, bbox=_L1, value="canonical"),
        FieldEvidence(value="alternate"),
    )
    metrics = compute_unified_evidence_metrics(
        {"as_of": "canonical"},
        {"as_of": "alternate"},
        rules,
        [{"field_path": "as_of", "page": 1, "bbox": _L1}],
        _schema(),
    )
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


@pytest.mark.parametrize(
    ("predicted", "correct", "expected_cells", "predicted_cells"),
    [
        (["A", "B", "C", "D"], 4, 4, 4),
        (["D", "C", "B", "A"], 1, 4, 4),
        (["A", "C", "D"], 3, 4, 3),
        (["A", "X", "B", "C", "D"], 4, 4, 5),
    ],
)
def test_ordered_array_scores_only_monotone_pairs(
    predicted: list[str], correct: int, expected_cells: int, predicted_cells: int
) -> None:
    rules = [ExtractFieldTestRule(field_path="holdings", structural="ordered")]
    expected = {"holdings": [{"security": security} for security in ["A", "B", "C", "D"]]}
    actual = {"holdings": [{"security": security} for security in predicted]}
    results = compute_unified_evidence_metrics(expected, actual, rules, data_schema=_schema())
    metric = next(result for result in results if result.metric_name == "extract_unified_value_f1")
    assert metric.value == pytest.approx(2 * correct / (expected_cells + predicted_cells))
    assert metric.metadata is not None
    assert metric.metadata["v_correct"] == correct
    assert metric.metadata["expected_cells"] == expected_cells
    assert metric.metadata["predicted_cells"] == predicted_cells


def test_ordered_rows_with_nested_objects_credit_only_one_reversed_row() -> None:
    schema = _schema()
    schema["properties"]["holdings"]["items"]["properties"]["issuer"] = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }
    rows = [{"issuer": {"name": "A"}}, {"issuer": {"name": "B"}}]
    results = compute_unified_evidence_metrics(
        {"holdings": rows},
        {"holdings": rows[::-1]},
        [ExtractFieldTestRule(field_path="holdings", structural="ordered")],
        data_schema=schema,
    )
    assert _val(results, "extract_unified_value_f1") == 0.5


def test_ordered_row_alignment_uses_scored_values_and_emits_only_selected_paths() -> None:
    expected = {"holdings": [{"security": "A", "coupon": 1, "note": "x"}, {"security": "B"}]}
    actual = {"holdings": [{"security": "B"}, {"security": "A alt", "coupon": 1, "note": "x"}]}
    rules = [
        ExtractFieldTestRule(field_path="holdings", structural="ordered"),
        _rule("holdings[0].security", "A alt"),
    ]
    cells: list[unified_evidence_metric.ValueCell] = []
    results = compute_unified_evidence_metrics(expected, actual, rules, data_schema=_schema(), value_cells=cells)
    assert _val(results, "extract_unified_value_f1") == 0.75
    assert [(cell.gt_path, cell.pred_path) for cell in cells if cell.value_correct] == [
        ("holdings[0].security", "holdings[1].security"),
        ("holdings[0].coupon", "holdings[1].coupon"),
        ("holdings[0].note", "holdings[1].note"),
    ]
    assert len(cells) == 5


@pytest.mark.parametrize("index_width", [1, 2])
def test_ordered_children_influence_unordered_parent_pairing(index_width: int) -> None:
    schema = _schema()
    child_schema = schema["properties"]["holdings"]
    schema["properties"]["groups"] = {
        "type": "array",
        "items": {"type": "object", "properties": {"holdings": child_schema}},
    }
    forward = {"holdings": [{"security": "A"}, {"security": "B"}]}
    backward = {"holdings": list(reversed(forward["holdings"]))}
    expected = {"groups": [forward, backward]}
    actual = {"groups": [backward, forward]}
    rules = [
        ExtractFieldTestRule(field_path=f"groups[{i:0{index_width}d}].holdings", structural="ordered") for i in range(2)
    ]
    cells: list[unified_evidence_metric.ValueCell] = []
    results = compute_unified_evidence_metrics(expected, actual, rules, data_schema=schema, value_cells=cells)
    assert _val(results, "extract_unified_value_f1") == 1.0
    assert len(cells) == 4
    assert cells[0].gt_path == "groups[0].holdings[0].security"
    assert cells[0].pred_path == "groups[1].holdings[0].security"


def test_ordered_replacement_keeps_aligned_cell_paths() -> None:
    expected = {"holdings": [{"security": "A"}, {"security": "B"}]}
    actual = {"holdings": [{"security": "A"}, {"security": "Z"}]}
    rules = [ExtractFieldTestRule(field_path="holdings", structural="ordered")]
    cells: list[unified_evidence_metric.ValueCell] = []
    results = compute_unified_evidence_metrics(expected, actual, rules, data_schema=_schema(), value_cells=cells)
    assert _val(results, "extract_unified_value_f1") == 0.5
    assert cells == [
        unified_evidence_metric.ValueCell("holdings[0].security", "holdings[0].security", True),
        unified_evidence_metric.ValueCell("holdings[1].security", "holdings[1].security", False),
    ]


def test_ordered_pairing_credits_configured_matches_and_skips_absent_fields() -> None:
    expected = {"holdings": [{"security": "Acme"}]}
    # With absent == absent counted as a match, the last candidate would win
    # on coupon and note even though it misses the only field being scored.
    actual = {"holdings": [{"security": "ACME", "coupon": 5, "note": None}, {"security": "unrelated"}]}
    rules = [
        ExtractFieldTestRule(field_path="holdings", structural="ordered"),
        _rule("holdings[0].security", normalizers=["case_insensitive"]),
    ]
    cells: list[unified_evidence_metric.ValueCell] = []
    compute_unified_evidence_metrics(expected, actual, rules, data_schema=_schema(), value_cells=cells)
    assert [(cell.gt_path, cell.pred_path) for cell in cells if cell.value_correct] == [
        ("holdings[0].security", "holdings[0].security"),
    ]


def test_ordered_tied_value_matches_keep_the_same_citation_path() -> None:
    expected = {"holdings": [{"security": "Acme"}]}
    actual = {"holdings": [{"security": " Acme"}, {"security": "Acme "}]}
    cells: list[unified_evidence_metric.ValueCell] = []
    compute_unified_evidence_metrics(
        expected,
        actual,
        [ExtractFieldTestRule(field_path="holdings", structural="ordered")],
        data_schema=_schema(),
        value_cells=cells,
    )
    assert [(cell.gt_path, cell.pred_path) for cell in cells if cell.value_correct] == [
        ("holdings[0].security", "holdings[1].security"),
    ]


def test_numeric_minus_glyphs_preserve_value_and_page_credit_in_reordered_rows() -> None:
    schema = {
        "type": "object",
        "properties": {
            "limits": {
                "type": "array",
                "items": {"type": "object", "properties": {"min": {"type": "string"}}},
            },
        },
    }
    rules = [_rule("limits[0].min", "-65", page=1), _rule("limits[1].min", "-40", page=2)]
    citations = [{"field_path": "limits[0].min", "page": 2}, {"field_path": "limits[1].min", "page": 1}]
    metrics = compute_unified_evidence_metrics(
        {"limits": [{"min": "-65"}, {"min": "-40"}]},
        {"limits": [{"min": "–40"}, {"min": "−65"}]},
        rules,
        citations,
        schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_page_f1") == 1.0


def test_quote_equivalence_applies_inside_ordered_string_arrays() -> None:
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "headers": {"type": "array", "items": {"type": "string"}},
        },
    }
    metrics = compute_unified_evidence_metrics(
        {"title": "Owner\u2019s cost", "headers": ["\u201cOwner\u2019s cost\u201d", "Units"]},
        {"title": "Owner's cost", "headers": ['"Owner\'s cost"', "Units"]},
        [],
        data_schema=schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0

    reordered = compute_unified_evidence_metrics(
        {"title": "Owner\u2019s cost", "headers": ["\u201cOwner\u2019s cost\u201d", "Units"]},
        {"title": "Owner's cost", "headers": ["Units", '"Owner\'s cost"']},
        [],
        data_schema=schema,
    )
    assert _val(reordered, "extract_unified_value_f1") == 0.5


def test_reordered_array_descriptions_use_the_same_quote_match_for_pairing_and_scoring() -> None:
    schema = _schema()
    schema["properties"]["holdings"]["items"]["properties"]["description"] = {
        "type": "array",
        "items": {"type": "string"},
    }
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"description": ["Maya’s cost"]}, {"description": ["Leo’s cost"]}]},
        {"holdings": [{"description": ["Leo's cost"]}, {"description": ["Maya's cost"]}]},
        [],
        data_schema=schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_identical_list_rows_keep_their_citations_when_quote_folding_ties() -> None:
    schema = _schema()
    schema["properties"]["holdings"]["items"]["properties"]["security"] = {
        "type": "array",
        "items": {"type": "string"},
    }
    curly, straight = ["Owner’s costs"], ["Owner's costs"]
    bbox = [0.1, 0.2, 0.3, 0.1]
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"security": curly}, {"security": straight}]},
        {"holdings": [{"security": straight}, {"security": curly}]},
        [
            _rule("holdings[0].security", curly, page=1, bbox=bbox),
            _rule("holdings[1].security", straight, page=2, bbox=bbox),
        ],
        [
            {"field_path": "holdings[0].security", "page": 2, "bbox": bbox},
            {"field_path": "holdings[1].security", "page": 1, "bbox": bbox},
        ],
        schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_page_f1") == 1.0
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


def test_literal_row_preference_does_not_displace_a_better_value_assignment() -> None:
    schema = _schema()
    schema["properties"]["holdings"]["items"]["properties"]["security"] = {
        "type": "array",
        "items": {"type": "string"},
    }
    rules = [
        _rule("holdings[0].security", ["A"], ["C"]),
        _rule("holdings[1].security", ["B"], ["A"]),
    ]
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"security": ["A"]}, {"security": ["B"]}]},
        {"holdings": [{"security": ["A"]}, {"security": ["C"]}]},
        rules,
        data_schema=schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_quote_equivalence_keeps_located_alternate_eligible_for_grounding() -> None:
    bbox = [0.1, 0.2, 0.3, 0.1]
    rules = [
        ExtractFieldTestRule(
            field_path="name",
            evidence=[
                FieldEvidence(value="North Group", page=1, bbox=bbox),
                FieldEvidence(value="North’s Group", page=2, bbox=bbox),
            ],
        ),
    ]
    metrics = compute_unified_evidence_metrics(
        {"name": "North Group"},
        {"name": "North's Group"},
        rules,
        [{"field_path": "name", "page": 2, "bbox": bbox}],
        {"type": "object", "properties": {"name": {"type": "string"}}},
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_page_f1") == 1.0
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


@pytest.mark.parametrize("dense_limit", [1, 100_000_000])
def test_citation_cannot_trade_two_value_hits_for_one_grounded_hit(
    monkeypatch: pytest.MonkeyPatch, dense_limit: int
) -> None:
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", dense_limit)
    gold = {"holdings": [{"note": "A"}, {"security": "A", "coupon": 1}]}
    pred = {"holdings": [{"security": "B", "coupon": 2, "note": "A"}, {"coupon": 1, "note": "A"}]}
    bbox = [0.1, 0.2, 0.3, 0.1]
    rules = [_rule("holdings[0].note", "A", page=1, bbox=bbox)]
    citation = {"field_path": "holdings[1].note", "page": 1, "bbox": bbox}
    for citations in ([], [citation]):
        metrics = compute_unified_evidence_metrics(gold, pred, rules, citations, _schema())
        assert _val(metrics, "extract_unified_value_f1") == 0.5
        assert _val(metrics, "extract_unified_grounded_f1") == 0.0


@pytest.mark.parametrize("dense_limit", [1, 100_000_000])
def test_unused_acceptable_value_preserves_grounded_duplicate_alignment(
    monkeypatch: pytest.MonkeyPatch, dense_limit: int
) -> None:
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", dense_limit)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", dense_limit)
    doc = {"rows": [{"id": "A", "value": "B"}, {"id": "A", "value": "B"}, {"id": "C", "value": "B"}]}
    bbox = [0.1, 0.2, 0.3, 0.1]
    rules = [_rule(f"rows[{i}].id", "A", page=i + 1, bbox=bbox) for i in range(2)]
    citations = [{"field_path": f"rows[{i}].id", "page": 2 - i, "bbox": bbox} for i in range(2)]
    for value_rule in ([], [_rule("rows[0].value", "B", "unused")]):
        metrics = compute_unified_evidence_metrics(doc, doc, rules + value_rule, citations, _FLAT_PEEL_SCHEMA)
        assert _val(metrics, "extract_unified_value_f1") == 1.0
        assert _val(metrics, "extract_unified_grounded_f1") == 1.0


def test_one_citation_on_a_perfect_reordered_table_stays_scorable_over_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seven rows sharing one value already yield 49 edges for a 32-edge budget.
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 32)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 32)
    monkeypatch.setattr(array_record_match_metric, "_MAX_SPARSE_EDGES", 32)
    rows = [{"id": str(i), "value": "open" if i < 7 else "closed"} for i in range(8)]
    box = [0.1, 0.2, 0.3, 0.1]
    metrics = compute_unified_evidence_metrics(
        {"rows": rows},
        {"rows": rows[::-1]},
        [_rule("rows[0].id", "0", page=1, bbox=box)],
        [{"field_path": "rows[7].id", "page": 1, "bbox": box}],
        _FLAT_PEEL_SCHEMA,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


@pytest.mark.parametrize(
    ("bounds", "prediction", "correct"),
    [
        ({"min": -1, "max": 0.25}, -1, True),
        ({"min": -1, "max": 0.25}, 0.25, True),
        ({"min": -1, "max": 0.25}, 0.25000001, False),
        ({"min": 0}, 8, True),
        ({"max": 0}, -8, True),
        ({"min": 0, "max": 0}, 0.0, True),
        ({"min": 0}, False, False),
        ({"min": 0}, "0", False),
        ({"min": 0}, None, False),
        ({"min": 0}, float("inf"), False),
        ({"max": 0}, float("nan"), False),
    ],
)
def test_numeric_bounds_gate_value_and_grounding(
    bounds: dict[str, float],
    prediction: Any,
    correct: bool,
) -> None:
    rule = ExtractFieldTestRule.model_validate(
        {"field_path": "total", "evidence": [{**bounds, "value": 0, "page": 1, "bbox": _L1}]},
    )
    cells: list[unified_evidence_metric.ValueCell] = []
    metrics = compute_unified_evidence_metrics(
        {"total": 0},
        {"total": prediction},
        [rule],
        [{"field_path": "total", "page": 1, "bbox": _L1}],
        value_cells=cells,
    )
    assert cells[0].value_correct is correct
    for metric in ("value", "page", "grounded"):
        assert _val(metrics, f"extract_unified_{metric}_f1") == float(correct)


@pytest.mark.parametrize(
    "bounds",
    [{"min": 2, "max": 1}, {"max": "2"}, {"min": True}, {"min": float("nan")}, {"max": float("inf")}],
)
def test_invalid_numeric_bounds_fail_at_load(bounds: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        FieldEvidence.model_validate({"value": 1, **bounds})


@pytest.mark.parametrize("value", [True, "1", 3, float("inf")])
def test_explicit_evidence_value_must_be_finite_and_inside_the_interval(value: Any) -> None:
    with pytest.raises(ValueError):
        FieldEvidence(value=value, min=0, max=2)


@pytest.mark.parametrize(
    ("prediction", "pages"),
    [
        (50, [5]),
        (95, [1, 5]),
        (103, [1, 2, 5]),
        (108, [2, 5]),
        (150, []),
        (205, [3, 5]),
        (300, [4, 5]),
    ],
)
def test_ranges_keep_their_own_locations_and_share_only_untagged_evidence(
    prediction: int,
    pages: list[int],
) -> None:
    rule = ExtractFieldTestRule(
        field_path="total",
        evidence=[
            FieldEvidence(value=100, min=95, max=105, page=1, bbox=_L1),
            FieldEvidence(value=100, min=100, max=110, page=2, bbox=_L1),
            FieldEvidence(min=195, max=205, page=3, bbox=_L1),
            FieldEvidence(value=300, page=4, bbox=_L1),
            FieldEvidence(page=5, bbox=_L1),
        ],
    )
    for page in range(1, 6):
        metrics = compute_unified_evidence_metrics(
            {"total": 50},
            {"total": prediction},
            [rule],
            [{"field_path": "total", "page": page, "bbox": _L1}],
        )
        assert _val(metrics, "extract_unified_value_f1") == float(len(pages) > 0)
        assert _val(metrics, "extract_unified_page_f1") == float(page in pages)
        assert _val(metrics, "extract_unified_grounded_f1") == float(page in pages)


def test_value_only_range_cannot_borrow_the_only_located_exact_answer() -> None:
    rule = ExtractFieldTestRule(
        field_path="total",
        evidence=[FieldEvidence(value=1, page=1, bbox=_L1), FieldEvidence(value=10, min=9, max=11)],
    )
    metrics = compute_unified_evidence_metrics(
        {"total": 1},
        {"total": 11},
        [rule],
        [{"field_path": "total", "page": 1, "bbox": _L1}],
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0
    assert _val(metrics, "extract_unified_grounded_f1") == 0.0


@pytest.mark.parametrize("dense_limit", [1, 100])
def test_range_reassigns_exact_row_to_leave_room_for_a_stricter_match(
    monkeypatch: pytest.MonkeyPatch,
    dense_limit: int,
) -> None:
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", dense_limit)
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"coupon": 1}, {"coupon": 2}]},
        {"holdings": [{"coupon": 1}, {"coupon": 3}]},
        [
            ExtractFieldTestRule(field_path="holdings[0].coupon", evidence=[FieldEvidence(min=1, max=3)]),
            ExtractFieldTestRule(field_path="holdings[1].coupon", evidence=[FieldEvidence(value=2, min=1, max=2)]),
        ],
        data_schema=_schema(),
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_ordered_range_selects_the_in_range_prediction() -> None:
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"coupon": 1}]},
        {"holdings": [{"coupon": 4}, {"coupon": 2}]},
        [
            ExtractFieldTestRule(field_path="holdings", structural="ordered"),
            ExtractFieldTestRule(field_path="holdings[0].coupon", evidence=[FieldEvidence(value=1, max=2, page=1)]),
        ],
        [{"field_path": "holdings[1].coupon", "page": 1}],
        _schema(),
    )
    assert _val(metrics, "extract_unified_value_f1") == pytest.approx(2 / 3)
    assert _val(metrics, "extract_unified_page_f1") == 1.0


def test_child_ranges_determine_parent_assignment() -> None:
    schema = {"properties": {"groups": {"type": "array", "items": _schema()}}}
    metrics = compute_unified_evidence_metrics(
        {"groups": [{"holdings": [{"coupon": 1}]}, {"holdings": [{"coupon": 5}]}]},
        {"groups": [{"holdings": [{"coupon": 6}]}, {"holdings": [{"coupon": 2}]}]},
        [
            ExtractFieldTestRule(field_path="groups[0].holdings[0].coupon", evidence=[FieldEvidence(value=1, max=2)]),
            ExtractFieldTestRule(field_path="groups[1].holdings[0].coupon", evidence=[FieldEvidence(value=5, min=5)]),
        ],
        data_schema=schema,
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_universal_ranges_preserve_grounding_ties_under_sparse_edge_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the three citation edges and three dummy edges fit.
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 1)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 1)
    monkeypatch.setattr(array_record_match_metric, "_MAX_SPARSE_EDGES", 6)
    rules = [
        ExtractFieldTestRule(
            field_path=f"holdings[{i}].coupon",
            evidence=[
                FieldEvidence(value=i, min=0, max=5, page=i + 1, bbox=_L1),
                FieldEvidence(value=i, min=0, max=3),
            ],
        )
        for i in range(3)
    ]
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"coupon": i} for i in range(3)]},
        {"holdings": [{"coupon": i} for i in range(3)]},
        rules,
        [{"field_path": f"holdings[{i}].coupon", "page": 3 - i, "bbox": _L1} for i in range(3)],
        _schema(),
    )
    assert _val(metrics, "extract_unified_grounded_f1") == 1.0


@pytest.mark.parametrize("ordered", [True, False])
def test_overlapping_ranges_cannot_outweigh_two_distinct_cells(ordered: bool) -> None:
    rules = [
        ExtractFieldTestRule(
            field_path="holdings[0].coupon",
            evidence=[
                FieldEvidence(value=2, min=1, max=3),
                FieldEvidence(value=3, min=2, max=4),
                FieldEvidence(value=3),
            ],
        ),
    ]
    if ordered:
        rules.append(ExtractFieldTestRule(field_path="holdings", structural="ordered"))
    metrics = compute_unified_evidence_metrics(
        {"holdings": [{"coupon": 2, "security": "A"}]},
        {"holdings": [{"coupon": 3, "security": "B"}, {"coupon": 4, "security": "A"}]},
        rules,
        data_schema=_schema(),
    )
    assert _val(metrics, "extract_unified_value_f1") == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", [None, 100])
def test_equal_endpoints_preserve_exact_reading_grounding(value: int | None) -> None:
    # A single located answer supports the field's other unlocated exact answers.
    rule = ExtractFieldTestRule(
        field_path="total",
        evidence=[FieldEvidence(value=value, min=100, max=100, page=1, bbox=_L1)],
    )
    for prediction in (50, 100, 101):
        metrics = compute_unified_evidence_metrics(
            {"total": 50},
            {"total": prediction},
            [rule],
            [{"field_path": "total", "page": 1, "bbox": _L1}],
        )
        for metric in ("value", "page", "grounded"):
            assert _val(metrics, f"extract_unified_{metric}_f1") == float(prediction in (50, 100))


def test_point_bound_keeps_large_exact_table_within_sparse_edge_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unified_evidence_metric, "_GROUNDED_MAX_CELLS", 1)
    monkeypatch.setattr(array_record_match_metric, "_MAX_RESIDUAL_ASSIGNMENT_CELLS", 1)
    monkeypatch.setattr(array_record_match_metric, "_MAX_SPARSE_EDGES", 10)
    rows = [{"security": str(i), "coupon": i % 2} for i in range(4)]
    metrics = compute_unified_evidence_metrics(
        {"holdings": rows},
        {"holdings": rows[::-1]},
        [ExtractFieldTestRule(field_path="holdings[0].coupon", evidence=[FieldEvidence(value=0, min=0, max=0)])],
        data_schema=_schema(),
    )
    assert _val(metrics, "extract_unified_value_f1") == 1.0


def test_one_sided_range_without_value_is_not_shared_with_other_readings() -> None:
    rule = ExtractFieldTestRule(
        field_path="total",
        evidence=[FieldEvidence(max=-1, page=1, bbox=_L1), FieldEvidence(min=1, page=2, bbox=_L1)],
    )
    for prediction, grounded in [(-1, True), (0, False), (1, False)]:
        metrics = compute_unified_evidence_metrics(
            {"total": 0},
            {"total": prediction},
            [rule],
            [{"field_path": "total", "page": 1, "bbox": _L1}],
        )
        assert _val(metrics, "extract_unified_value_f1") == 1.0
        assert _val(metrics, "extract_unified_grounded_f1") == float(grounded)
