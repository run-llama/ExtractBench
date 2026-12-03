"""Tests for ExtractBench-2 Phase 0 schema contracts, decomposed metrics, and paired bootstrap report."""

from __future__ import annotations

import pytest

from extract_bench.analysis.eb2_report import (
    compare_by_slice,
    compare_eb2_runs,
    format_eb2_comparison_md,
    infer_doc_tags,
    paired_bootstrap_ci,
    summarize_by_slice,
    summarize_eb2_docs,
)
from extract_bench.evaluation.metrics.extract.unified_evidence_metric import (
    compute_unified_evidence_metrics,
)
from extract_bench.test_cases.schema import ExtractFieldTestRule


def _by_name(metrics) -> dict[str, float]:
    return {m.metric_name: m.value for m in metrics}


def test_accepted_values_passes_adjudicated_alternatives() -> None:
    schema = {
        "type": "object",
        "properties": {"currency": {"type": "string"}, "amount": {"type": "number"}},
    }
    rules = [
        ExtractFieldTestRule(field_path="currency", expected_value="USD", accepted_values=["US Dollars", "$"]),
        ExtractFieldTestRule(field_path="amount", expected_value=100.0),
    ]
    res = _by_name(
        compute_unified_evidence_metrics(
            {"currency": "USD", "amount": 100.0},
            {"currency": "US Dollars", "amount": 100.0},
            rules,
            data_schema=schema,
            include_eb2_diagnostics=True,
        )
    )
    assert res["extract_unified_value_f1"] == pytest.approx(1.0)
    assert res["extract_unified_value_zero_error"] == pytest.approx(1.0)
    assert res["extract_unified_value_wrong_rate"] == pytest.approx(0.0)


def test_eb2_diagnostics_are_opt_in_by_default() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    default_names = set(
        _by_name(compute_unified_evidence_metrics({"a": "x"}, {"a": "y"}, [], data_schema=schema))
    )
    assert default_names == {
        "extract_unified_value_precision",
        "extract_unified_value_recall",
        "extract_unified_value_f1",
    }


def test_text_fuzzy_normalizer_matches_long_strings_and_rejects_short_codes() -> None:
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}, "code": {"type": "string"}},
    }
    rules = [
        ExtractFieldTestRule(
            field_path="summary",
            expected_value="Net revenue increased due to strong enterprise cloud demand",
            normalizers=["text_fuzzy"],
        ),
        ExtractFieldTestRule(
            field_path="code",
            expected_value="AB 12",
            normalizers=["text_fuzzy"],
        ),
    ]
    # 8/9 tokens overlap -> F1 = 16/17 = 0.94 >= 0.85; short code (<3 tokens) must NOT fuzzy-match
    res = _by_name(
        compute_unified_evidence_metrics(
            {
                "summary": "Net revenue increased due to strong enterprise cloud demand",
                "code": "AB 12",
            },
            {
                "summary": "Net revenue increased due to strong enterprise cloud demand growth",
                "code": "AB 13",
            },
            rules,
            data_schema=schema,
            include_eb2_diagnostics=True,
        )
    )
    assert res["extract_unified_value_f1"] == pytest.approx(0.5)
    assert res["extract_unified_value_wrong_rate"] == pytest.approx(0.5)


def test_decomposed_error_rates_and_null_semantics() -> None:
    schema = {
        "type": "object",
        "properties": {
            "a_correct": {"type": "string"},
            "b_omitted": {"type": ["string", "null"]},
            "c_wrong": {"type": "string"},
            "d_must_empty": {"type": ["string", "null"]},
            "e_not_applicable": {"type": ["string", "null"]},
        },
    }
    rules = [
        ExtractFieldTestRule(field_path="d_must_empty", expected_value=None, null_semantics="must_be_empty"),
        ExtractFieldTestRule(field_path="e_not_applicable", expected_value=None, null_semantics="not_applicable"),
    ]
    expected = {
        "a_correct": "ok",
        "b_omitted": "present",
        "c_wrong": "gold",
        "d_must_empty": None,
        "e_not_applicable": None,
    }
    actual = {
        "a_correct": "ok",
        "b_omitted": None,
        "c_wrong": "other",
        "d_must_empty": "hallucinated",
        "e_not_applicable": "N/A",
        "extra_key": "invented",
    }
    res = _by_name(
        compute_unified_evidence_metrics(
            expected, actual, rules, data_schema=schema, include_eb2_diagnostics=True
        )
    )
    # expected=5, predicted=6: 1 correct, 1 omitted, 1 wrong, 1 overfilled (d_must_empty), 1 extra (extra_key)
    assert res["extract_unified_value_zero_error"] == pytest.approx(0.0)
    assert res["extract_unified_value_omission_rate"] == pytest.approx(1 / 5)
    assert res["extract_unified_value_wrong_rate"] == pytest.approx(1 / 5)
    # e_not_applicable is excluded from hallucination count; d_must_empty + extra_key = 2 / 6
    assert res["extract_unified_value_hallucination_rate"] == pytest.approx(2 / 6)


def test_array_integrity_metrics() -> None:
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                },
            }
        },
    }
    expected = {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}, {"sku": "C", "qty": 3}]}
    actual = {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 99}]}
    res = _by_name(
        compute_unified_evidence_metrics(
            expected, actual, [], data_schema=schema, include_eb2_diagnostics=True
        )
    )
    # 2 of 3 gold rows share at least one matching cell (A and B); row count 2 != 3
    assert res["extract_unified_value_array_row_recall"] == pytest.approx(2 / 3)
    assert res["extract_unified_value_array_count_exact"] == pytest.approx(0.0)
    assert res["extract_unified_value_omission_rate"] == pytest.approx(2 / 6)
    assert res["extract_unified_value_wrong_rate"] == pytest.approx(1 / 6)


def test_paired_bootstrap_and_report() -> None:
    a = [0.70, 0.72, 0.68, 0.75, 0.71] * 20
    b = [x + 0.05 for x in a]
    delta = paired_bootstrap_ci(a, b, n_resamples=2000, seed=42)
    assert delta.diff == pytest.approx(0.05)
    assert delta.significant is True
    assert delta.ci_low > 0.0

    base_docs = {f"d{i}": {"parsed": True, "metrics": {"extract_unified_value_f1": a[i], "extract_unified_value_zero_error": 0.0}} for i in range(len(a))}
    cand_docs = {f"d{i}": {"parsed": True, "metrics": {"extract_unified_value_f1": b[i], "extract_unified_value_zero_error": 1.0}} for i in range(len(b))}
    comp = compare_eb2_runs(base_docs, cand_docs, n_resamples=1000, seed=42)
    assert comp["shared_documents"] == 100
    assert comp["underpowered"] is False
    assert comp["deltas"]["value_f1"]["significant"] is True
    md = format_eb2_comparison_md(comp, baseline_name="base", candidate_name="sft")
    assert "value_f1" in md and "zero_error_rate" in md
    assert summarize_eb2_docs(list(base_docs.values()))["parse_failure_rate"] == 0.0


def test_wrong_subkinds_and_overfill_vs_extra() -> None:
    schema = {
        "type": "object",
        "properties": {
            "fmt": {"type": "string"},
            "num": {"type": "number"},
            "part": {"type": "string"},
            "ocr": {"type": "string"},
            "other": {"type": "string"},
            "empty": {"type": ["string", "null"]},
        },
    }
    expected = {
        "fmt": "ABC-123",
        "num": 100.0,
        "part": "Acme Corporation Ltd",
        "ocr": "Jonathan Smith",
        "other": "Chicago",
        "empty": None,
    }
    actual = {
        "fmt": "abc 123",  # wrong_format
        "num": -100.0,  # wrong_number
        "part": "Acme Corporation",  # wrong_partial
        "ocr": "Jonathon Smith",  # wrong_misread
        "other": "Seattle",  # wrong_other
        "empty": "invented",  # overfill
        "bonus": "extra",  # extra
        "omitted_in_gold_null": None,  # explicit null on gold-omitted key: must NOT count as v_extra
    }
    res = _by_name(
        compute_unified_evidence_metrics(expected, actual, [], data_schema=schema, include_eb2_diagnostics=True)
    )
    assert res["extract_unified_value_wrong_format_rate"] == pytest.approx(1 / 6)
    assert res["extract_unified_value_wrong_number_rate"] == pytest.approx(1 / 6)
    assert res["extract_unified_value_wrong_partial_rate"] == pytest.approx(1 / 6)
    assert res["extract_unified_value_wrong_misread_rate"] == pytest.approx(1 / 6)
    assert res["extract_unified_value_wrong_other_rate"] == pytest.approx(1 / 6)
    assert res["extract_unified_value_overfill_rate"] == pytest.approx(1 / 8)
    assert res["extract_unified_value_extra_rate"] == pytest.approx(1 / 8)


def test_infer_doc_tags_and_slicing() -> None:
    en_tags = infer_doc_tags({"name": "Acme Corp", "items": [{"sku": "A", "qty": 1}]}, pages=3)
    assert en_tags == {"language": "en", "schema_size": "<=20", "structure": "arrays", "page_band": "2-5p"}

    cjk_tags = infer_doc_tags({"company": "株式会社テスト", "total": 500}, pages=1)
    assert cjk_tags["language"] == "cjk"
    assert cjk_tags["structure"] == "flat"
    assert cjk_tags["page_band"] == "1p"

    docs_a = {
        "d1": {"parsed": True, "tags": en_tags, "metrics": {"extract_unified_value_f1": 0.8}},
        "d2": {"parsed": True, "tags": cjk_tags, "metrics": {"extract_unified_value_f1": 0.4}},
    }
    docs_b = {
        "d1": {"parsed": True, "tags": en_tags, "metrics": {"extract_unified_value_f1": 0.85}},
        "d2": {"parsed": True, "tags": cjk_tags, "metrics": {"extract_unified_value_f1": 0.7}},
    }
    by_lang = summarize_by_slice(list(docs_a.values()), "language")
    assert by_lang["en"]["value_f1"] == pytest.approx(0.8)
    assert by_lang["cjk"]["value_f1"] == pytest.approx(0.4)
    comp = compare_by_slice(docs_a, docs_b, "language", n_resamples=200, seed=0)
    assert comp["cjk"]["deltas"]["value_f1"]["diff"] == pytest.approx(0.3)


def test_rouge_l_normalizer_and_safety_guards() -> None:
    schema = {
        "type": "object",
        "properties": {
            "law": {"type": "string"},
            "agency": {"type": "string"},
            "uni_jp": {"type": "string"},
            "dose": {"type": "string"},
            "status": {"type": "string"},
        },
    }
    rules = [
        ExtractFieldTestRule(field_path=k, normalizers=["rouge_l"])
        for k in ("law", "agency", "uni_jp", "dose", "status")
    ]
    expected = {
        "law": "Laws of the State of California and applicable U.S. federal laws",
        "agency": "Environmental Protection Agency",
        "uni_jp": "東都工科大学",
        "dose": "5 mg — 1 comprimé le matin",
        "status": "Compliant with safety standards",
    }
    actual = {
        "law": "State of California and applicable U.S. federal laws",  # pass: ROUGE-L ~0.90
        "agency": "Environmental Protection Agency (EPA)",  # pass: ROUGE-L 0.86
        "uni_jp": "東都工科大学 情報工学部",  # pass: CJK char ROUGE-L 12/17=0.71
        "dose": "20 mg — 1 comprimé le matin",  # FAIL: number guard (5 != 20)
        "status": "Not compliant with safety standards",  # FAIL: negation guard
    }
    res = _by_name(
        compute_unified_evidence_metrics(expected, actual, rules, data_schema=schema, include_eb2_diagnostics=True)
    )
    assert res["extract_unified_value_f1"] == pytest.approx(3 / 5)


def test_lenient_date_year_omitted_and_prefix() -> None:
    schema = {
        "type": "object",
        "properties": {
            "tx_date": {"type": "string"},
            "eff_date": {"type": "string"},
            "wrong_year": {"type": "string"},
        },
    }
    rules = [
        ExtractFieldTestRule(field_path=k, normalizers=["lenient_date"])
        for k in ("tx_date", "eff_date", "wrong_year")
    ]
    expected = {"tx_date": "08/03", "eff_date": "December 2, 2026", "wrong_year": "2024-08-03"}
    actual = {"tx_date": "2025-08-03", "eff_date": "Effective December 2, 2026", "wrong_year": "2025-08-03"}
    res = _by_name(
        compute_unified_evidence_metrics(expected, actual, rules, data_schema=schema, include_eb2_diagnostics=True)
    )
    assert res["extract_unified_value_f1"] == pytest.approx(2 / 3)


