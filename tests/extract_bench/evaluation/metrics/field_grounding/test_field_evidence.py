"""Loading field rules and normalizing evidence from both annotation formats."""

from __future__ import annotations

import pytest

from extract_bench.test_cases.schema import (
    ExtractFieldBbox,
    ExtractFieldTestRule,
    FieldEvidence,
    iter_rule_evidence,
)


class TestIterRuleEvidence:
    def test_legacy_bboxes_synthesize_evidence(self):
        rule = ExtractFieldTestRule(
            field_path="foo",
            expected_value="bar",
            bboxes=[ExtractFieldBbox(page=1, bbox=[0.1, 0.1, 0.2, 0.2])],
        )
        evidence = iter_rule_evidence(rule)
        assert len(evidence) == 1
        assert evidence[0].page == 1
        assert evidence[0].value == "bar"
        assert evidence[0].coarse is False

    def test_v02_evidence_list_returned_verbatim(self):
        rule = ExtractFieldTestRule(
            field_path="foo",
            expected_value="UNII",
            evidence=[
                FieldEvidence(page=2, bbox=[0.5, 0.5, 0.1, 0.1], value="LABEL"),
                FieldEvidence(page=3, value="UNII", coarse=True),
            ],
        )
        evidence = iter_rule_evidence(rule)
        assert len(evidence) == 2
        assert evidence[1].coarse is True
        assert evidence[1].bbox is None

    def test_empty_rule_returns_empty(self):
        rule = ExtractFieldTestRule(field_path="foo", expected_value=None)
        assert iter_rule_evidence(rule) == []


class TestLoaderDictShape:
    def test_field_rules_dict_converts_to_list(self, tmp_path):
        import json

        from extract_bench.test_cases.loader import load_test_case

        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF")
        config = {
            "_schema_version": "sample/v0.2",
            "data_schema": {"type": "object", "properties": {"foo": {"type": "string"}}},
            "expected_output": {"foo": "bar"},
            "_field_rules": {
                "foo": {
                    "expected_value": "bar",
                    "evidence": [{"page": 1, "value": "bar", "bbox": [0.1, 0.1, 0.2, 0.2]}],
                    "iou_threshold": 0.4,
                    "comparator": "exact",
                },
            },
        }
        (tmp_path / "doc.test.json").write_text(json.dumps(config))
        case = load_test_case(pdf)
        assert case is not None
        assert case.schema_version == "sample/v0.2"
        rules = case.test_rules
        assert len(rules) == 1
        rule = rules[0]
        assert rule.field_path == "foo"
        assert rule.iou_threshold == 0.4
        assert rule.comparator == "exact"
        assert rule.evidence is not None and rule.evidence[0].value == "bar"

    def test_conflict_both_shapes_errors(self, tmp_path):
        import json

        from extract_bench.test_cases.loader import load_test_case

        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF")
        config = {
            "data_schema": {"type": "object"},
            "expected_output": {},
            "_field_rules": {"foo": {"expected_value": "bar"}},
            "test_rules": [{"type": "extract_field", "field_path": "foo", "expected_value": "bar"}],
        }
        (tmp_path / "doc.test.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="cannot specify both"):
            load_test_case(pdf)

    def test_conflict_fires_even_when_test_rules_is_empty_list(self, tmp_path):
        """Empty `test_rules: []` is still presence — conflict policy must fire."""
        import json

        from extract_bench.test_cases.loader import load_test_case

        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF")
        config = {
            "data_schema": {"type": "object"},
            "expected_output": {},
            "_field_rules": {"foo": {"expected_value": "bar"}},
            "test_rules": [],
        }
        (tmp_path / "doc.test.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="cannot specify both"):
            load_test_case(pdf)
