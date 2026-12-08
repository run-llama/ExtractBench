"""Parsing identity keys for array alignment."""

from __future__ import annotations

from extract_bench.evaluation.metrics.field_grounding.evidence_comparator import (
    parse_match_by_keys,
)


class TestParseMatchByKeys:
    def test_single_key(self):
        assert parse_match_by_keys("sku") == ["sku"]

    def test_multi_key_with_whitespace(self):
        assert parse_match_by_keys("cusip, title_of_class ,put_call") == [
            "cusip",
            "title_of_class",
            "put_call",
        ]

    def test_empty_spec(self):
        assert parse_match_by_keys(" , ") == []
