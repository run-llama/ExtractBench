"""Field value comparison and normalization for row identity keys."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import date, datetime
from typing import Any

from dateutil import parser as date_parser
from rapidfuzz.distance import JaroWinkler

from extract_bench.evaluation.metrics.field_grounding.core import ValueComparison
from extract_bench.test_cases.schema import ComparatorSpec

_DEFAULT_COMPARATOR = "case_insensitive"
_STRING_THRESHOLD = 0.90


def compare_evidence_value(
    expected: Any,
    actual: Any,
    comparator: ComparatorSpec | None = None,
) -> ValueComparison:
    """Compare one expected evidence value against one prediction."""
    spec = comparator or _DEFAULT_COMPARATOR
    if isinstance(spec, dict):
        return _compare_object(expected, actual, spec)
    return _compare_scalar(expected, actual, spec)


def _compare_object(expected: Any, actual: Any, comparator: dict[str, str]) -> ValueComparison:
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return ValueComparison(False, 0.0, "object", "object_type_mismatch")
    if not comparator:
        return ValueComparison(True, 1.0, "object", "pass")

    scores: list[float] = []
    for key, key_comparator in comparator.items():
        if key not in expected:
            continue
        if key not in actual:
            return ValueComparison(False, 0.0, "object", f"missing_key:{key}")
        comparison = compare_evidence_value(expected[key], actual[key], key_comparator)
        if not comparison.passed:
            return ValueComparison(False, comparison.score, f"object.{key_comparator}", f"{key}:{comparison.reason}")
        scores.append(comparison.score)
    score = sum(scores) / len(scores) if scores else 1.0
    return ValueComparison(True, score, "object", "pass")


def _compare_scalar(expected: Any, actual: Any, comparator: str) -> ValueComparison:
    name = comparator.casefold().strip()
    if expected is None:
        passed = actual is None or _normalized_text(actual) == ""
        return ValueComparison(passed, 1.0 if passed else 0.0, "null", "pass" if passed else "non_null_actual")

    if name in {"exact", "identity"}:
        return _exact(expected, actual)
    if name in {"case_insensitive", "enum", "name", "address"}:
        return _case_insensitive(expected, actual, mode=name)
    if name in {"string_substring", "substring", "contains"}:
        return _substring(expected, actual)
    if name in {"number", "number_with_unit", "currency"}:
        return _number(expected, actual, mode=name)
    if name == "date":
        return _date(expected, actual)
    if name == "phone":
        return _phone(expected, actual)
    if name == "boolean":
        return _boolean(expected, actual)

    return ValueComparison(False, 0.0, name or "unknown", f"unknown_comparator:{comparator}")


def _exact(expected: Any, actual: Any) -> ValueComparison:
    if isinstance(expected, str) or isinstance(actual, str):
        passed = _collapse_ws(str(expected)) == _collapse_ws("" if actual is None else str(actual))
    else:
        passed = expected == actual
    return ValueComparison(passed, 1.0 if passed else 0.0, "exact", "pass" if passed else "exact_mismatch")


def _case_insensitive(expected: Any, actual: Any, *, mode: str) -> ValueComparison:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return _number(expected, actual, mode="number")
    if isinstance(expected, bool):
        return _boolean(expected, actual)
    expected_norm = _normalized_text(expected)
    actual_norm = _normalized_text(actual)
    passed = expected_norm == actual_norm
    score = 1.0 if passed else float(JaroWinkler.normalized_similarity(expected_norm, actual_norm))
    if not passed and score >= _STRING_THRESHOLD:
        return ValueComparison(True, score, mode, "pass")
    return ValueComparison(passed, score, mode, "pass" if passed else "case_insensitive_mismatch")


def _substring(expected: Any, actual: Any) -> ValueComparison:
    expected_norm = _normalized_text(expected)
    actual_norm = _normalized_text(actual)
    passed = bool(expected_norm) and (expected_norm in actual_norm or actual_norm in expected_norm)
    score = 1.0 if passed else float(JaroWinkler.normalized_similarity(expected_norm, actual_norm))
    return ValueComparison(passed, score, "string_substring", "pass" if passed else "substring_mismatch")


def _number(expected: Any, actual: Any, *, mode: str) -> ValueComparison:
    expected_num = _parse_number(expected)
    actual_num = _parse_number(actual)
    passed = (
        expected_num is not None
        and actual_num is not None
        and math.isclose(
            expected_num,
            actual_num,
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
    )
    return ValueComparison(passed, 1.0 if passed else 0.0, mode, "pass" if passed else "number_mismatch")


def _date(expected: Any, actual: Any) -> ValueComparison:
    expected_date = _parse_date(expected)
    actual_date = _parse_date(actual)
    passed = expected_date is not None and actual_date is not None and expected_date == actual_date
    return ValueComparison(passed, 1.0 if passed else 0.0, "date", "pass" if passed else "date_mismatch")


def _phone(expected: Any, actual: Any) -> ValueComparison:
    expected_digits = re.sub(r"\D+", "", "" if expected is None else str(expected))
    actual_digits = re.sub(r"\D+", "", "" if actual is None else str(actual))
    if len(expected_digits) >= 10 and len(actual_digits) >= 10:
        passed = expected_digits[-10:] == actual_digits[-10:]
    else:
        passed = expected_digits == actual_digits and bool(expected_digits)
    return ValueComparison(passed, 1.0 if passed else 0.0, "phone", "pass" if passed else "phone_mismatch")


def _boolean(expected: Any, actual: Any) -> ValueComparison:
    expected_bool = _parse_bool(expected)
    actual_bool = _parse_bool(actual)
    passed = expected_bool is not None and actual_bool is not None and expected_bool is actual_bool
    return ValueComparison(passed, 1.0 if passed else 0.0, "boolean", "pass" if passed else "boolean_mismatch")


def parse_match_by_keys(key_spec: str) -> list[str]:
    """Split a ``match_by:`` key spec into identity keys.

    The GT builder emits composite identities as a comma-joined list
    (``match_by:cusip,title_of_class``).
    """
    return [key.strip() for key in key_spec.split(",") if key.strip()]


def _parse_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    negative = bool(re.search(r"\([^)]*\)", text))
    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not match:
        return None
    try:
        number = float(match.group(0).replace(",", ""))
    except ValueError:
        return None
    return -abs(number) if negative else number


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    try:
        parsed: datetime = date_parser.parse(str(value), fuzzy=True)
        return parsed.date()
    except (ValueError, OverflowError, TypeError):
        return None


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = _normalized_text(value)
    if text in {"true", "yes", "y", "1", "checked", "x"}:
        return True
    if text in {"false", "no", "n", "0", "unchecked", ""}:
        return False
    return None


def _normalized_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.casefold().split())


def _collapse_ws(value: str) -> str:
    return " ".join(value.split())


def stable_value_key(value: Any) -> str:
    """Normalize scalar and structured values for row alignment."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{stable_value_key(value[key])}" for key in sorted(value)) + "}"
    if isinstance(value, list):
        return "[" + ",".join(stable_value_key(item) for item in value) + "]"
    return _normalized_text(value)
