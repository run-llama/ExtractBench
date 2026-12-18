"""Tests for extract_field_paths module."""

from __future__ import annotations

import pytest

from extract_bench.test_cases.extract_field_paths import (
    get_path,
    parse_field_path,
    set_path,
)

# -----------------------------------------------------------------------------
# parse_field_path
# -----------------------------------------------------------------------------


def test_parse_simple_key() -> None:
    assert parse_field_path("a") == ["a"]


def test_parse_dotted_keys() -> None:
    assert parse_field_path("a.b") == ["a", "b"]


def test_parse_array_index() -> None:
    assert parse_field_path("a[0]") == ["a", 0]


def test_parse_array_then_key() -> None:
    assert parse_field_path("a[0].b") == ["a", 0, "b"]


def test_parse_nested_arrays() -> None:
    assert parse_field_path("a[0][1]") == ["a", 0, 1]


def test_parse_complex_path() -> None:
    assert parse_field_path("line_items[0].subitems[2].description") == [
        "line_items",
        0,
        "subitems",
        2,
        "description",
    ]


def test_parse_empty_raises() -> None:
    with pytest.raises(ValueError):
        parse_field_path("")


# -----------------------------------------------------------------------------
# set_path
# -----------------------------------------------------------------------------


def test_set_path_simple_key() -> None:
    target: dict = {}
    set_path(target, ["a"], 1)
    assert target == {"a": 1}


def test_set_path_nested_keys() -> None:
    target: dict = {}
    set_path(target, ["a", "b", "c"], 42)
    assert target == {"a": {"b": {"c": 42}}}


def test_set_path_array_element() -> None:
    target: dict = {}
    set_path(target, ["a", 0, "b"], "hi")
    assert target == {"a": [{"b": "hi"}]}


def test_set_path_auto_pads_with_none() -> None:
    target: dict = {}
    set_path(target, ["a", 3, "b"], "x")
    assert target == {"a": [None, None, None, {"b": "x"}]}


def test_set_path_does_not_clobber_siblings() -> None:
    target: dict = {}
    set_path(target, ["a", "x"], 1)
    set_path(target, ["a", "y"], 2)
    assert target == {"a": {"x": 1, "y": 2}}


def test_set_path_does_not_clobber_array_siblings() -> None:
    target: dict = {}
    set_path(target, ["items", 0, "name"], "A")
    set_path(target, ["items", 1, "name"], "B")
    assert target == {"items": [{"name": "A"}, {"name": "B"}]}


def test_set_path_type_mismatch_raises() -> None:
    target: dict = {"a": "scalar"}
    with pytest.raises(TypeError):
        set_path(target, ["a", "b"], 1)


def test_set_path_type_mismatch_int_into_dict_raises() -> None:
    target: dict = {"a": {"not_a_list": 1}}
    with pytest.raises(TypeError):
        set_path(target, ["a", 0], "x")


# -----------------------------------------------------------------------------
# get_path
# -----------------------------------------------------------------------------


def test_get_path_found() -> None:
    source = {"a": {"b": [10, 20, 30]}}
    assert get_path(source, ["a", "b", 1]) == 20


def test_get_path_missing_returns_default() -> None:
    source: dict = {"a": {}}
    assert get_path(source, ["a", "b", "c"]) is None
    assert get_path(source, ["a", "b", "c"], default="missing") == "missing"


def test_get_path_out_of_bounds_returns_default() -> None:
    source = {"a": [1, 2]}
    assert get_path(source, ["a", 5]) is None
    assert get_path(source, ["a", -1]) is None


def test_get_path_empty_tokens_returns_source() -> None:
    source = {"a": 1}
    assert get_path(source, []) == source
