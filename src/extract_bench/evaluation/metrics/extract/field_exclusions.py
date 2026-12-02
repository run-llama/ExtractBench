"""Project explicit evaluation exclusions without changing extraction requests."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from extract_bench.evaluation.metrics.extract.array_record_match_metric import unwrap_value
from extract_bench.inference.providers.extract.table_codegen.schema_utils import resolve_refs
from extract_bench.test_cases.schema import ExtractFieldTestRule

_SCHEMA_PATH = re.compile(r"[^.\[\]]+(?:\[\])?(?:\.[^.\[\]]+(?:\[\])?)*")
_INDEX = re.compile(r"\[\d+\]")


def project_evaluation_fields(
    expected: Any,
    actual: Any,
    schema: dict[str, Any] | None,
    rules: Sequence[ExtractFieldTestRule],
) -> tuple[Any, Any, dict[str, Any] | None, list[ExtractFieldTestRule]]:
    """Remove excluded schema paths from scoring copies before row alignment.

    Exclusions use schema paths such as ``records[].confidence``, applying to
    every reference and prediction row, including unmatched rows. Concrete
    array indices are deliberately rejected: exclusions describe fields, not
    selected records. Original requests, predictions and references stay intact.
    """
    excluded = {rule.field_path for rule in rules if rule.exclude_from_metrics}
    if len(excluded) == 0:
        return expected, actual, schema, list(rules)
    for path in excluded:
        if _SCHEMA_PATH.fullmatch(path) is None:
            raise ValueError(f"Evaluation exclusion needs a schema path with [] array steps: {path!r}")
    if schema is None:
        raise ValueError("Evaluation field exclusions require a data schema")

    visited: set[str] = set()
    removed = set(excluded)

    def prune_schema(node: Mapping[str, Any], path: str) -> dict[str, Any] | None:
        if path in excluded:
            visited.add(path)
            return None
        out = dict(node)
        properties = node.get("properties")
        if isinstance(properties, Mapping):
            kept = {}
            for key, child in properties.items():
                child_path = f"{path}.{key}" if len(path) > 0 else key
                revised = prune_schema(child, child_path)
                if revised is None:
                    removed.add(child_path)
                else:
                    kept[key] = revised
            out["properties"] = kept
            if "required" in out:
                out["required"] = [key for key in out["required"] if key in kept]
            if len(properties) > 0 and len(kept) == 0:
                return None
        items = node.get("items")
        if isinstance(items, Mapping):
            revised = prune_schema(items, path + "[]")
            if revised is None:
                return None
            out["items"] = revised
        for keyword in ("anyOf", "oneOf", "allOf"):
            if keyword in node:
                branches = [prune_schema(child, path) for child in node[keyword]]
                out[keyword] = [child for child in branches if child is not None]
                if len(out[keyword]) == 0 or (
                    any(child is None for child in branches)
                    and all(child.get("type") == "null" for child in out[keyword])
                ):
                    return None
        return out

    projected_schema = prune_schema(resolve_refs(schema), "")
    if visited != excluded:
        raise ValueError(f"Evaluation exclusion paths missing from schema: {sorted(excluded - visited)}")
    if projected_schema is None:
        return {}, {}, {}, []

    def prune_value(value: Any, path: str) -> Any:
        if isinstance(value, Mapping):
            result = {}
            for key, child in value.items():
                child_path = f"{path}.{key}" if len(path) > 0 else key
                if child_path not in removed:
                    result[key] = prune_value(child, child_path)
            return result
        if isinstance(value, list):
            return [prune_value(child, path + "[]") for child in value]
        return value

    def retained(rule: ExtractFieldTestRule) -> bool:
        path = _INDEX.sub("[]", rule.field_path)
        return not any(
            path == prefix or path.startswith(prefix + ".") or path.startswith(prefix + "[]") for prefix in removed
        )

    return (
        prune_value(unwrap_value(expected), ""),
        prune_value(unwrap_value(actual), ""),
        projected_schema,
        [rule for rule in rules if retained(rule)],
    )
