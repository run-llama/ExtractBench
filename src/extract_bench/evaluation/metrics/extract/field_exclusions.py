"""Project explicit evaluation exclusions without changing extraction requests."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, MutableSet, Sequence
from typing import Any

from extract_bench.evaluation.metrics.extract.array_record_match_metric import unwrap_value
from extract_bench.evaluation.metrics.field_grounding.evidence_comparator import parse_match_by_keys
from extract_bench.inference.providers.extract.table_codegen.schema_utils import resolve_refs, schema_properties
from extract_bench.test_cases.schema import ExtractFieldTestRule

_SCHEMA_PATH = re.compile(r"[^.\[\]]+(?:\[\])?(?:\.[^.\[\]]+(?:\[\])?)*")
_INDEX = re.compile(r"\[\d+\]")


def _has_scored_content(node: Mapping[str, Any]) -> bool:
    """Distinguish declared values from metadata and empty container shells."""
    if len(node.get("properties", {})) > 0 or isinstance(node.get("items"), Mapping):
        return True
    types = node.get("type", [])
    if isinstance(types, str):
        types = [types]
    if any(kind in ("string", "number", "integer", "boolean", "array") for kind in types):
        return True
    if node.get("const") is not None or any(value is not None for value in node.get("enum", [])):
        return True
    return any(_has_scored_content(child) for keyword in ("anyOf", "oneOf", "allOf") for child in node.get(keyword, []))


def _retained_path(path: str, removed: Collection[str]) -> bool:
    return not any(
        path == prefix or path.startswith(prefix + ".") or path.startswith(prefix + "[]") for prefix in removed
    )


def project_evaluation_fields(
    expected: Any,
    actual: Any,
    schema: dict[str, Any] | None,
    rules: Sequence[ExtractFieldTestRule],
    *,
    removed_paths: MutableSet[str] | None = None,
) -> tuple[Any, Any, dict[str, Any] | None, list[ExtractFieldTestRule]]:
    """Remove excluded schema paths from scoring copies before row alignment.

    Exclusions use schema paths such as ``records[].confidence``, applying to
    every reference and prediction row, including unmatched rows. Concrete
    array indices are deliberately rejected: exclusions describe fields, not
    selected records. Original requests, predictions and references stay intact.
    ``removed_paths`` collects discarded schema paths, including empty containers,
    so citation projection can reuse the same schema walk.
    """
    excluded = {rule.field_path for rule in rules if rule.exclude_from_metrics}
    if len(excluded) == 0:
        return expected, actual, schema, list(rules)
    for path in excluded:
        if _SCHEMA_PATH.fullmatch(path) is None:
            raise ValueError(f"Evaluation exclusion needs a schema path with [] array steps: {path!r}")
    validate_matching_exclusions(rules)
    if schema is None:
        raise ValueError("Evaluation field exclusions require a data schema")

    visited: set[str] = set()
    removed_candidates: set[str] = set()

    def prune_schema(node: Mapping[str, Any], path: str) -> dict[str, Any] | None:
        if path in excluded:
            visited.add(path)
            return None
        out = dict(node)
        changed = False
        retained_content = False
        properties = node.get("properties")
        if isinstance(properties, Mapping):
            kept = {}
            for key, child in properties.items():
                child_path = f"{path}.{key}" if len(path) > 0 else key
                revised = prune_schema(child, child_path)
                if revised is None:
                    removed_candidates.add(child_path)
                    changed = True
                else:
                    kept[key] = revised
            out["properties"] = kept
            retained_content = len(kept) > 0
        items = node.get("items")
        if isinstance(items, Mapping):
            revised = prune_schema(items, path + "[]")
            if revised is None:
                removed_candidates.add(path + "[]")
                out.pop("items")
                changed = True
            else:
                out["items"] = revised
                retained_content = True
        for keyword in ("anyOf", "oneOf", "allOf"):
            if keyword in node:
                branches = [prune_schema(child, path) for child in node[keyword]]
                kept_branches = [child for child in branches if child is not None]
                if len(kept_branches) < len(branches):
                    changed = True
                if len(kept_branches) > 0:
                    out[keyword] = kept_branches
                else:
                    out.pop(keyword)
                retained_content |= any(_has_scored_content(child) for child in kept_branches)
        # Sibling properties and combinators all contribute to the scoring
        # shape. Metadata and object shells cannot preserve an excluded container.
        if changed and not retained_content:
            removed_candidates.add(path)
            return None
        if "required" in out:
            remaining_properties = schema_properties(out)
            out["required"] = [key for key in out["required"] if key in remaining_properties]
        return out

    projected_schema = prune_schema(resolve_refs(schema), "")
    if visited != excluded:
        raise ValueError(f"Evaluation exclusion paths missing from schema: {sorted(excluded - visited)}")
    if projected_schema is None:
        if removed_paths is not None:
            removed_paths.update(excluded | removed_candidates)
        return {}, {}, {}, []

    surviving_paths: set[str] = set()

    def collect_paths(node: Mapping[str, Any], path: str) -> None:
        surviving_paths.add(path)
        for key, child in node.get("properties", {}).items():
            collect_paths(child, f"{path}.{key}" if len(path) > 0 else key)
        if isinstance(node.get("items"), Mapping):
            collect_paths(node["items"], path + "[]")
        for keyword in ("anyOf", "oneOf", "allOf"):
            for child in node.get(keyword, []):
                collect_paths(child, path)

    # A container disappears from data only when no surviving branch declares
    # it. Branch-local deletions must not remove another branch's facts.
    collect_paths(projected_schema, "")
    removed = excluded | (removed_candidates - surviving_paths)
    if removed_paths is not None:
        removed_paths.update(removed)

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

    projected_rules = []
    for rule in rules:
        path = _INDEX.sub("[]", rule.field_path)
        if not _retained_path(path, removed):
            continue
        updates: dict[str, Any] = {}
        if rule.evidence is not None:
            updates["evidence"] = [
                entry.model_copy(update={"value": prune_value(entry.value, path)}) for entry in rule.evidence
            ]
        projected_rules.append(rule.model_copy(update=updates))

    return (
        prune_value(unwrap_value(expected, data_schema=schema), ""),
        prune_value(unwrap_value(actual, data_schema=schema), ""),
        projected_schema,
        projected_rules,
    )


def project_evaluation_citations(
    actual: Any,
    schema: dict[str, Any] | None,
    rules: Sequence[ExtractFieldTestRule],
    citations: Sequence[Any],
    *,
    removed_paths: Collection[str] | None = None,
) -> list[Any]:
    """Exclude citation subtrees and translate transport-wrapper paths on copies.

    Wrapper recognition uses the original schema. Its object citation becomes
    a root confidence signal; geometry stays at the root rather than being
    promoted to individual factual fields. Reuse ``removed_paths`` from field
    projection to include containers with no surviving evaluated fields.
    """
    if removed_paths is None:
        if not any(rule.exclude_from_metrics for rule in rules):
            return list(citations)
        removed_paths = set()
        project_evaluation_fields({}, {}, schema, rules, removed_paths=removed_paths)
    if len(removed_paths) == 0:
        return list(citations)
    wrapped = unwrap_value(actual, data_schema=schema) is not actual
    projected = []
    for citation in citations:
        path = citation.get("field_path", "") if isinstance(citation, Mapping) else citation.field_path
        if wrapped:
            path = "" if path == "value" else path.removeprefix("value.")
        if not _retained_path(_INDEX.sub("[]", path), removed_paths):
            continue
        if not wrapped:
            projected.append(citation)
        elif isinstance(citation, Mapping):
            projected.append({**citation, "field_path": path})
        else:
            projected.append(citation.model_copy(update={"field_path": path}))
    return projected


def validate_matching_exclusions(
    rules: Sequence[ExtractFieldTestRule],
    identity_hints: Mapping[str, Any] | None = None,
) -> None:
    """Reject matching declarations that reference excluded fields.

    Array indexes and [] steps are normalized for comparisons with hint paths.
    An identity key overlapping an excluded subtree is invalid too: matching
    that object would depend on how its excluded children were projected.
    """
    excluded = {
        _INDEX.sub("", rule.field_path).replace("[]", ""): rule.field_path
        for rule in rules
        if rule.exclude_from_metrics
    }
    if len(excluded) == 0:
        return

    def check_key(path: str, declaration: str) -> None:
        conflicts = sorted(
            original
            for prefix, original in excluded.items()
            if path == prefix or path.startswith(prefix + ".") or prefix.startswith(path + ".")
        )
        if len(conflicts) > 0:
            raise ValueError(f"{declaration} references excluded fields: {conflicts}")

    for rule in rules:
        if rule.structural is None or not rule.structural.startswith("match_by:"):
            continue
        array_path = _INDEX.sub("", rule.field_path).replace("[]", "")
        for key in parse_match_by_keys(rule.structural.split(":", 1)[1]):
            check_key(f"{array_path}.{key}", f"match_by at {rule.field_path!r}")
    for array_path, spec in ({} if identity_hints is None else identity_hints).items():
        fields = spec["fields"] if isinstance(spec, Mapping) else spec
        fields = [fields] if isinstance(fields, str) else fields
        for key in fields:
            check_key(f"{array_path}.{key}", f"_identity_hints at {array_path!r}")
