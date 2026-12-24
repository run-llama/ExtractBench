"""Shared loaders for extract grounding annotations used by HTML reports.

Both the detailed report and comparison report need camelCase citation / GT
evidence payloads for PDF overlays. Callers choose payload richness via flags:
comparison keeps HTML small (bbox-only); detailed keeps text metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def load_pred_grounding_citations(
    result_data: Mapping[str, object] | None,
    *,
    require_bbox: bool = False,
    include_reference_text: bool = True,
) -> list[dict[str, Any]]:
    """Load predicted field citations from an inference result payload.

    Args:
        result_data: Parsed ``*.result.json`` (or equivalent) mapping.
        require_bbox: When True, drop page-only citations that lack a bbox.
        include_reference_text: When True, keep non-empty ``referenceText``.
    """
    if not isinstance(result_data, Mapping):
        return []
    output = result_data.get("output")
    citations = output.get("field_citations") if isinstance(output, Mapping) else None
    if not isinstance(citations, list):
        return []

    annotations: list[dict[str, Any]] = []
    for citation in citations:
        if not isinstance(citation, Mapping):
            continue
        field_path = citation.get("field_path")
        page = citation.get("page")
        raw_bbox = citation.get("bbox")
        if not field_path or page is None:
            continue
        bbox = raw_bbox if isinstance(raw_bbox, list) and len(raw_bbox) >= 4 else None
        if require_bbox and bbox is None:
            continue
        entry: dict[str, Any] = {
            "fieldPath": str(field_path),
            "page": int(page),
        }
        if bbox is not None:
            entry["bbox"] = [float(v) for v in bbox[:4]]
        if include_reference_text:
            reference_text = citation.get("reference_text")
            if isinstance(reference_text, str) and reference_text:
                entry["referenceText"] = reference_text
        annotations.append(entry)
    return annotations


def load_gt_grounding_annotations(
    test_data: Mapping[str, object] | None,
    *,
    include_verified: bool = True,
    include_quote: bool = True,
) -> list[dict[str, Any]]:
    """Load GT evidence boxes from ``_field_rules`` and legacy ``test_rules``.

    Only evidence entries with both ``page`` and a 4+ float ``bbox`` are kept.
    """
    if not isinstance(test_data, Mapping):
        return []

    annotations: list[dict[str, Any]] = []

    def _append_from_rule(field_path: str, rule: Mapping[str, Any]) -> None:
        verified = bool(rule.get("verified", False))
        entries = rule.get("evidence")
        if entries is None:
            return
        for evidence in entries:
            if not isinstance(evidence, Mapping):
                continue
            page = evidence.get("page")
            bbox = evidence.get("bbox")
            if page is None or not isinstance(bbox, list) or len(bbox) < 4:
                continue
            entry: dict[str, Any] = {
                "fieldPath": str(field_path),
                "page": int(page),
                "bbox": [float(v) for v in bbox[:4]],
            }
            if include_verified:
                entry["verified"] = verified
            if include_quote:
                entry["quote"] = evidence.get("quote")
            annotations.append(entry)

    field_rules = test_data.get("_field_rules")
    if isinstance(field_rules, Mapping):
        for field_path, rule in field_rules.items():
            if isinstance(rule, Mapping):
                _append_from_rule(str(field_path), rule)

    test_rules = test_data.get("test_rules")
    if isinstance(test_rules, list):
        for rule in test_rules:
            if not isinstance(rule, Mapping):
                continue
            rule_type = rule.get("type")
            if rule_type not in (None, "extract_field"):
                continue
            field_path = rule.get("field_path") or rule.get("id")
            if not field_path:
                continue
            _append_from_rule(str(field_path), rule)

    return annotations
