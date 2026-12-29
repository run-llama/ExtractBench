"""Evidence sidecar shared by coding-agent extract providers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from extract_bench.schemas.extract_output import FieldCitation

LocationMode = Literal["none", "page", "page+bbox"]


class LocationModeValues:
    NONE: LocationMode = "none"
    PAGE: LocationMode = "page"
    BOX: LocationMode = "page+bbox"

    @classmethod
    def all_values(cls) -> tuple[LocationMode, ...]:
        return cls.NONE, cls.PAGE, cls.BOX


@dataclass(frozen=True)
class AgentEvidence:
    """Requested metadata per value. An agent may return any subset, with boxes tied to pages."""

    location: LocationMode = LocationModeValues.BOX
    confidence: bool = False

    @property
    def enabled(self) -> bool:
        return self.location != LocationModeValues.NONE or self.confidence


_DEFAULT_EVIDENCE = AgentEvidence()


@dataclass
class EvidenceStats:
    cells: int = 0
    with_page: int = 0
    with_bbox: int = 0
    malformed_bbox: int = 0
    with_confidence: int = 0
    malformed_confidence: int = 0
    unwrapped_cells: int = 0
    cells_with_extra_keys: int = 0
    dropped_entries: int = 0
    envelope_missing_data: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "cells": self.cells,
            "with_page": self.with_page,
            "with_bbox": self.with_bbox,
            "malformed_bbox": self.malformed_bbox,
            "with_confidence": self.with_confidence,
            "malformed_confidence": self.malformed_confidence,
            "unwrapped_cells": self.unwrapped_cells,
            "cells_with_extra_keys": self.cells_with_extra_keys,
            "dropped_entries": self.dropped_entries,
            "envelope_missing_data": self.envelope_missing_data,
        }


def agent_evidence_instruction(
    citations_filename: str = "citations.json", *, mode: AgentEvidence = _DEFAULT_EVIDENCE
) -> str:
    if not mode.enabled:
        return ""
    if mode.location == LocationModeValues.BOX:
        keys = '"field_path", "page" and "bbox"'
    elif mode.location == LocationModeValues.PAGE:
        keys = '"field_path" and "page"'
    else:
        keys = '"field_path" and "confidence"'
    rule = (
        f"- Also write ./{citations_filename}: a JSON array of evidence objects, "
        f"one per non-null value you extracted, each with the keys {keys}.\n"
        '  - "field_path" is the dotted path of the field in your output.json, '
        "with a bracketed index for array rows: `invoice_number`, "
        "`line_items[0].amount`.\n"
    )
    if mode.location != LocationModeValues.NONE:
        rule += '  - "page" is the 1-indexed page the value was read from.\n'
    if mode.location == LocationModeValues.BOX:
        rule += (
            '  - "bbox" is [x, y, width, height] as fractions of that page\'s '
            "width and height in [0, 1], origin at the TOP-LEFT corner of the "
            "page.\n"
            "  - Box the value itself -- the filled-in text, number, or checkbox "
            "mark -- not the surrounding row, label, or form section.\n"
            "  - You may use any tool available to locate values on the page "
            "(e.g. a PDF text-extraction library that reports word rectangles, or "
            "reading the rendered page yourself). Convert PDF-space rectangles to "
            "the top-left-origin fractions above before writing them.\n"
        )
    if mode.location != LocationModeValues.NONE:
        rule += "  - Omit a field entirely rather than guessing a location for it."
        if mode.confidence:
            rule += "\n"
    if mode.confidence:
        rule += (
            '  - Include a "confidence" score between 0 and 1 for each extracted value, '
            "representing your estimated probability that the value is correct."
        )
        if mode.location != LocationModeValues.NONE:
            rule += " Provide confidence even when its location is unknown."
        rule += (
            ' For each explicit null in output.json, include an entry with only "field_path" '
            'and "confidence" that null is correct.'
        )
    return rule


def read_agent_citations_file(citations_path: Path) -> Any:
    if not citations_path.exists():
        return None
    try:
        return json.loads(citations_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def citations_from_agent_file(
    entries: Any, *, source: str = "agent_evidence", mode: AgentEvidence = _DEFAULT_EVIDENCE
) -> tuple[list[FieldCitation], EvidenceStats]:
    stats = EvidenceStats()
    citations: list[FieldCitation] = []
    if not isinstance(entries, list):
        return citations, stats

    for entry in entries:
        if not isinstance(entry, dict):
            stats.dropped_entries += 1
            continue
        field_path = entry.get("field_path") or entry.get("path")
        if not isinstance(field_path, str) or not field_path:
            stats.dropped_entries += 1
            continue
        stats.cells += 1
        confidence = None
        if mode.confidence and "confidence" in entry:
            score = entry["confidence"]
            if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
                confidence = float(score)
                stats.with_confidence += 1
            else:
                stats.malformed_confidence += 1

        page = _coerce_page(entry.get("page")) if mode.location != LocationModeValues.NONE else None
        if page is None and confidence is None:
            continue
        bbox = None
        if page is not None:
            stats.with_page += 1
            if mode.location == LocationModeValues.BOX:
                bbox, malformed = _normalize_bbox(entry.get("bbox"))
                if malformed:
                    stats.malformed_bbox += 1
                if bbox is not None:
                    stats.with_bbox += 1
        reference_text = entry.get("value") if isinstance(entry.get("value"), str) else None
        citations.append(
            FieldCitation(
                field_path=field_path,
                page=page,
                confidence=confidence,
                bbox=bbox,
                reference_text=reference_text,
                source=source,
            )
        )
    return citations, stats


def _normalize_bbox(raw: Any) -> tuple[list[float] | None, bool]:
    if raw is None:
        return None, False
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None, True
    try:
        x, y, width, height = (float(v) for v in raw[:4])
    except (TypeError, ValueError, OverflowError):
        return None, True
    if not (0 < width <= 1.02 and 0 < height <= 1.02):
        return None, True
    if not (-0.02 <= x <= 1.02 and -0.02 <= y <= 1.02):
        return None, True

    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    width = min(width, 1.0 - x)
    height = min(height, 1.0 - y)
    if width <= 0 or height <= 0:
        return None, True
    return [round(x, 6), round(y, 6), round(width, 6), round(height, 6)], False


def _coerce_page(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, float) and not raw.is_integer():
        return None
    try:
        page = int(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return page if page >= 1 else None
