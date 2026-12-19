"""Schema definitions for test cases."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from extract_bench.schemas.pipeline_io import InputFile


class ExtractFieldBbox(BaseModel):
    """One evidence bbox attached to an extract_field rule."""

    page: int = Field(ge=1, description="Page number (1-indexed)")
    bbox: list[float] = Field(description="Normalized bbox [x, y, w, h] in [0,1] range (COCO format)")
    source_bbox_index: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-indexed position in the original source bbox list for the "
            "underlying column. Enables lossless round-trip to the source "
            "export. Null when no source-export index is available."
        ),
    )


ComparatorSpec = str | dict[str, str]

# Canonical vocabulary for ExtractFieldTestRule.normalizers. Unknown names are
# rejected at load time: a typo'd normalizer would otherwise silently no-op in
# the metrics and the field would score strictly with no warning.
EXTRACT_FIELD_NORMALIZERS: frozenset[str] = frozenset(
    {
        "optional_terminal_punctuation",
        "punctuation_spacing",
        "case_insensitive",
        "null_equals_false",
        "phone_digits",
        "lenient_date",
    }
)


# Named grounding geometries on a FieldEvidence bbox. Headline
# extract_unified_grounded_f1 ORs every box regardless of layer. Unknown names
# are rejected at load time so a typo cannot silently create a new layer.
EVIDENCE_LAYERS: frozenset[str] = frozenset(
    {
        "word",  # tight ink of the value
        "structural",  # the enclosed form/table cell holding the value
        "checkbox",  # boolean true: the mark glyph / square only
        "checkbox_label",  # boolean true: the printed option label only
        "checkbox_with_label",  # boolean true: mark + label together
    }
)


NumericBound = StrictInt | Annotated[FiniteFloat, Field(strict=True)]


def is_finite_number(value: Any) -> bool:
    # Keep integers exact, including values too large for a float.
    return type(value) is int or (type(value) is float and math.isfinite(value))


class FieldEvidence(BaseModel):
    """One accepted location for a field's value (v0.2 evidence list entry).

    A leaf can have multiple evidence entries (the same answer printed in different
    places, or alternate canonical forms). Values may be scalars, arrays, or shallow
    objects depending on the extraction schema.
    """

    page: int | None = Field(default=None, ge=1, description="1-indexed page number; None for value-only evidence")
    bbox: list[float] | None = Field(
        default=None,
        description=("Normalized COCO [x, y, w, h] bbox; None for page-only / parent-level cites."),
    )
    quote: str | None = Field(
        default=None,
        description="Verbatim text from the parsed PDF; None when page-only.",
    )
    value: Any = Field(
        default=None,
        description="Optional schema-shaped reading. Bounds alone can specify a numeric answer.",
    )
    min: NumericBound | None = Field(default=None, description="Inclusive lower bound for this numeric reading.")
    max: NumericBound | None = Field(default=None, description="Inclusive upper bound for this numeric reading.")
    coarse: bool = Field(
        default=False,
        description=(
            "True for a coarser location: the envelope of the precise entries it "
            "encloses on its page (a value printed on several lines carries one "
            "entry per line plus their union, flagged coarse), a parent-level "
            "cite, or page-only evidence. The default envelope grounding mode "
            "grades a citation against the whole envelope, never one of its lines."
        ),
    )
    layer: str | None = Field(
        default=None,
        description=(
            "Optional named bbox geometry when the same location is annotated "
            "more than once. None = unlabeled gold. Unknown names are rejected "
            "at load time (see EVIDENCE_LAYERS)."
        ),
    )

    @property
    def scoring_value(self) -> Any:
        """Equal endpoints use exact matching, including exact-answer grounding and row alignment."""
        if self.min is not None and self.min == self.max:
            return self.min
        return self.value

    @property
    def numeric_bounds(self) -> tuple[float, float] | None:
        if self.min == self.max:
            return None
        lower = -math.inf if self.min is None else self.min
        upper = math.inf if self.max is None else self.max
        return lower, upper

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.min is None and self.max is None:
            return self
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must be less than or equal to max")
        if self.value is not None and (
            not is_finite_number(self.value)
            or (self.min is not None and self.value < self.min)
            or (self.max is not None and self.value > self.max)
        ):
            raise ValueError("An explicit value must be a finite number inside the interval")
        return self

    @field_validator("layer")
    @classmethod
    def _validate_layer(cls, value: str | None) -> str | None:
        # Keep the field typed as str, not a Literal of current layer names. A
        # Literal would export as a JSON Schema enum and freeze the layer list
        # for any consumer of the dumped schema. Load-time membership in
        # EVIDENCE_LAYERS still rejects typos; adding a layer is a set update.
        if value is None:
            return None
        if value not in EVIDENCE_LAYERS:
            raise ValueError(f"Unknown evidence layer {value!r}; supported: {sorted(EVIDENCE_LAYERS)}")
        return value


class ExtractFieldTestRule(BaseModel):
    """Self-contained extract field test: value + evidence bboxes + verified flag."""

    type: Literal["extract_field"] = "extract_field"
    id: str | None = Field(default=None, description="Optional stable identifier")
    field_path: str = Field(
        description=('Dotted + bracketed path into expected_output, e.g. "line_items[0].description".'),
    )
    expected_value: str | int | float | bool | None = Field(
        default=None,
        description="Expected primitive value for this field path",
    )
    bboxes: list[ExtractFieldBbox] = Field(
        default_factory=list,
        description="Zero or more evidence bboxes for this field (multi-line cells have multiple)",
    )
    verified: bool = Field(
        default=True,
        description=(
            "Whether the grounding has been human-verified. False for entries "
            "assigned heuristically that need manual review (wrap extras, "
            "suspected header clicks)."
        ),
    )
    tags: list[str] = Field(default_factory=list, description="Optional per-rule tags")
    evidence: list[FieldEvidence] | None = Field(
        default=None,
        description=(
            "v0.2 evidence list: per-location (page, bbox, quote, value, coarse) entries. "
            "When present, supersedes the legacy bboxes+expected_value pair for matching."
        ),
    )
    comparator: ComparatorSpec | None = Field(
        default=None,
        description=(
            "v0.2 per-field comparator name (e.g. 'exact', 'enum', 'number_with_unit', "
            "'string_substring') or a shallow object comparator map such as "
            "{'text': 'case_insensitive', 'category': 'enum'}. None = legacy default."
        ),
    )
    exclude_from_metrics: bool = Field(
        default=False,
        description=(
            "Evaluation-only exclusion from matching and metric denominators. "
            "Use a schema field path with [] for all array rows, such as rows[].confidence. "
            "This does not alter the extraction schema, request, reference or saved prediction."
        ),
    )
    normalizers: list[str] = Field(
        default_factory=list,
        description=(
            "Opt-in value normalizers for this field, applied by metrics that support them "
            "as fail->pass-only fallbacks after exact matching misses. Supported "
            "(see EXTRACT_FIELD_NORMALIZERS; unknown names are rejected at load time): "
            "'optional_terminal_punctuation' (ignore ONE trailing .,;: char on both sides), "
            "'punctuation_spacing' (whitespace hugging ,.;: is insignificant), "
            "'case_insensitive' (casefold both sides), "
            "'null_equals_false' (a blank checkbox may read as false or null/omitted), "
            "'phone_digits' (compare digit sequences; last-10 rule when both are full numbers), "
            "'lenient_date' (scanned-form dates: join split preprinted years like '19 55', "
            "expand trailing 2-digit years into either century; rewrites must parse to a date)."
        ),
    )

    @field_validator("normalizers")
    @classmethod
    def _validate_normalizers(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - EXTRACT_FIELD_NORMALIZERS)
        if unknown:
            raise ValueError(f"Unknown normalizer(s) {unknown}; supported: {sorted(EXTRACT_FIELD_NORMALIZERS)}")
        return value

    structural: str | None = Field(
        default=None,
        description=(
            "v0.2 array-parent structural rule ('ordered', 'set', 'multiset', 'match_by:<key>'). "
            "None for scalar/object fields."
        ),
    )
    exhaustive: bool | None = Field(
        default=None,
        description="v0.2 array-only: whether the predicted array may contain extra unmatched items.",
    )
    expected_min: int | None = Field(
        default=None,
        ge=0,
        description="v0.2 array-only: minimum number of expected items required for a pass.",
    )
    evidence_required: bool = Field(
        default=True,
        description="v0.2: when False, pipeline may pass M1 with no grounding evidence.",
    )
    source_policy: Literal["verbatim", "computed", "inferred", "open_ended"] = Field(
        default="verbatim",
        description=(
            "How the value originates in the source: verbatim, computed, inferred, or open_ended. "
            "Inferred fields are discriminative tasks (classification or regression) with a specific "
            "target answer. Open-ended fields are generative tasks, such as free-text summaries. "
            "This metadata does not change scoring."
        ),
    )
    max_evidence: int | None = Field(
        default=None,
        ge=1,
        description="v0.2: cap on evidence list length (None = unlimited).",
    )
    iou_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Legacy/v0.2 diagnostic per-rule strict-IoU override. None = harness default (0.5). "
            "Replaces the strict 0.5 threshold only; the relaxed value-conditioned branch "
            "(IoU>=0.3 AND IoA>=0.7 AND canonical_exact) is unaffected."
        ),
    )


ExtractRuleUnion = ExtractFieldTestRule | dict[str, Any]


class BaseTestCase(BaseModel):
    """Base test case with common fields."""

    model_config = ConfigDict(populate_by_name=True)

    test_id: str = Field(description="Unique identifier (e.g., 'group/pdf_name')")
    group: str = Field(description="Group/subfolder name")
    file_path: Path = Field(description="Path to the input file (PDF, image, etc.)")
    tags: list[str] = Field(
        default_factory=list,
        description="Optional top-level tags for document-level provenance, filtering, and grouping.",
    )


class ExtractTestCase(BaseTestCase):
    """Test case for EXTRACT product type."""

    data_schema: dict[str, Any] = Field(
        description="JSON schema for extraction (from test.json data_schema)",
        alias="schema",
    )
    config: dict[str, Any] | None = Field(
        default=None, description="Extraction config override (from test.json config)"
    )
    input_files: list[InputFile] | None = Field(
        default=None,
        description=(
            "Optional ordered, role-tagged input files for multi-file extract "
            "test cases (base + amendments -> merged master). When None, this is "
            "a single-file test case using ``file_path`` alone."
        ),
    )
    expected_output: dict[str, Any] | None = Field(
        default=None,
        description="Expected output for evaluation (from test.json expected_output)",
    )
    test_rules: list[ExtractRuleUnion] | None = Field(
        default=None,
        description="List of rule-based test definitions (from test.json test_rules)",
    )
    schema_version: str | None = Field(
        default=None,
        alias="_schema_version",
        description="v0.2 schema version tag (e.g. 'sample/v0.2'); informational only.",
    )

    @field_validator("test_rules", mode="before")
    @classmethod
    def _coerce_extract_rules(cls, value: list[dict[str, Any]] | None) -> list[ExtractRuleUnion] | None:
        if value is None:
            return None
        out: list[ExtractRuleUnion] = []
        for rule in value:
            if isinstance(rule, ExtractFieldTestRule):
                out.append(rule)
                continue
            if isinstance(rule, dict) and rule.get("type") == "extract_field":
                out.append(ExtractFieldTestRule.model_validate(rule))
                continue
            out.append(rule)
        return out

    def get_extract_field_rules(self) -> list[ExtractFieldTestRule]:
        """Return only typed extract_field rules from test_rules."""
        if not self.test_rules:
            return []
        return [rule for rule in self.test_rules if isinstance(rule, ExtractFieldTestRule)]


TestCase = ExtractTestCase


def iter_rule_evidence(rule: ExtractFieldTestRule) -> list[FieldEvidence]:
    """Normalize legacy bboxes/expected_value or v0.2 evidence list into FieldEvidence entries.

    Single normalization point — every metric path consumes this. When ``rule.evidence`` is
    set, returns it verbatim. Otherwise synthesizes one entry per legacy ``ExtractFieldBbox``
    using ``rule.expected_value``, with ``coarse=False``. Returns an empty list when the rule
    has neither (in which case M1 falls back to comparing ``rule.expected_value`` directly).
    """
    if rule.evidence is not None:
        return list(rule.evidence)
    return [
        FieldEvidence(
            page=bbox.page,
            bbox=list(bbox.bbox),
            quote=None,
            value=rule.expected_value,
            coarse=False,
        )
        for bbox in rule.bboxes
    ]
