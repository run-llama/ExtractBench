"""Unified evidence + array-record extract metric.

Value, page and grounding scores share an array assignment. Each matched
prediction is compared with the accepted answers and their locations.

Design
------
The value scorer extends ``array_record``'s keyless Hungarian row assignment.
Record arrays with a ``structural: "ordered"`` parent rule use sequence alignment.
Both assignments score the same value leaves. For flat arrays on the
dense/indexed matching path, ties on value and literal-row credit are broken
by the number of value-correct cells with qualifying box evidence. Both
candidate builders use the same ordered edges and assignment for all metrics.

1. **OR-acceptable values.** A ground-truth cell passes if the prediction
   matches its ``expected_output`` value *or any* alternate value declared in
   that leaf's ``evidence[]``. (When a leaf has a single evidence value equal to
   the expected value, this is just ``array_record``.) A numeric evidence entry
   can specify an inclusive interval with or without a nominal value.
2. **Object and object-array recursion.** A list-of-objects subfield (e.g. OFAC
   ``entities[].aliases``) is recursed into and aligned with another Hungarian
   pass, scoring each of its fields, instead of being compared as one opaque
   cell. Bare objects (root, nested outside arrays, and objects on array rows)
   are recursed into and scored per child cell. **Which comparison runs**
   (Hungarian object-array, object child walk, or opaque scalar) is decided
   by JSON Schema, including combinators — not by whether gold or pred is a
   list or dict. A list in an extraction does not make a string field an
   array. A missing key uses that field's JSON Schema ``default`` when the
   keyword is present; without ``default`` the key is absent (one-sided miss),
   not an implicit ``null``. ``lookup`` fills values; it does not pick the
   scorer. The same lookup is used at the root, inside nested objects, on
   object columns of array rows after Hungarian pairing, on opaque array
   cells, and when reading nested leaves for pairing cost. A key absent on
   both sides earns no value credit. A schema default supplies the value
   for an omitted key. Explicit ``0`` is never equal to
   explicit ``null``. Row-pairing cost uses those same children (and nested
   object-arrays) so Hungarian maximizes the cells F1 actually scores.
   Scalar lists stay opaque.
3. **Grounding (bbox + page).** Two parallel sets of counters, both value-gated
   and both nesting under the value score. A cell is *grounded-correct* when the
   value matches AND the prediction's citation has a bbox that overlaps an
   evidence bbox on the same page (IoU >= threshold) -- a value-gated
   **bbox-IoU** metric, emitted as ``*_grounded_*``. A cell is *page-correct*
   when the value matches AND the citation's page is in the evidence's page set
   -- the coarser **page** check (no IoU), emitted as ``*_page_*``. Page is a
   per-cell superset of bbox (a box match requires equal pages, and page
   evidence/claims are supersets of bbox evidence/claims), so the three F1s
   nest: ``value_f1 >= page_f1 >= grounded_f1``. When a field locates multiple
   alternative values, grounding uses the locations for the matched value and
   any shared evidence. Together ``*_grounded_*`` and ``*_page_*`` are one
   nested precision/recall/F1 trio.

   Grounding is only defined where the GT carries the corresponding annotation
   (a page for ``*_page_*``, a bbox for ``*_grounded_*``), on BOTH sides of the
   P/R pair: recall's denominator is the GT cells that carry an evidence bbox,
   and precision's denominator is the predicted citation-bbox claims on cells
   *aligned to such a GT cell*. A claim on a cell whose GT has no bbox (or on
   an extra predicted row with no GT counterpart) is ungradeable -- it can
   never be verified right or wrong -- so it is excluded from the denominator
   rather than counted as a miss. Without this, a sparsely annotated document
   (e.g. one bbox-bearing cover field among 30k value-only cells) pins
   precision to ~0 for every pipeline that cites everything. A document whose
   GT has no evidence bbox at all emits **no** ``*_grounded_*`` metric
   (excluded from the dataset average), rather than a 0.0 that would punish a
   document that simply cannot be graded for grounding.

   Grounding treats each occurrence of a value as an alternative location. A
   ``coarse`` entry is the envelope of the precise entries it encloses on its
   page. A citation must cover the envelope at the required IoU and touch every
   enclosed line. It can use one box or the union of several boxes. A precise
   entry outside every envelope, or a coarse entry enclosing no precise
   entries, is matched by one citation box at the required IoU.

On a document with no object-array subfields, no object-valued cells, no
alternate evidence values, and no omit/default split, the ``*_value_*`` metrics
match ``array_record_*`` alignment. ``array_record`` reads omitted keys with
``.get`` (implicit ``null``); this scorer uses ``lookup``. Object-array
subfields and objects recursed as child cells make the value metrics diverge
from array_record (per-child credit); the ``*_grounded_*`` metrics are the
other new signal (0 for pipelines that emit no citations *on documents whose GT
carries bboxes*; omitted entirely on documents whose GT has none).

Truncation drops recall exactly as in ``array_record``: an unaligned
ground-truth row contributes 0 correct against a full denominator, so there is
no vacuous null pass.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, MutableSequence, Sequence
from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate, chain
from typing import TYPE_CHECKING, Any, SupportsFloat

from extract_bench.evaluation.metrics.extract.array_record_match_metric import (
    DEFAULT_FUZZY_FIELD_THRESHOLDS,
    RESERVED_OUTPUT_KEYS,
    add_column_mismatches,
    array_item_properties,
    array_subfield_names,
    as_rows,
    assign_flat_rows,
    assign_rows_prefer_literal,
    cell_match,
    intern_cell_values,
    is_array_schema,
    mismatch_cost_matrix,
    normalize_dates_deep,
    normalize_ws,
    peel_exact_row_matches,
    same_json_value,
    unwrap_value,
)
from extract_bench.evaluation.metrics.extract.field_exclusions import (
    project_evaluation_citations,
    project_evaluation_fields,
)
from extract_bench.evaluation.metrics.extract.json_subset_match import normalize_date_string
from extract_bench.evaluation.metrics.field_grounding.core import BBox as GroundingBox
from extract_bench.evaluation.metrics.field_grounding.core import compute_standard_iou_metrics
from extract_bench.inference.providers.extract.citations import format_field_path
from extract_bench.inference.providers.extract.table_codegen.schema_utils import (
    resolve_refs,
    schema_items,
    schema_properties,
)
from extract_bench.schemas.evaluation import GroundingDiagnostic, MetricValue, ReportLocation
from extract_bench.test_cases.extract_field_paths import parse_field_path
from extract_bench.test_cases.schema import ExtractFieldTestRule, is_finite_number, iter_rule_evidence

if TYPE_CHECKING:
    import numpy as np

# Opt-in per-field normalizers (``_field_rules[path].normalizers``). Each is a
# fail->pass-only fallback applied after the exact cell match misses, so setting
# one can never turn a passing cell into a failure. They exist for scanned-form
# fields where the printed template makes one strict reading unfair (preprinted
# units, checkbox blanks, typewriter case, split preprinted years).
_OPTIONAL_TERMINAL_PUNCT = "optional_terminal_punctuation"
_CASE_INSENSITIVE = "case_insensitive"
_NULL_EQUALS_FALSE = "null_equals_false"
_PHONE_DIGITS = "phone_digits"
_LENIENT_DATE = "lenient_date"
_PUNCTUATION_SPACING = "punctuation_spacing"
# A 100M-pair dense assignment takes roughly 1 GB including SciPy's copy.
# For oversized flat arrays, pair exact rows first and bound the residual matrix.
_GROUNDED_MAX_CELLS = 100_000_000
# Everything ``configured_cell_match`` handles; kept equal to the schema's
# EXTRACT_FIELD_NORMALIZERS vocabulary (guarded by a unit test) so a name can't
# validate at load time yet silently no-op here.
SUPPORTED_NORMALIZERS: frozenset[str] = frozenset(
    {
        _OPTIONAL_TERMINAL_PUNCT,
        _CASE_INSENSITIVE,
        _NULL_EQUALS_FALSE,
        _PHONE_DIGITS,
        _LENIENT_DATE,
        _PUNCTUATION_SPACING,
    }
)
# One optional terminal punctuation char, not a whole run: "item 5." forgives
# the dot, but "item 5;,,." stays distinct from "item 5".
_TERMINAL_PUNCT_RE = re.compile(r"\s*[.,;:]\s*$")
_PUNCT_SPACING_RE = re.compile(r"\s*([,.;:])\s*", re.UNICODE)
_NON_DIGIT_RE = re.compile(r"\D+")
_DIGIT_RE = re.compile(r"\d")
# Capture the month and day, then check the full ordinal against the calendar days.
_MONTH_ORDINAL_DAY_RE = re.compile(
    r"\b(?=([A-Za-z]+ [0-9]{1,2}))[A-Za-z]+ "
    r"(?:(?:1|21|31)st|(?:2|22)nd|(?:3|23)rd|(?:[4-9]|1[0-9]|20|2[4-9]|30)th)\b",
    re.IGNORECASE,
)
# Preprinted decade split: a filer types "55" after the printed "19", so
# transcriptions render "19 55". Only joined when a digit (a day) already
# appears before the pair -- "June 19 44" is a day 19 plus a 2-digit year,
# not a split 1944.
_SPLIT_YEAR_RE = re.compile(r"\b(19|20)\s+(\d{2})\b")
_DATE_HYPHEN_WHITESPACE_RE = re.compile(r"(?<=\d)\s*-\s*(?=\d)")
_TRAILING_2DIGIT_YEAR_RE = re.compile(r"^(.*[ ,/-])(\d{2})\s*$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Validated COCO xywh after ingest. JSON / Pydantic still carry list[float].
type NumericInterval = tuple[float, float]
type BBox = tuple[float, float, float, float]
type PageBBox = tuple[int, BBox]
type BoxIndex = dict[str, list[PageBBox]]
# An evidence target contains the page, the box a citation must cover,
# and any enclosed line boxes the citation must touch. An empty tuple
# of line boxes denotes a single-box IoU target.
type EvidenceTarget = tuple[int, BBox, tuple[BBox, ...]]
type TargetIndex = dict[str, Sequence[EvidenceTarget]]
type _EvidenceBox = tuple[int, BBox, bool]


@dataclass(frozen=True)
class LocatedBox:
    page: int
    box: BBox
    coarse: bool
    layer: str | None

    @property
    def geometry(self) -> _EvidenceBox:
        return self.page, self.box, self.coarse


@dataclass(frozen=True)
class ValueEvidence:
    """Locations associated with one normalized answer, or shared across answers."""

    value: Any
    pages: frozenset[int]
    targets: Sequence[EvidenceTarget]
    boxes: tuple[LocatedBox, ...] = ()
    bounds: NumericInterval | None = None


def matching_value_evidence(
    groups: Sequence[ValueEvidence],
    actual: Any,
    field: str,
    *,
    fuzzy: dict[str, float],
    normalizers: tuple[str, ...] | None,
) -> tuple[ValueEvidence, ...]:
    """Select shared locations and every located answer accepted by the field matcher."""
    matches = []
    for group in groups:
        if group.bounds is not None:
            if is_finite_number(actual) and group.bounds[0] <= actual <= group.bounds[1]:
                matches.append(group)
        elif group.value is None or configured_cell_match(
            group.value,
            actual,
            field,
            fuzzy=fuzzy,
            normalizers=normalizers,
        ):
            matches.append(group)
    return tuple(matches)


@dataclass(frozen=True)
class ValueCell:
    """One leaf counted by Value F1, after normalization and row alignment.

    A missing path denotes a one-sided denominator entry. Collecting these
    records observes the actual scoring pass, including unmatched subtrees;
    it does not perform a second assignment or require citation evidence.
    """

    gt_path: str | None
    pred_path: str | None
    value_correct: bool
    # None uses field-wide evidence. An empty tuple means the accepted prediction
    # has no eligible location among the field's explicitly located alternatives.
    eligible_evidence: tuple[ValueEvidence, ...] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class GradedCell:
    """One aligned cell that entered a grounding-family precision denominator.

    The scorer already decides page and bbox correctness per cell during its
    single Hungarian pass and then keeps only the pooled counters. A caller that
    has to explain a wrong citation -- which predicted box landed where, against
    which ground-truth box, on which aligned row -- would otherwise re-score the
    whole document once per citation to recover what the pass just discarded.
    Passing a list as ``graded_cells`` collects the verdicts instead.

    A cell is recorded when it entered the bbox precision denominator
    (``grounded_claim``) or the page one (``page_claim``); a cell with no
    citation on either side is ungradeable and is left out, as it is in the
    counters. ``gt_path`` is the ground-truth cell the row assignment chose, so
    it is the path to look the ground truth up under, not ``pred_path``.

    Collecting cells never changes a score: the list is a pure side-channel.
    """

    gt_path: str
    pred_path: str
    field: str
    value_correct: bool
    page_correct: bool
    grounded_correct: bool
    page_claim: bool
    grounded_claim: bool
    gt_boxes: tuple[PageBBox, ...]
    gt_pages: tuple[int, ...]
    pred_boxes: tuple[PageBBox, ...]
    pred_pages: tuple[int, ...]


# A precise entry is a part of a coarse entry on the same page when it lies
# inside it. Envelopes are the union of their lines, so containment is 1.0 up
# to 5-decimal rounding on stored boxes. 0.99 admits that rounding without
# treating a nearby sibling line as enclosed.
ENVELOPE_PART_CONTAINMENT = 0.99
# Gold may record the envelope twice: once as the coarse union and once as a
# precise box over the same lines. That precise twin is folded into the coarse
# target: it is not a part (a per-line citation could never cover it) and not a
# target of its own (against it alone, one of two equal rows would reach IoU
# 0.5 and re-admit the single-line citation the envelope rejects).
ENVELOPE_DUPLICATE_IOU = 0.9
# A part is touched by a citation box that covers at least this fraction of it.
ENVELOPE_PART_COVERAGE = 0.5


def validated_bbox(raw: Sequence[SupportsFloat], *, allow_zero_area: bool = False) -> BBox | None:
    """Four finite COCO xywh floats; coverage may admit zero-area locations."""
    if len(raw) < 4:
        return None
    box = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    _, _, w, h = box
    if not all(map(math.isfinite, box)) or w < 0 or h < 0:
        return None
    if not allow_zero_area and (w == 0 or h == 0):
        return None
    return box


@lru_cache(maxsize=8192)
def _lenient_date_probes(value: str) -> frozenset[str]:
    """Normalize date transcriptions with spaced hyphens, ordinal days,
    split years, or two-digit years ("June 17, 43" -> 1943/2043).

    Guardrails against equating different values:
    - The year rewrites require a digit (a day) before the year token, so a lone
      trailing pair ("May 11") is never century-expanded.
    - A rewritten probe only counts when it parses to an ISO date; unparseable
      rewrites are discarded rather than matched as raw strings ("Permit 12-34"
      vs "Permit 12-19 34" must not intersect on a fabricated "Permit 12-1934").
    """
    probes = {normalize_date_string(value)}
    plain_day = _MONTH_ORDINAL_DAY_RE.sub(r"\1", value)
    rewrites = [plain_day]
    m = _SPLIT_YEAR_RE.search(plain_day)
    if m and _DIGIT_RE.search(plain_day[: m.start()]):
        rewrites.append(_SPLIT_YEAR_RE.sub(r"\1\2", plain_day))
    for base in tuple(rewrites):
        m = _TRAILING_2DIGIT_YEAR_RE.match(base)
        if m and _DIGIT_RE.search(m.group(1)):
            rewrites += [f"{m.group(1)}19{m.group(2)}", f"{m.group(1)}20{m.group(2)}"]
    rewrites.append(_DATE_HYPHEN_WHITESPACE_RE.sub("-", value))
    for rewrite in rewrites:
        normalized = normalize_date_string(rewrite)
        if _ISO_DATE_RE.match(normalized):
            probes.add(normalized)
    return frozenset(probes)


def configured_cell_match(
    expected: Any,
    actual: Any,
    field: str,
    *,
    fuzzy: dict[str, float],
    normalizers: tuple[str, ...] | None,
) -> bool:
    """``cell_match`` plus the field's opt-in normalizer fallbacks."""
    if cell_match(expected, actual, field, fuzzy_field_thresholds=fuzzy):
        return True
    if not normalizers:
        return False
    if _NULL_EQUALS_FALSE in normalizers:
        # A blank checkbox reads as False or as an omitted/null field with equal
        # right; identity checks keep 0/"" from sneaking in via == coercion.
        if (expected is False or expected is None) and (actual is False or actual is None):
            return True
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    if _OPTIONAL_TERMINAL_PUNCT in normalizers:
        expected_norm = _TERMINAL_PUNCT_RE.sub("", expected.strip())
        actual_norm = _TERMINAL_PUNCT_RE.sub("", actual.strip())
        # Both sides must survive the strip: punctuation-only values ('.' vs
        # ';') would otherwise collapse to '' == '' and match each other.
        if expected_norm and actual_norm:
            if cell_match(expected_norm, actual_norm, field, fuzzy_field_thresholds=fuzzy):
                return True
    if _PUNCTUATION_SPACING in normalizers:
        expected_norm = _PUNCT_SPACING_RE.sub(r"\1", expected)
        actual_norm = _PUNCT_SPACING_RE.sub(r"\1", actual)
        if cell_match(expected_norm, actual_norm, field, fuzzy_field_thresholds=fuzzy):
            return True
    if _CASE_INSENSITIVE in normalizers:
        if normalize_ws(expected).casefold() == normalize_ws(actual).casefold():
            return True
    if _PHONE_DIGITS in normalizers:
        expected_digits = _NON_DIGIT_RE.sub("", expected)
        actual_digits = _NON_DIGIT_RE.sub("", actual)
        if len(expected_digits) >= 10 and len(actual_digits) >= 10:
            if expected_digits[-10:] == actual_digits[-10:]:
                return True
        elif expected_digits and expected_digits == actual_digits:
            return True
    if _LENIENT_DATE in normalizers:
        if _lenient_date_probes(expected) & _lenient_date_probes(actual):
            return True
    return False


@dataclass
class _BBoxArea:
    """One contribution per aligned, value-correct field with eligible box evidence."""

    fields: int = 0
    precision_sum: float = 0.0
    recall_sum: float = 0.0

    def add(self, locations: Sequence[ValueEvidence], pred: Sequence[PageBBox]) -> None:
        targets = [target for group in locations for target in group.targets]
        if len(targets) == 0:
            return
        self.fields += 1
        if len(pred) == 0:
            return

        # A single box pair needs no rectangle union.
        if len(targets) == 1 and len(targets[0][2]) == 0 and len(pred) == 1:
            page, box, _ = targets[0]
            pred_page, citation = pred[0]
            if pred_page == page:
                self.precision_sum += contained_fraction_xywh(citation, box)
                self.recall_sum += contained_fraction_xywh(box, citation)
            return

        # Recall needs only one occurrence. Precision accepts every valid
        # occurrence, counting overlaps once and charging extra cited pages.
        citations = [GroundingBox(page=page, bbox=box) for page, box in pred]
        eligible: list[GroundingBox] = []
        best_recall = 0.0
        for page, box, parts in targets:
            region = [GroundingBox(page=page, bbox=b) for b in (parts if len(parts) > 0 else (box,))]
            eligible.extend(region)
            overlap = compute_standard_iou_metrics(region, citations)
            if overlap.gt_area > 0:
                best_recall = max(best_recall, overlap.intersection_area / overlap.gt_area)
        if len(targets) > 1:
            overlap = compute_standard_iou_metrics(eligible, citations)
        if overlap.pred_area > 0:
            self.precision_sum += min(1.0, overlap.intersection_area / overlap.pred_area)
        self.recall_sum += min(1.0, best_recall)


@dataclass
class _Counts:
    """Pooled tp/denominator counts for value and grounded scoring."""

    v_correct: int = 0  # value matches over aligned cells (tp for precision AND recall)
    expected: int = 0  # GT leaf cells (value recall denominator)
    predicted: int = 0  # predicted leaf cells (value precision denominator)
    g_correct: int = 0  # value+grounding correct cells (grounded tp)
    g_expected: int = 0  # GT cells whose evidence carries a bbox (grounded recall denom)
    # Predicted citation-bbox claims on cells aligned to a bbox-bearing GT cell
    # (grounded precision denom). Claims on cells whose GT has no bbox -- or on
    # extra predicted rows with no GT counterpart -- are ungradeable and stay out.
    g_claims: int = 0
    # Page-level counterpart of the grounded (bbox) counters: a cell is
    # page-correct when the value matches AND the prediction cites a page in the
    # GT evidence's page set. Coarser than bbox (no IoU), so page is a superset:
    # every bbox-bearing cell also carries a page, and a bbox match implies a
    # page match -- hence p_correct >= g_correct and p_expected >= g_expected,
    # giving value_f1 >= page_f1 >= grounded_f1.
    p_correct: int = 0  # value+page correct cells (page tp)
    p_expected: int = 0  # GT cells whose evidence carries a page (page recall denom)
    p_claims: int = 0  # predicted page claims on cells aligned to a page-bearing GT cell (page precision denom)
    expected_rows: int = 0
    predicted_rows: int = 0
    bbox_area: _BBoxArea | None = None


def path_leaf(path: str) -> str:
    """Last field name on an extract path, with a trailing array index stripped.

    ``holdings[0].security`` → ``security``; ``rows[2]`` → ``rows``. Used as the
    ``field`` key for fuzzy / cell-match lookup when scoring a scalar at ``path``.
    """
    return path.rsplit(".", 1)[-1].split("[", 1)[0]


def lookup(obj: Mapping[str, Any], key: str, field_schema: Mapping[str, Any] | Any) -> tuple[bool, Any]:
    """Value of ``key`` on ``obj``, or the field's schema ``default`` if omitted.

    A present key (including an explicit ``null``) wins. A missing key uses
    ``default`` iff that keyword is present (including ``default: null``).
    A missing key with no ``default`` keyword is absent — not filled with
    ``null``.
    """
    if key in obj:
        return True, obj[key]
    if isinstance(field_schema, Mapping) and "default" in field_schema:
        return True, field_schema["default"]
    return False, None


def is_object_array_schema(field_schema: Any) -> bool:
    """True when JSON Schema describes an array of objects (incl. combinators)."""
    if not isinstance(field_schema, Mapping):
        return False
    if len(array_item_properties(field_schema)) > 0:
        return True
    items = schema_items(field_schema)
    if not isinstance(items, Mapping):
        return False
    raw = items.get("type")
    types = raw if isinstance(raw, list) else [raw]
    return "object" in types


def is_object_schema(field_schema: Any) -> bool:
    """True when JSON Schema describes an object (incl. combinators)."""
    if not isinstance(field_schema, Mapping):
        return False
    if len(schema_properties(field_schema)) > 0:
        return True
    raw = field_schema.get("type")
    types = raw if isinstance(raw, list) else [raw]
    if "object" in types:
        return True
    for key in ("anyOf", "oneOf", "allOf"):
        for alt in field_schema.get(key) or []:
            if is_object_schema(alt):
                return True
    return False


def is_object_array_subfield(field_schema: Any) -> bool:
    """True when the field schema is a nested object-array (Hungarian at the next depth)."""
    return is_object_array_schema(field_schema)


def is_object_subfield(field_schema: Any) -> bool:
    """True when the field schema is a dict (scored via ``_score_node``)."""
    return is_object_schema(field_schema)


type PairingPath = tuple[str, ...]


class _Absent:
    """Sentinel for a key that is missing and has no schema ``default``.

    Distinguishes an omitted cell from an explicitly extracted JSON ``null``.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "ABSENT"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Absent)

    def __hash__(self) -> int:
        return 0xAB5E11D


ABSENT = _Absent()


def _read_segments(
    row: Any,
    *,
    segments: Sequence[str],
    item_sch: Mapping[str, Any],
) -> Any:
    """Walk successive mapping keys, applying ``lookup`` at each step.

    Keys are not split, so a schema field named ``a.b`` is one step, not two.
    Omitted keys use JSON Schema ``default`` when present, matching F1.
    A missing key with no ``default`` stops the walk as ``ABSENT``, not
    ``None`` (explicit null). A present non-object (including explicit
    ``null``) is coerced to ``{}`` before the next step, the same way
    ``_score_node`` walks children.
    """
    cur: Any = row if isinstance(row, Mapping) else {}
    field_schema: Any = {}
    for i, part in enumerate(segments):
        if i == 0:
            field_schema = item_sch.get(part, {})
        else:
            props = schema_properties(field_schema) if isinstance(field_schema, Mapping) else {}
            field_schema = props.get(part, {})
        if not isinstance(cur, Mapping):
            cur = {}
        present, cur = lookup(cur, part, field_schema)
        if not present:
            return ABSENT
    return cur


def _gt_rel_path(segments: Sequence[str]) -> str:
    """Join key segments with ``.`` for ``field_path`` lookup (alts / normalizers)."""
    return ".".join(segments)


def _collect_pairing_fields(
    *,
    schema: Any,
    prefix: PairingPath,
) -> tuple[Sequence[tuple[PairingPath, Any]], Sequence[tuple[PairingPath, Any]]]:
    """Opaque pairing cells and nested object-arrays under ``schema``.

    Same descent as ``Scorer._score_node``: object-arrays are a nested Hungarian
    unit; scalar arrays and scalars stay one opaque cell; objects expand to
    properties so pairing cost counts the children F1 will score, not a 0/1
    ``==`` on the whole dict.
    """
    if is_array_schema(schema):
        if is_object_array_schema(schema):
            return [], [(prefix, schema)]
        return [(prefix, schema)], []
    if is_object_schema(schema):
        props = schema_properties(schema)
        if len(props) == 0:
            return [(prefix, schema)], []
        opaque: list[tuple[PairingPath, Any]] = []
        arrays: list[tuple[PairingPath, Any]] = []
        for key, child in props.items():
            child_opaque, child_arrays = _collect_pairing_fields(schema=child, prefix=(*prefix, key))
            opaque.extend(child_opaque)
            arrays.extend(child_arrays)
        return opaque, arrays
    return [(prefix, schema)], []


def _item_pairing_fields(
    *,
    item_sch: Mapping[str, Any],
    subfield_names: Sequence[str],
) -> tuple[Sequence[PairingPath], Mapping[PairingPath, Any], Sequence[tuple[PairingPath, Any]]]:
    opaque: list[tuple[PairingPath, Any]] = []
    arrays: list[tuple[PairingPath, Any]] = []
    for name in subfield_names:
        child_opaque, child_arrays = _collect_pairing_fields(schema=item_sch.get(name, {}), prefix=(name,))
        opaque.extend(child_opaque)
        arrays.extend(child_arrays)
    return [path for path, _ in opaque], dict(opaque), arrays


def _flatten_pairing_rows(
    rows: Iterable[Any],
    *,
    paths: Sequence[PairingPath],
    item_sch: Mapping[str, Any],
) -> Sequence[Mapping[PairingPath, Any]]:
    return [{path: _read_segments(row, segments=path, item_sch=item_sch) for path in paths} for row in rows]


def _distinct_arrays(arrays: list[list[Any]]) -> tuple[list[list[Any]], np.ndarray]:
    """Return one representative per typed JSON array and the mapping back to parent rows."""
    import numpy as np

    try:
        ids = intern_cell_values(arrays, ())
    except RecursionError:
        # Interning traverses even undeclared fields, which can be deeper than the scored schema.
        ids = None
    if ids is None:
        return arrays, np.arange(len(arrays))
    _, first, positions = np.unique(ids[0], return_index=True, return_inverse=True)
    return [arrays[i] for i in first], positions


def _fuzzy_for_paths(
    paths: Sequence[PairingPath],
    *,
    fuzzy: Mapping[str, float],
) -> Mapping[PairingPath, float]:
    out: dict[PairingPath, float] = {}
    for path in paths:
        leaf = path[-1] if path else ""
        if leaf in fuzzy:
            out[path] = fuzzy[leaf]
    return out


def _value_leaf_count(
    value: Any,
    *,
    schema: Any,
) -> int:
    """How many F1 leaves ``_count_subtree`` would emit for an unmatched value."""
    if is_array_schema(schema):
        if is_object_array_schema(schema):
            item_sch = array_item_properties(schema)
            names = array_subfield_names(schema)
            total = 0
            for row in as_rows(value):
                rd = row if isinstance(row, Mapping) else {}
                for name in names:
                    child_schema = item_sch.get(name, {})
                    in_side, child_val = lookup(rd, name, child_schema)
                    if in_side:
                        total += _value_leaf_count(child_val, schema=child_schema)
            return total
        return 1
    if is_object_schema(schema):
        props = schema_properties(schema)
        if len(props) == 0:
            return 1
        rd = value if isinstance(value, Mapping) else {}
        total = 0
        for key, child in props.items():
            in_side, child_val = lookup(rd, key, child)
            if in_side:
                total += _value_leaf_count(child_val, schema=child)
        return total
    return 1


def _row_leaf_count(
    row: Any,
    *,
    item_sch: Mapping[str, Any],
    names: Sequence[str],
) -> int:
    rd = row if isinstance(row, Mapping) else {}
    total = 0
    for name in names:
        child_schema = item_sch.get(name, {})
        in_side, child_val = lookup(rd, name, child_schema)
        if in_side:
            total += _value_leaf_count(child_val, schema=child_schema)
    return total


def _finite_positive(*boxes: BBox) -> bool:
    """Every coordinate finite and every box of positive size."""
    return all(math.isfinite(v) for box in boxes for v in box) and all(box[2] > 0 and box[3] > 0 for box in boxes)


def _inter_xywh(a: BBox, b: BBox) -> float:
    """Intersection area; 0 when either box is non-finite or has no size."""
    if not _finite_positive(a, b):
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy


def iou_xywh(a: BBox, b: BBox) -> float:
    if not _finite_positive(a, b):
        return 0.0
    inter = _inter_xywh(a, b)
    union = a[2] * a[3] + b[2] * b[3] - inter
    if union <= 0:
        return 0.0
    # Reconstructing width as (x+w)-x is a few ulps off for values like 0.1,
    # so the raw ratio can exceed 1.0 even for identical boxes.
    # min(1.0, nan) is 1.0 in Python, so non-finite ratios must not clamp to a hit.
    ratio = inter / union
    return min(1.0, ratio) if math.isfinite(ratio) else 0.0


def contained_fraction_xywh(inner: BBox, outer: BBox) -> float:
    """Fraction of ``inner``'s area inside ``outer``; 0 for a degenerate or non-finite box."""
    if not _finite_positive(inner, outer):
        return 0.0
    ratio = _inter_xywh(inner, outer) / (inner[2] * inner[3])
    return min(1.0, ratio) if math.isfinite(ratio) else 0.0


def union_xywh(boxes: Sequence[BBox]) -> BBox | None:
    """Smallest xywh box enclosing every finite box; None when there is none."""
    finite = [b for b in boxes if _finite_positive(b)]
    if len(finite) == 0:
        return None
    x0 = min(b[0] for b in finite)
    y0 = min(b[1] for b in finite)
    x1 = max(b[0] + b[2] for b in finite)
    y1 = max(b[1] + b[3] for b in finite)
    return (x0, y0, x1 - x0, y1 - y0)


def _numeric_ranges(rules: Sequence[ExtractFieldTestRule]) -> dict[str, list[NumericInterval]]:
    ranges: dict[str, list[NumericInterval]] = {}
    for rule in rules:
        if rule.evidence is None:
            continue
        for entry in rule.evidence:
            if (bounds := entry.numeric_bounds) is not None:
                ranges.setdefault(rule.field_path, []).append(bounds)
    for path, intervals in ranges.items():
        if len(intervals) > 1:
            ranges[path] = _merge_intervals(intervals)
    return ranges


def _numeric_options(
    ranges: Sequence[NumericInterval],
    canonical: Any,
    alternatives: Sequence[Any],
) -> list[NumericInterval] | None:
    """Disjoint intervals for one cell, including exact answers as singletons.

    Each candidate pair can earn this cell at most once. Mixed types use the
    general matcher. Keep original locations separate for grounding.
    """
    options = list(ranges)
    for value in (canonical, *alternatives):
        if not is_finite_number(value):
            return None
        options.append((value, value))
    return _merge_intervals(options)


def _merge_intervals(intervals: Sequence[NumericInterval]) -> list[NumericInterval]:
    merged: list[NumericInterval] = []
    for lo, hi in sorted(intervals):
        if len(merged) == 0 or lo > merged[-1][1]:
            merged.append((lo, hi))
        elif hi > merged[-1][1]:
            merged[-1] = (merged[-1][0], hi)
    return merged


def _ordered_record_paths(rules: Sequence[ExtractFieldTestRule], schema: Mapping[str, Any]) -> frozenset[str]:
    paths = set()
    for rule in rules:
        if rule.structural != "ordered":
            continue
        try:
            tokens = parse_field_path(rule.field_path)
        except ValueError:
            continue
        node: Any = schema
        for token in tokens:
            node = schema_items(node) if isinstance(token, int) else schema_properties(node).get(token, {})
        if is_object_array_schema(node):
            paths.add(format_field_path([f"[{token}]" if isinstance(token, int) else token for token in tokens]))
    return frozenset(paths)


def _align_ordered_rows(
    expected_count: int,
    predicted_count: int,
    weight_rows: Iterable[np.ndarray],
) -> dict[int, int]:
    """Maximize matched values over monotone row pairs, with gaps on either side."""
    import numpy as np

    # Among equal value scores, retain as many paired rows as possible.
    # The scale keeps the secondary row count below one matched value.
    value_scale = min(expected_count, predicted_count) + 1
    # Retain only the last two score rows and one byte per cell for traceback.
    skip_expected, skip_predicted, pair = 0, 1, 2
    directions = np.empty((expected_count, predicted_count), dtype=np.uint8)
    previous = np.zeros(predicted_count + 1, dtype=np.int64)
    current = np.zeros_like(previous)
    for i, weights in enumerate(weight_rows):
        up = previous[1:]
        diagonal = previous[:-1] + weights * value_scale + 1
        # Moving left carries the previous column's score for free. The running
        # maximum accounts for any number of left moves within this row.
        np.maximum(up, diagonal, out=current[1:])
        np.maximum.accumulate(current[1:], out=current[1:])
        left = current[:-1]
        # Equal scores prefer pairing, then skipping the expected row. The
        # selected paths also determine which citations and confidences are graded.
        directions[i] = np.where(diagonal == current[1:], pair, np.where(up >= left, skip_expected, skip_predicted))
        previous, current = current, previous

    selected: dict[int, int] = {}
    i, j = expected_count - 1, predicted_count - 1
    while i >= 0 and j >= 0:
        direction = directions[i, j]
        if direction == pair:
            selected[i] = j
            i -= 1
            j -= 1
        elif direction == skip_expected:
            i -= 1
        else:
            j -= 1
    return selected


class Scorer:
    def __init__(
        self,
        *,
        alt_values: dict[str, list[Any]],
        evidence_boxes: BoxIndex,
        evidence_pages: dict[str, set[int]],
        normalizers: dict[str, tuple[str, ...]],
        pred_boxes: BoxIndex,
        pred_pages: dict[str, set[int]],
        fuzzy: dict[str, float],
        iou_threshold: float,
        evidence_targets: Mapping[str, Sequence[ValueEvidence]],
        ordered_arrays: frozenset[str],
        numeric_ranges: Mapping[str, Sequence[NumericInterval]] | None = None,
        graded_cells: list[GradedCell] | None = None,
        diagnostics: list[GroundingDiagnostic] | None = None,
        annotated: frozenset[str] = frozenset(),
        value_cells: MutableSequence[ValueCell] | None = None,
    ) -> None:
        self._alt = alt_values
        self._cells = graded_cells
        self._diagnostics = diagnostics
        self._annotated = annotated
        self._value_cells = value_cells
        self._ev_boxes = evidence_boxes
        self._ev_pages = evidence_pages
        self._ev_targets = evidence_targets
        self._normalizers = normalizers
        self._ranges = {} if numeric_ranges is None else numeric_ranges
        # Only the innermost table owns a bounded leaf. Its parents receive
        # the adjusted cost from the child assignment.
        self._range_arrays = {path.rsplit("[", 1)[0] for path in self._ranges if "[" in path}
        self._pred_boxes = pred_boxes
        self._pred_pages = pred_pages
        self._fuzzy = fuzzy
        self._iou = iou_threshold
        self._ordered_arrays = ordered_arrays
        self._ordered_array_ancestors = {
            path[: index.start()] for path in ordered_arrays for index in re.finditer(r"\[\d+\]", path)
        }

    def _configured_cell_match(self, gt_path: str, expected: Any, actual: Any, field: str) -> bool:
        return configured_cell_match(
            expected, actual, field, fuzzy=self._fuzzy, normalizers=self._normalizers.get(gt_path)
        )

    def _gold_needs_configured_match(
        self,
        *,
        exp_rows: Sequence[Any],
        pairing_paths: Sequence[PairingPath],
        gt_field: str,
        item_sch: Mapping[str, Any],
    ) -> bool:
        """True when this level's opaque pairing cells have a distinct alt or a normalizer.

        Nested object-arrays check their own leaves.
        """
        if len(pairing_paths) == 0 or (len(self._alt) == 0 and len(self._normalizers) == 0):
            return False
        for i, erow in enumerate(exp_rows):
            for path in pairing_paths:
                gt_path = f"{gt_field}[{i}].{_gt_rel_path(path)}"
                normalizers = self._normalizers.get(gt_path)
                if normalizers is not None and len(normalizers) > 0:
                    return True
                alt = self._alt.get(gt_path)
                if alt is None or len(alt) == 0:
                    continue
                canon = _read_segments(erow, segments=path, item_sch=item_sch)
                if any(not same_json_value(value, canon) for value in alt):
                    return True
        return False

    def _child_cost_columns(
        self,
        predicted: Sequence[Sequence[Any]],
        expected: Sequence[Sequence[Any]],
        *,
        schema: Mapping[str, Any],
        gt_paths: Sequence[str],
    ) -> Iterator[np.ndarray]:
        """Share child comparisons across parents, but solve each pair's assignment separately."""
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        item_sch = array_item_properties(schema)
        names = array_subfield_names(schema)
        paths, _, children = _item_pairing_fields(item_sch=item_sch, subfield_names=names)
        configured = [
            self._gold_needs_configured_match(exp_rows=rows, pairing_paths=paths, gt_field=gt_path, item_sch=item_sch)
            for rows, gt_path in zip(expected, gt_paths, strict=True)
        ]

        def prepare(groups: Sequence[Sequence[Any]]) -> list[tuple[slice, list[int]]]:
            offset = 0
            spans = []
            for group in groups:
                penalties = [_row_leaf_count(row, item_sch=item_sch, names=names) for row in group]
                spans.append((slice(offset, offset + len(group)), penalties))
                offset += len(group)
            return spans

        def child_assignment_cost(inner: np.ndarray, actual: Sequence[int], expected: Sequence[int]) -> int:
            """Apply missing-row penalties after assignment so they cannot change the selected pairs."""
            rows, cols = linear_sum_assignment(inner)
            paired = int(inner[rows, cols].sum())
            if len(actual) > len(expected):
                paired += sum(actual) - sum(actual[i.item()] for i in rows)
            elif len(expected) > len(actual):
                paired += sum(expected) - sum(expected[i.item()] for i in cols)
            return paired

        act_spans = prepare(predicted)
        exp_spans = prepare(expected)
        # Only pool comparisons when child costs are independent of their gold
        # path. Keep the original matrix boundaries for deeper arrays, custom
        # comparisons and tables that would exceed the dense matrix budget.
        na, ne = sum(map(len, predicted)), sum(map(len, expected))
        pooled = None
        if (
            len(children) == 0
            and not any(configured)
            and (len(self._range_arrays) == 0 or self._range_arrays.isdisjoint(gt_paths))
            and 0 < na * ne <= _GROUNDED_MAX_CELLS
        ):
            # A wide, sparse schema can have many more projected values than
            # matrix cells. Keep only one field per child row in memory.
            pooled = np.zeros((na, ne), dtype=np.int16)
            fuzzy = _fuzzy_for_paths(paths, fuzzy=self._fuzzy)
            for path in paths:
                add_column_mismatches(
                    pooled,
                    _flatten_pairing_rows(chain.from_iterable(predicted), paths=(path,), item_sch=item_sch),
                    _flatten_pairing_rows(chain.from_iterable(expected), paths=(path,), item_sch=item_sch),
                    path,
                    fuzzy_field_thresholds=fuzzy,
                )
        for i, (exp_slice, exp_counts) in enumerate(exp_spans):
            column = np.empty(len(predicted), dtype=np.int32)
            for j, (act_slice, act_counts) in enumerate(act_spans):
                if len(act_counts) == 0 or len(exp_counts) == 0:
                    column[j] = sum(act_counts) + sum(exp_counts)
                    continue
                if pooled is not None:
                    inner = pooled[act_slice, exp_slice]
                else:
                    inner = self._pairing_cost_matrix(
                        predicted[j],
                        expected[i],
                        item_sch=item_sch,
                        subfield_names=names,
                        gt_field=gt_paths[i],
                        use_alts=configured[i],
                    )
                column[j] = child_assignment_cost(inner, act_counts, exp_counts)
            yield column

    def _pairing_cost_matrix(
        self,
        act_rows: Sequence[Any],
        exp_rows: Sequence[Any],
        *,
        item_sch: Mapping[str, Any],
        subfield_names: Sequence[str],
        gt_field: str,
        use_alts: bool,
    ) -> np.ndarray:
        """``(n_actual, n_expected)`` leaf-mismatch cost, matching later F1 recursion.

        Nested objects contribute each scored child (not one 0/1 dict compare).
        Nested object-arrays add their own Hungarian leaf cost. Scalar arrays
        stay one opaque cell.
        """
        import numpy as np

        paths, _, array_fields = _item_pairing_fields(item_sch=item_sch, subfield_names=subfield_names)
        na, ne = len(act_rows), len(exp_rows)
        path_fuzzy = _fuzzy_for_paths(paths, fuzzy=self._fuzzy)
        if use_alts and gt_field not in self._range_arrays:
            cost = np.zeros((na, ne), dtype=np.int32)
            exp_cands: list[list[list[Any]]] = []
            for i, erow in enumerate(exp_rows):
                row_cands = []
                for path in paths:
                    canon = _read_segments(erow, segments=path, item_sch=item_sch)
                    alt = self._alt.get(f"{gt_field}[{i}].{_gt_rel_path(path)}")
                    cand = [canon]
                    if alt:
                        cand.extend(v for v in alt if not any(same_json_value(v, old) for old in cand))
                    row_cands.append(cand)
                exp_cands.append(row_cands)
            for j, arow in enumerate(act_rows):
                avals = [_read_segments(arow, segments=path, item_sch=item_sch) for path in paths]
                for i, cands in enumerate(exp_cands):
                    cost[j, i] = sum(
                        not any(
                            self._configured_cell_match(
                                f"{gt_field}[{i}].{_gt_rel_path(paths[si])}",
                                cv,
                                avals[si],
                                paths[si][-1] if paths[si] else "",
                            )
                            for cv in cands[si]
                        )
                        for si in range(len(paths))
                    )
        elif paths:
            actual = _flatten_pairing_rows(act_rows, paths=paths, item_sch=item_sch)
            expected_rows = _flatten_pairing_rows(exp_rows, paths=paths, item_sch=item_sch)
            cost = mismatch_cost_matrix(
                actual,
                expected_rows,
                subfields=paths,
                fuzzy_field_thresholds=path_fuzzy,
            ).astype(np.int32, copy=False)
            if gt_field in self._range_arrays:
                for i, hits in enumerate(self._flat_alternate_hits(actual, expected_rows, paths, gt_field)):
                    for j, count in hits.items():
                        cost[i, j] -= count
        else:
            cost = np.zeros((na, ne), dtype=np.int32)
        # Gold rows can have different alternate answers and normalizers at the
        # same child path. Reuse costs only across identical predicted arrays,
        # keeping every parent row in its original position for assignment.
        for path, array_schema in array_fields:
            if len(array_item_properties(array_schema)) == 0:
                continue
            predicted = [as_rows(_read_segments(row, segments=path, item_sch=item_sch)) for row in act_rows]
            distinct, positions = _distinct_arrays(predicted)
            expected = [as_rows(_read_segments(row, segments=path, item_sch=item_sch)) for row in exp_rows]
            gt_paths = [f"{gt_field}[{i}].{_gt_rel_path(path)}" for i in range(ne)]
            columns = self._child_cost_columns(distinct, expected, schema=array_schema, gt_paths=gt_paths)
            for i, column in enumerate(columns):
                cost[:, i] += column[positions]
        return cost

    def _value_match(self, gt_path: str, canonical: Any, actual: Any, field: str) -> bool:
        """Accept the reference, an exact alternative, or any bounded reading."""
        if (ranges := self._ranges.get(gt_path)) is not None and is_finite_number(actual):
            if any(lo <= actual <= hi for lo, hi in ranges):
                return True
        for candidate in (canonical, *self._alt.get(gt_path, ())):
            if self._configured_cell_match(gt_path, candidate, actual, field):
                return True
        return False

    def _note_grounded_expected(self, path: str, c: _Counts) -> None:
        if self._ev_boxes.get(path):
            c.g_expected += 1

    def _note_grounded_claim(self, gt_path: str, pred_path: str, c: _Counts) -> None:
        if not self._pred_boxes.get(pred_path):
            return
        if self._ev_boxes.get(gt_path):
            c.g_claims += 1

    def _match_grounding(self, pred_path: str, locations: Sequence[ValueEvidence]) -> tuple[bool, bool]:
        pred_boxes = self._pred_boxes.get(pred_path)
        pred_pages = self._pred_pages.get(pred_path)
        page_correct = False
        for evidence in locations:
            if pred_boxes is not None and any(
                evidence_target_hit(target, pred_boxes, iou_threshold=self._iou) for target in evidence.targets
            ):
                return True, True
            if pred_pages is not None and not evidence.pages.isdisjoint(pred_pages):
                page_correct = True
        return False, page_correct

    def _locations_for_value(self, gt_path: str, actual: Any, field: str) -> tuple[ValueEvidence, ...]:
        groups = self._ev_targets.get(gt_path, ())
        if len(groups) <= 1 and gt_path not in self._ranges:
            return tuple(groups)
        return matching_value_evidence(
            groups, actual, field, fuzzy=self._fuzzy, normalizers=self._normalizers.get(gt_path)
        )

    def _score_cell(
        self, gt_path: str, pred_path: str, canonical: Any, actual: Any, field: str, c: _Counts, ground: bool = True
    ) -> bool:
        """Score one aligned cell (value + page + grounding). Caller owns the denominators.

        ``ground=False`` collects value outcomes without incrementing grounding counters.
        """
        matched = self._value_match(gt_path, canonical, actual, field)
        locations = self._ev_targets.get(gt_path, ())
        eligible_evidence = None
        if (
            matched
            and (len(locations) > 1 or (len(locations) == 1 and gt_path in self._ranges))
            and (ground or self._value_cells is not None or self._diagnostics is not None)
        ):
            eligible_evidence = self._locations_for_value(gt_path, actual, field)
            locations = eligible_evidence
        if self._value_cells is not None:
            self._value_cells.append(ValueCell(gt_path, pred_path, matched, eligible_evidence))
        paged = False
        boxed = False
        if matched:
            c.v_correct += 1
            if ground:
                boxed, paged = self._match_grounding(pred_path, locations)
                c.g_correct += int(boxed)
                c.p_correct += int(paged)
                if c.bbox_area is not None:
                    c.bbox_area.add(locations, self._pred_boxes.get(pred_path, ()))
        if self._cells is not None or self._diagnostics is not None:
            cell = self._graded_cell(gt_path, pred_path, field, matched, paged, boxed) if ground else None
            if self._cells is not None and cell is not None:
                self._cells.append(cell)
            if self._diagnostics is not None and (gt_path in self._annotated or pred_path in self._pred_pages):
                row = self._diagnostic(gt_path, pred_path, matched, eligible_evidence)
                if cell is not None:
                    row.page_pass = cell.page_correct if cell.page_claim else None
                    if cell.grounded_claim:
                        row.grounded_pass = cell.grounded_correct
                        row.iou = _best_iou(locations, cell.pred_boxes)
                self._diagnostics.append(row)
        return matched

    def _diagnostic(
        self,
        gt: str | None,
        pred: str | None,
        correct: bool | None,
        eligible: Sequence[ValueEvidence] | None = None,
    ) -> GroundingDiagnostic:
        row = GroundingDiagnostic(gt_path=gt, pred_path=pred, value_pass=correct)
        if eligible is not None:
            boxes = [(b.page, b.box) for group in eligible for b in group.boxes]
            row.gt = _locations(boxes, {p for group in eligible for p in group.pages})
        elif gt is not None and gt in self._ev_pages:
            row.gt = _locations(self._ev_boxes.get(gt, ()), self._ev_pages[gt])
        if pred is not None and pred in self._pred_pages:
            row.pred = _locations(self._pred_boxes.get(pred, ()), self._pred_pages[pred])
        return row

    def _graded_cell(
        self,
        gt_path: str,
        pred_path: str,
        field: str,
        value_correct: bool,
        page_correct: bool,
        grounded_correct: bool,
    ) -> GradedCell | None:
        """The record for one aligned cell, or None when it is ungradeable.

        The claim flags mirror the ``g_claims`` / ``p_claims`` conditions the
        callers of ``_score_cell`` apply, so a recorded cell is exactly a cell
        the pooled precision denominators counted.
        """
        gt_boxes = self._ev_boxes.get(gt_path)
        gt_pages = self._ev_pages.get(gt_path)
        pred_boxes = self._pred_boxes.get(pred_path)
        pred_pages = self._pred_pages.get(pred_path)
        grounded_claim = bool(gt_boxes and pred_boxes)
        page_claim = bool(gt_pages and pred_pages)
        if not (grounded_claim or page_claim):
            return None
        return GradedCell(
            gt_path=gt_path,
            pred_path=pred_path,
            field=field,
            value_correct=value_correct,
            page_correct=page_correct,
            grounded_correct=grounded_correct,
            page_claim=page_claim,
            grounded_claim=grounded_claim,
            gt_boxes=tuple(gt_boxes or ()),
            gt_pages=tuple(sorted(gt_pages or ())),
            pred_boxes=tuple(pred_boxes or ()),
            pred_pages=tuple(sorted(pred_pages or ())),
        )

    def _count_subtree(
        self, path: str, value: Any, schema: Mapping[str, Any], c: _Counts, *, expected: bool, ground: bool = True
    ) -> None:
        """Count a one-sided subtree's leaves (recall-only or precision-only miss).

        Unmatched rows and a key present on only one side have no partner, so
        every leaf ``lookup`` reports present is a miss. Children ``lookup``
        reports absent (no ``default``) are not cells.
        """
        if is_array_schema(schema):
            if is_object_array_schema(schema):
                subfield_names = array_subfield_names(schema)
                item_sch = array_item_properties(schema)
                for i, row in enumerate(as_rows(value)):
                    rd = row if isinstance(row, Mapping) else {}
                    for s in subfield_names:
                        child_schema = item_sch.get(s, {})
                        in_side, child_val = lookup(rd, s, child_schema)
                        if in_side:
                            self._count_subtree(
                                f"{path}[{i}].{s}", child_val, child_schema, c, expected=expected, ground=ground
                            )
                return
        elif is_object_schema(schema):
            props = schema_properties(schema)
            if len(props) > 0:
                rd = value if isinstance(value, Mapping) else {}
                for key, child_schema in props.items():
                    child = f"{path}.{key}" if len(path) > 0 else key
                    in_side, child_val = lookup(rd, key, child_schema)
                    if in_side:
                        self._count_subtree(child, child_val, child_schema, c, expected=expected, ground=ground)
                return
        if self._value_cells is not None:
            self._value_cells.append(ValueCell(path if expected else None, None if expected else path, False))
        if self._diagnostics is not None and path in (self._annotated if expected else self._pred_pages):
            self._diagnostics.append(self._diagnostic(path if expected else None, None if expected else path, False))
        if expected:
            c.expected += 1
            if ground:
                self._note_grounded_expected(path, c)
                pages = self._ev_pages.get(path)
                if pages is not None and len(pages) > 0:
                    c.p_expected += 1
        else:
            # Extra predicted subtree: no GT counterpart exists, so its citation
            # bboxes are ungradeable and do not enter the grounded precision
            # denominator (see _Counts.g_claims).
            c.predicted += 1

    def _count_unmatched_nested(
        self,
        base: str,
        row: Mapping[str, Any],
        item_sch: Mapping[str, Any],
        nested_names: Sequence[str],
        c: _Counts,
        *,
        expected: bool,
        ground: bool = True,
    ) -> None:
        for s in nested_names:
            child_schema = item_sch.get(s, {})
            in_side, child_val = lookup(row, s, child_schema)
            if in_side:
                self._count_subtree(f"{base}.{s}", child_val, child_schema, c, expected=expected, ground=ground)

    def _flat_ordered_weights(
        self,
        gt_field: str,
        start: int,
        expected: Sequence[Any],
        predicted: Sequence[Any],
        properties: Mapping[str, Any],
    ) -> Iterator[np.ndarray]:
        """Yield one vector of matched-field counts per expected row."""
        import numpy as np

        columns = []
        numeric_columns: dict[str, tuple[list[float], np.ndarray]] = {}
        for key in properties:
            exp = [_read_segments(row, segments=(key,), item_sch=properties) for row in expected]
            act = [_read_segments(row, segments=(key,), item_sch=properties) for row in predicted]
            leaf = path_leaf(key)
            ids = None
            if leaf not in self._fuzzy and not any(isinstance(v, float) and math.isnan(v) for v in chain(exp, act)):
                ids = intern_cell_values(act, exp)
            columns.append((key, leaf, exp, act, ids))

        for i in range(len(expected)):
            weights = np.zeros(len(predicted), dtype=np.int64)
            for key, leaf, exp, act, ids in columns:
                value = exp[i]
                if value is ABSENT:
                    continue
                path = f"{gt_field}[{start + i}].{key}"
                ranges = self._ranges.get(path)
                options = None if ranges is None else _numeric_options(ranges, value, self._alt.get(path, ()))
                if options is not None:
                    # Sort once per bounded column. Select positions in the
                    # original prediction order without rounding large integers.
                    if key not in numeric_columns:
                        pairs = sorted((v, j) for j, v in enumerate(act) if is_finite_number(v))
                        numeric_columns[key] = ([v for v, _ in pairs], np.array([j for _, j in pairs], dtype=np.intp))
                    values, positions = numeric_columns[key]
                    for lo, hi in options:
                        weights[positions[bisect_left(values, lo) : bisect_right(values, hi)]] += 1
                elif (
                    ranges is None
                    and ids is not None
                    and path not in self._normalizers
                    and all(same_json_value(alt, value) for alt in self._alt.get(path, ()))
                ):
                    actual_ids, expected_ids = ids
                    weights += actual_ids == expected_ids[i]
                else:
                    # Fuzzy fields, alternative readings and normalizers keep the
                    # same predicate as the final, per-field scoring pass.
                    weights += np.fromiter(
                        (v is not ABSENT and self._value_match(path, value, v, leaf) for v in act),
                        dtype=np.bool_,
                        count=len(act),
                    )
            yield weights

    def _align_annotated_rows(
        self,
        gt_field: str,
        pred_field: str,
        exp_rows: Sequence[Any],
        act_rows: Sequence[Any],
        item_schema: Mapping[str, Any],
    ) -> dict[int, int]:
        """Align this array using value scores that include any ordered descendants."""
        import numpy as np

        # Probe candidate pairs without emitting verdicts. Only selected pairs
        # contribute to the score and diagnostics below.
        probe = copy(self)
        probe._value_cells = None
        probe._cells = None
        probe._diagnostics = None

        def matched_values(i: int, j: int) -> int:
            counts = _Counts()
            probe._score_node(
                f"{gt_field}[{i}]", f"{pred_field}[{j}]", exp_rows[i], act_rows[j], item_schema, counts, ground=False
            )
            return counts.v_correct

        if gt_field in self._ordered_arrays:
            # An identical edge pair earns every leaf on both rows. A monotone
            # alignment can pair at most one of those rows elsewhere, so fixing
            # the edge pair preserves the optimal score.
            exp_end, act_end = len(exp_rows), len(act_rows)
            start = 0
            pairs: dict[int, int] = {}
            while start < min(exp_end, act_end) and same_json_value(exp_rows[start], act_rows[start]):
                pairs[start] = start
                start += 1
            while start < min(exp_end, act_end) and same_json_value(exp_rows[exp_end - 1], act_rows[act_end - 1]):
                exp_end -= 1
                act_end -= 1
                pairs[exp_end] = act_end
            if start < min(exp_end, act_end):
                properties = schema_properties(item_schema)
                if len(properties) > 0 and all(
                    not is_object_schema(child) and not is_object_array_schema(child) for child in properties.values()
                ):
                    weight_rows = self._flat_ordered_weights(
                        gt_field,
                        start,
                        exp_rows[start:exp_end],
                        act_rows[start:act_end],
                        properties,
                    )
                else:
                    weight_rows = (
                        np.fromiter(
                            (matched_values(i, j) for j in range(start, act_end)),
                            dtype=np.int64,
                            count=act_end - start,
                        )
                        for i in range(start, exp_end)
                    )
                middle = _align_ordered_rows(exp_end - start, act_end - start, weight_rows)
                pairs.update({i + start: j + start for i, j in middle.items()})
            return pairs

        from scipy.optimize import linear_sum_assignment

        # An unordered parent still uses Hungarian assignment, with row
        # weights that reflect sequence alignment at the annotated child paths.
        shape = (len(exp_rows), len(act_rows))
        weights = np.fromiter(
            (matched_values(i, j) for i in range(shape[0]) for j in range(shape[1])),
            dtype=np.int32,
            count=shape[0] * shape[1],
        ).reshape(shape)
        expected_indices, predicted_indices = linear_sum_assignment(weights, maximize=True)
        return {int(i): int(j) for i, j in zip(expected_indices, predicted_indices, strict=True)}

    def _constant_range(
        self,
        gt_field: str,
        path: PairingPath,
        count: int,
        actual: Sequence[Mapping[PairingPath, Any]],
    ) -> bool:
        """A full column of hits contributes the same credit to every assignment."""
        lower, upper = -math.inf, math.inf
        name = _gt_rel_path(path)
        for i in range(count):
            ranges = self._ranges.get(f"{gt_field}[{i}].{name}")
            if ranges is None or len(ranges) != 1:
                return False
            lower, upper = max(lower, ranges[0][0]), min(upper, ranges[0][1])
            if lower > upper:
                return False
        return all(is_finite_number(row[path]) and lower <= row[path] <= upper for row in actual)

    def _flat_alternate_hits(
        self,
        actual: Sequence[Mapping[PairingPath, Any]],
        expected: Sequence[Mapping[PairingPath, Any]],
        paths: Sequence[PairingPath],
        gt_field: str,
    ) -> Iterator[Mapping[int, int]]:
        """Yield only value hits that the ordinary column comparison did not award."""
        indexed = []
        bounded = []
        pairwise = []
        for path in paths:
            field = path[-1]
            intervals: list[tuple[float, float, int]] = []
            owners = []
            values = []
            for j, row in enumerate(expected):
                canonical = row[path]
                if canonical is ABSENT:
                    continue
                gt = f"{gt_field}[{j}].{_gt_rel_path(path)}"
                alternatives = self._alt.get(gt, ())
                if (ranges := self._ranges.get(gt)) is not None:
                    options = _numeric_options(ranges, canonical, alternatives)
                    if options is None:
                        pairwise.append((j, path, gt, canonical, field))
                    else:
                        intervals.extend((lo, hi, j) for lo, hi in options)
                    continue
                if len(self._normalizers.get(gt, ())) > 0 or (
                    field in self._fuzzy and any(not same_json_value(v, canonical) for v in alternatives)
                ):
                    pairwise.append((j, path, gt, canonical, field))
                    continue
                for value in alternatives:
                    if not cell_match(canonical, value, field, fuzzy_field_thresholds=self._fuzzy):
                        owners.append(j)
                        values.append(value)
            if len(intervals) > 0:
                # Sort by lower endpoint. The running maximum upper endpoint
                # lets us skip expired prefixes even for overlapping intervals.
                intervals.sort()
                starts = [lo for lo, _, _ in intervals]
                ends = list(accumulate((hi for _, hi, _ in intervals), max))
                bounded.append((path, intervals, starts, ends))
            if len(values) > 0:
                # Exact JSON cells have transitive equivalence classes. Index
                # only noncanonical classes and count each gold cell once.
                ids = intern_cell_values([row[path] for row in actual], values)
                if ids is None:
                    for j in sorted(set(owners)):
                        gt = f"{gt_field}[{j}].{_gt_rel_path(path)}"
                        pairwise.append((j, path, gt, expected[j][path], field))
                else:
                    left, right = ids
                    by_value: dict[int, set[int]] = defaultdict(set)
                    for j, value_id in zip(owners, right, strict=True):
                        by_value[value_id].add(j)
                    indexed.append((left, by_value))

        for i, row in enumerate(actual):
            hits: dict[int, int] = defaultdict(int)
            for left, by_value in indexed:
                for j in by_value.get(left[i], ()):
                    hits[j] += 1
            for path, intervals, starts, ends in bounded:
                value = row[path]
                if is_finite_number(value):
                    for k in range(bisect_left(ends, value), bisect_right(starts, value)):
                        _, upper, j = intervals[k]
                        # Exact equality already earned this cell in assign_flat_rows.
                        if value <= upper and value != expected[j][path]:
                            hits[j] += 1
            for j, path, gt, canonical, field in pairwise:
                value = row[path]
                if value is not ABSENT and not cell_match(canonical, value, field, fuzzy_field_thresholds=self._fuzzy):
                    if self._value_match(gt, canonical, value, field):
                        hits[j] += 1
            yield hits

    def _flat_grounded_hits(
        self,
        actual: Sequence[Mapping[PairingPath, Any]],
        expected: Sequence[Mapping[PairingPath, Any]],
        paths: Sequence[PairingPath],
        pred_field: str,
        gt_field: str,
    ) -> Iterator[Mapping[int, int]]:
        """Yield each predicted row's grounded-cell counts by eligible gold row.

        Page and vertical span restrict the candidate search. The verdict uses
        the same value, evidence alternatives, IoU and envelope tests as scoring.
        """
        spans: dict[tuple[PairingPath, int], list[tuple[float, int]]] = defaultdict(list)
        heights: dict[tuple[PairingPath, int], float] = defaultdict(float)
        for j, row in enumerate(expected):
            for path in paths:
                if row[path] is ABSENT:
                    continue
                gt = f"{gt_field}[{j}].{_gt_rel_path(path)}"
                for group in self._ev_targets.get(gt, ()):
                    for page, (_, top, _, height), _ in group.targets:
                        key = (path, page)
                        spans[key].append((top, j))
                        heights[key] = max(heights[key], height)
        for page_spans in spans.values():
            page_spans.sort()
        for i, row in enumerate(actual):
            hits: dict[int, int] = defaultdict(int)
            for path in paths:
                value = row[path]
                if value is ABSENT:
                    continue
                pred = f"{pred_field}[{i}].{_gt_rel_path(path)}"
                candidates: set[int] = set()
                for page, (_, top, _, height) in self._pred_boxes.get(pred, ()):
                    key = (path, page)
                    entries = spans.get(key)
                    if entries is None:
                        continue
                    lo, hi = 0, len(entries)
                    if self._iou > 0:
                        lo = bisect_left(entries, (top - heights.get(key, 0.0), -1))
                        hi = bisect_right(entries, (top + height, len(expected)))
                    candidates.update(j for _, j in entries[lo:hi])
                for j in candidates:
                    gt = f"{gt_field}[{j}].{_gt_rel_path(path)}"
                    field = path_leaf(gt)
                    if self._value_match(gt, expected[j][path], value, field):
                        locations = self._locations_for_value(gt, value, field)
                        if self._match_grounding(pred, locations)[0]:
                            hits[j] += 1
            yield hits

    def _score_array(
        self,
        gt_field: str,
        pred_field: str,
        exp_rows: Any,
        act_rows: Any,
        schema: Mapping[str, Any],
        c: _Counts,
        *,
        ground: bool = True,
    ) -> None:
        # gt_field / pred_field are separate base paths: ground-truth cells (alt
        # values, evidence boxes) key off gt_field; predicted cells (citations)
        # key off pred_field. They differ once the outer array is reordered, so
        # threading both is what keeps nested grounding correct after a remap.
        exp_rows = as_rows(exp_rows)
        act_rows = as_rows(act_rows)
        subfield_names = array_subfield_names(schema)
        if len(subfield_names) == 0:
            return
        item_sch = array_item_properties(schema)
        uses_ordered_paths = gt_field in self._ordered_arrays or gt_field in self._ordered_array_ancestors
        # List-of-objects subfields recurse with their own alignment.
        # Dict-valued subfields recurse via ``_score_node`` (same as root).
        # Scalars and scalar lists stay opaque cells.
        object_array_names = [s for s in subfield_names if is_object_array_subfield(item_sch.get(s, {}))]
        object_names = [
            s for s in subfield_names if s not in object_array_names and is_object_subfield(item_sch.get(s, {}))
        ]
        cell_names = [s for s in subfield_names if s not in object_array_names and s not in object_names]
        # Opaque, object, and object-array cells are counted via ``lookup`` /
        # ``_score_pair`` below (omit with no ``default`` is not a cell).
        c.expected_rows += len(exp_rows)
        c.predicted_rows += len(act_rows)
        # Object-array subfields are counted by the recursion below, per matched
        # pair (and as one-sided misses for unmatched rows).
        match_for_exp: dict[int, int] = {}
        if len(exp_rows) > 0 and len(act_rows) > 0 and uses_ordered_paths:
            match_for_exp = self._align_annotated_rows(
                gt_field, pred_field, exp_rows, act_rows, {"type": "object", "properties": item_sch}
            )
        elif len(exp_rows) > 0 and len(act_rows) > 0:
            # Align on the same leaves F1 scores: opaque cells plus nested-object
            # children (not a 0/1 ``==`` on the whole object). Object-arrays add
            # their nested Hungarian cost. Scalar arrays stay one opaque cell.
            pairing_paths, path_schemas, _ = _item_pairing_fields(item_sch=item_sch, subfield_names=subfield_names)
            path_fuzzy = _fuzzy_for_paths(pairing_paths, fuzzy=self._fuzzy)
            # Per-cell predicates on this level can expand the
            # zero-cost graph, so skip the exact-row peel. Nested object-arrays
            # detect configured match for themselves when they add their cost.
            use_alts = self._gold_needs_configured_match(
                exp_rows=exp_rows, pairing_paths=pairing_paths, gt_field=gt_field, item_sch=item_sch
            )
            prefer_literal = any(is_array_schema(schema) for schema in path_schemas.values())
            if len(object_array_names) > 0 or len(object_names) > 0:
                # Nested scoring and grounding use the selected prediction index,
                # so keep all candidate pairs available to the assignment.
                cost = self._pairing_cost_matrix(
                    act_rows,
                    exp_rows,
                    item_sch=item_sch,
                    subfield_names=subfield_names,
                    gt_field=gt_field,
                    use_alts=use_alts,
                )
                if prefer_literal:
                    # List-valued cells can gain equivalent spellings through
                    # quote folding. Keep literal rows preferred in cost ties.
                    row_ind, col_ind = assign_rows_prefer_literal(cost, act_rows, exp_rows)
                else:
                    from scipy.optimize import linear_sum_assignment

                    row_ind, col_ind = linear_sum_assignment(cost)
                match_for_exp = {int(i): int(j) for j, i in zip(row_ind, col_ind, strict=True)}
            else:
                # Match flat rows on their values, including schema defaults.
                flat_act = list(_flatten_pairing_rows(act_rows, paths=pairing_paths, item_sch=item_sch))
                flat_exp = list(_flatten_pairing_rows(exp_rows, paths=pairing_paths, item_sch=item_sch))
                has_boxes = (
                    len(self._pred_boxes) > 0
                    and len(self._ev_boxes) > 0
                    and any(
                        f"{pred_field}[{i}].{k}" in self._pred_boxes for i in range(len(flat_act)) for k in cell_names
                    )
                    and any(f"{gt_field}[{i}].{k}" in self._ev_boxes for i in range(len(flat_exp)) for k in cell_names)
                )
                hits = (
                    self._flat_grounded_hits(flat_act, flat_exp, pairing_paths, pred_field, gt_field)
                    if has_boxes
                    else None
                )
                constant_fields: frozenset[PairingPath] = frozenset()
                if gt_field in self._range_arrays:
                    use_alts = True
                    constant_fields = frozenset(
                        path for path in pairing_paths if self._constant_range(gt_field, path, len(flat_exp), flat_act)
                    )
                alternates = None
                if use_alts:
                    varying = [path for path in pairing_paths if path not in constant_fields]
                    alternates = self._flat_alternate_hits(flat_act, flat_exp, varying, gt_field)
                if has_boxes or prefer_literal or use_alts:
                    # Alternatives can change the primary optimum. Grounding and literal
                    # row identity can distinguish otherwise tied assignments.
                    act_indices: Sequence[int] = range(len(flat_act))
                    exp_indices: Sequence[int] = range(len(flat_exp))
                else:
                    assignment = peel_exact_row_matches(
                        flat_act,
                        flat_exp,
                        subfields=pairing_paths,
                        fuzzy_field_thresholds=path_fuzzy,
                    )
                    match_for_exp = {i: j for j, i in assignment.pairs}
                    act_indices = assignment.unmatched_actual_indices
                    exp_indices = assignment.unmatched_expected_indices
                if len(act_indices) > 0 and len(exp_indices) > 0:
                    row_ind, col_ind = assign_flat_rows(
                        [flat_act[j] for j in act_indices],
                        [flat_exp[i] for i in exp_indices],
                        subfields=pairing_paths,
                        fuzzy_field_thresholds=path_fuzzy,
                        prefer_literal=prefer_literal,
                        field_path=gt_field,
                        absent=ABSENT,
                        alternate_hits=alternates,
                        constant_fields=constant_fields,
                        grounded_hits=hits,
                        indexed=len(act_indices) * len(exp_indices) > _GROUNDED_MAX_CELLS,
                    )
                    match_for_exp.update(
                        (exp_indices[i], act_indices[j]) for j, i in zip(row_ind, col_ind, strict=True)
                    )
        matched_act = set(match_for_exp.values())
        for i, erow in enumerate(exp_rows):
            ed = erow if isinstance(erow, Mapping) else {}
            mj = match_for_exp.get(i)
            if mj is not None:
                ad = act_rows[mj] if isinstance(act_rows[mj], Mapping) else {}
                for s in subfield_names:
                    child_schema = item_sch.get(s, {})
                    in_e, child_ev = lookup(ed, s, child_schema)
                    in_a, child_av = lookup(ad, s, child_schema)
                    self._score_pair(
                        f"{gt_field}[{i}].{s}",
                        f"{pred_field}[{mj}].{s}",
                        in_e,
                        child_ev,
                        in_a,
                        child_av,
                        child_schema,
                        c,
                        ground=ground,
                    )
            else:
                self._count_unmatched_nested(
                    f"{gt_field}[{i}]",
                    ed,
                    item_sch,
                    subfield_names,
                    c,
                    expected=True,
                    ground=ground,
                )
        for j, arow in enumerate(act_rows):
            if j in matched_act:
                continue
            ad = arow if isinstance(arow, Mapping) else {}
            self._count_unmatched_nested(
                f"{pred_field}[{j}]",
                ad,
                item_sch,
                subfield_names,
                c,
                expected=False,
                ground=ground,
            )

    def _score_scalar_cell(
        self, gt_path: str, pred_path: str, ev: Any, av: Any, c: _Counts, *, ground: bool = True
    ) -> None:
        leaf = path_leaf(gt_path)
        c.expected += 1
        if ground:
            self._note_grounded_expected(gt_path, c)
            self._note_grounded_claim(gt_path, pred_path, c)
            ev_pages = self._ev_pages.get(gt_path)
            if ev_pages is not None and len(ev_pages) > 0:
                c.p_expected += 1
                pred_pages = self._pred_pages.get(pred_path)
                if pred_pages is not None and len(pred_pages) > 0:
                    c.p_claims += 1
        self._score_cell(gt_path, pred_path, ev, av, leaf, c, ground=ground)
        c.predicted += 1

    def _score_pair(
        self,
        gt_path: str,
        pred_path: str,
        in_e: bool,
        ev: Any,
        in_a: bool,
        av: Any,
        schema: Mapping[str, Any],
        c: _Counts,
        *,
        ground: bool = True,
    ) -> None:
        # ``in_e``/``in_a`` are ``lookup`` presence (schema ``default`` already
        # applied). ``_score_node`` / ``_count_subtree`` pick the scorer from
        # ``schema``.
        if in_e and in_a:
            self._score_node(gt_path, pred_path, ev, av, schema, c, ground=ground)
        elif in_e:
            self._count_subtree(gt_path, ev, schema, c, expected=True, ground=ground)
        elif in_a:
            self._count_subtree(pred_path, av, schema, c, expected=False, ground=ground)
        # neither: both absent is not a cell.

    def _score_node(
        self,
        gt_path: str,
        pred_path: str,
        ev: Any,
        av: Any,
        schema: Mapping[str, Any],
        c: _Counts,
        *,
        ground: bool = True,
    ) -> None:
        # Schema type chooses Hungarian vs object-walk vs scalar. ``as_rows`` /
        # ``{}`` coerce a mismatched instance after that choice.
        if is_array_schema(schema):
            # List-of-objects: Hungarian table. Primitive arrays (string[] /
            # number[] / …, including null combinators and empty
            # items.properties) are one opaque cell, the same as a string field.
            if is_object_array_schema(schema):
                self._score_array(gt_path, pred_path, ev, av, schema, c, ground=ground)
            else:
                self._score_scalar_cell(gt_path, pred_path, ev, av, c, ground=ground)
            return
        if is_object_schema(schema):
            props = schema_properties(schema)
            ed = ev if isinstance(ev, Mapping) else {}
            ad = av if isinstance(av, Mapping) else {}
            keys = list(props.keys())
            if len(keys) == 0:
                self._score_scalar_cell(gt_path, pred_path, ev, av, c, ground=ground)
                return
            for key in keys:
                child_gt = f"{gt_path}.{key}" if len(gt_path) > 0 else key
                child_pred = f"{pred_path}.{key}" if len(pred_path) > 0 else key
                child_schema = props.get(key, {})
                in_e, child_ev = lookup(ed, key, child_schema)
                in_a, child_av = lookup(ad, key, child_schema)
                self._score_pair(child_gt, child_pred, in_e, child_ev, in_a, child_av, child_schema, c, ground=ground)
            return
        self._score_scalar_cell(gt_path, pred_path, ev, av, c, ground=ground)

    def score_root(
        self,
        expected: Mapping[str, Any],
        actual: Mapping[str, Any],
        schema_props: Mapping[str, Any],
        *,
        include_bbox_area: bool = False,
    ) -> _Counts:
        c = _Counts(bbox_area=_BBoxArea() if include_bbox_area else None)
        # Schema names first: a defaulted field omitted on both sides must still
        # compare. Only schema keys earn recall; an off-schema root key is one
        # opaque predicted cell, nested ones are ignored (#94).
        names = (set(schema_props) | set(expected) | set(actual)) - RESERVED_OUTPUT_KEYS
        for name in sorted(names):
            schema = schema_props.get(name, {})
            in_e, ev = lookup(expected, name, schema)
            in_a, av = lookup(actual, name, schema)
            self._score_pair(name, name, in_e, ev, in_a, av, schema, c)
        if self._diagnostics is not None:
            # Containers and scalar-array elements can have overlays without a graded alignment.
            for path in sorted(self._ev_pages.keys() - {row.gt_path for row in self._diagnostics}):
                self._diagnostics.append(self._diagnostic(path, None, None))
            for path in sorted(self._pred_pages.keys() - {row.pred_path for row in self._diagnostics}):
                self._diagnostics.append(self._diagnostic(None, path, None))
        return c


def build_rule_indexes(
    field_rules: list[ExtractFieldTestRule],
) -> tuple[
    dict[str, list[Any]],
    BoxIndex,
    dict[str, set[int]],
    dict[str, tuple[str, ...]],
]:
    """field_path -> alternate values; -> evidence boxes; -> evidence pages; -> normalizers.

    ``pages`` is a superset of the pages implied by ``boxes``: it holds every
    page any evidence entry carries, even entries with no bbox, so a page-only
    annotation still makes a cell page-gradeable.
    """
    alt: dict[str, list[Any]] = {}
    boxes: BoxIndex = {}
    pages: dict[str, set[int]] = {}
    normalizers: dict[str, tuple[str, ...]] = {}
    for rule in field_rules:
        path = rule.field_path
        if rule.normalizers:
            normalizers[path] = tuple(rule.normalizers)
        entries = iter_rule_evidence(rule)
        vals = [value for e in entries if (value := e.scoring_value) is not None]
        if vals:
            alt.setdefault(path, []).extend(vals)
        for e in entries:
            if e.page is not None:
                pages.setdefault(path, set()).add(int(e.page))
                parsed = validated_bbox(e.bbox) if e.bbox is not None else None
                if parsed is not None:
                    boxes.setdefault(path, []).append((int(e.page), parsed))
    return alt, boxes, pages, normalizers


def build_evidence_targets(field_rules: Sequence[ExtractFieldTestRule]) -> TargetIndex:
    """Map field paths to their evidence targets.

    Per rule and page, a ``coarse`` entry is an envelope whose parts are the
    precise entries with at least ENVELOPE_PART_CONTAINMENT of their area
    inside it (the lines of a value printed on several lines); a precise
    entry enclosed by no envelope is a target of its own with no parts. A
    precise entry that is essentially the envelope itself (IoU >=
    ENVELOPE_DUPLICATE_IOU) is folded into it. Every path indexed by
    ``build_rule_indexes`` with box evidence gets at least one target.
    """
    items: dict[str, list[tuple[int, BBox, bool]]] = {}
    for rule in field_rules:
        for e in iter_rule_evidence(rule):
            if e.page is None or e.bbox is None:
                continue
            parsed = validated_bbox(e.bbox)
            if parsed is None:
                continue
            items.setdefault(rule.field_path, []).append((int(e.page), parsed, bool(e.coarse)))
    return {path: group_evidence_targets(entries) for path, entries in items.items()}


def build_value_evidence(
    field_rules: Sequence[ExtractFieldTestRule],
    *,
    normalize_dates: bool,
) -> dict[str, Sequence[ValueEvidence]]:
    """Group locations by reading, including each reading's numeric interval.

    Keep field-wide grounding for a single located answer on fields without
    bounds. On bounded fields, even a single location belongs to its reading.
    Untagged locations can provide shared evidence or lines inside envelopes.
    """
    result: dict[str, Sequence[ValueEvidence]] = {}
    for rule in field_rules:
        entries = iter_rule_evidence(rule)
        if len(entries) == 0 or (len(entries) == 1 and (entries[0].page is None or entries[0].numeric_bounds is None)):
            continue
        entries_by_value: list[tuple[Any, NumericInterval | None, set[int], list[LocatedBox]]] = []
        bounded = False
        for entry in entries:
            bounds = entry.numeric_bounds
            bounded = bounded or bounds is not None
            page = entry.page
            if page is None:
                continue
            value = entry.scoring_value
            if normalize_dates:
                value = normalize_dates_deep(value)
            for group_value, group_bounds, group_pages, group_boxes in entries_by_value:
                if group_bounds == bounds and same_json_value(group_value, value):
                    pages, boxes = group_pages, group_boxes
                    break
            else:
                pages, boxes = set(), []
                entries_by_value.append((value, bounds, pages, boxes))
            box = validated_bbox(entry.bbox) if entry.bbox is not None else None
            if box is None:
                pages.add(page)
            else:
                boxes.append(LocatedBox(page, box, entry.coarse, entry.layer))
        if len(entries_by_value) == 0 or (
            not bounded and sum(value is not None for value, _, _, _ in entries_by_value) < 2
        ):
            continue

        shared_boxes = next(
            (boxes for value, bounds, _, boxes in entries_by_value if value is None and bounds is None),
            [],
        )
        shared_geometry = [box.geometry for box in shared_boxes]
        value_targets: list[ValueEvidence] = []
        for value, bounds, pages, boxes in entries_by_value:
            geometry = [box.geometry for box in boxes]
            if value is None and bounds is None:
                # Group both sets to detect shared lines inside tagged envelopes
                # and shared envelopes that would absorb tagged lines. Keep only
                # the shared targets whose geometry is independent.
                all_boxes = [box.geometry for _, _, _, group_boxes in entries_by_value for box in group_boxes]
                all_targets = {(page, box, frozenset(parts)) for page, box, parts in group_evidence_targets(all_boxes)}
                targets = tuple(
                    (page, box, parts)
                    for page, box, parts in group_evidence_targets(geometry)
                    if (page, box, frozenset(parts)) in all_targets
                )
                anchors = {(page, box) for page, box, _ in targets}
                owned = [box for box in boxes if (box.page, box.box) in anchors]
            else:
                targets = tuple(group_evidence_targets(geometry, parts_only=shared_geometry))
                owned = list(boxes)
            # Keep precise boxes folded into a coarse target, including near-
            # duplicates. A layer may grade the ink and the envelope separately.
            envelopes = [box for box in owned if box.coarse]
            owned.extend(
                box
                for box in shared_boxes
                if not box.coarse
                and box not in owned
                and any(
                    box.page == outer.page and contained_fraction_xywh(box.box, outer.box) >= ENVELOPE_PART_CONTAINMENT
                    for outer in envelopes
                )
            )
            target_pages = pages | {page for page, _, _ in targets}
            value_targets.append(ValueEvidence(value, frozenset(target_pages), targets, tuple(owned), bounds))
        result[rule.field_path] = tuple(value_targets)
    return result


def group_evidence_targets(
    entries: Sequence[_EvidenceBox],
    *,
    parts_only: Sequence[_EvidenceBox] = (),
) -> Sequence[EvidenceTarget]:
    """Group coarse/precise evidence boxes on a page into envelope targets.

    Per page, a ``coarse`` entry is an envelope whose parts are the precise
    entries with at least ENVELOPE_PART_CONTAINMENT of their area inside it; a
    precise entry enclosed by no envelope is a target of its own with no parts.
    A precise entry that is essentially the envelope itself (IoU >=
    ENVELOPE_DUPLICATE_IOU) is folded into it.
    """
    out: list[EvidenceTarget] = []
    for page in dict.fromkeys(p for p, _, _ in entries):
        precise = [b for p, b, coarse in entries if p == page and not coarse]
        parts_candidates = [*precise, *(b for p, b, coarse in parts_only if p == page and not coarse)]
        enclosed: set[int] = set()
        for p, box, coarse in entries:
            if p != page or not coarse:
                continue
            parts: list[BBox] = []
            for i, pb in enumerate(parts_candidates):
                if contained_fraction_xywh(pb, box) < ENVELOPE_PART_CONTAINMENT:
                    continue
                enclosed.add(i)
                if iou_xywh(pb, box) < ENVELOPE_DUPLICATE_IOU:
                    parts.append(pb)
            out.append((page, box, tuple(parts)))
        out.extend((page, b, ()) for i, b in enumerate(precise) if i not in enclosed)
    return out


def _touching_union(box: BBox, boxes: Sequence[BBox]) -> BBox | None:
    """Only citations overlapping the envelope contribute to its union."""
    return union_xywh([pb for pb in boxes if _inter_xywh(box, pb) > 0.0])


def _locations(boxes: Sequence[PageBBox], pages: set[int]) -> list[ReportLocation]:
    locations: list[ReportLocation] = list(boxes)
    locations.extend((page, None) for page in sorted(pages - {p for p, _ in boxes}))
    return locations


def _best_iou(locations: Sequence[ValueEvidence], pred: Sequence[PageBBox]) -> float:
    """Geometric overlap only. The verdict also requires value and envelope-part matches."""
    best = 0.0
    for page, box, parts in chain.from_iterable(group.targets for group in locations):
        boxes = [pb for pp, pb in pred if pp == page]
        if len(parts) > 0:
            union = _touching_union(box, boxes)
            if union is not None:
                boxes.append(union)
        for candidate in boxes:
            best = max(best, iou_xywh(box, candidate))
    return best


def evidence_target_hit(target: EvidenceTarget, pred: Sequence[PageBBox], *, iou_threshold: float) -> bool:
    """Match one evidence target against citation boxes.

    A target with no parts matches one citation box at IoU >= threshold.
    For an envelope with parts, one citation box or the union of several
    boxes must meet the IoU threshold. Each part must also have at least
    ENVELOPE_PART_COVERAGE of its area covered by some citation box.
    """
    page, box, parts = target
    boxes = [pb for pp, pb in pred if pp == page]
    if len(boxes) == 0:
        return False
    if any(iou_xywh(box, pb) >= iou_threshold for pb in boxes):
        covered = True
    elif len(parts) > 0:
        union = _touching_union(box, boxes)
        covered = union is not None and iou_xywh(box, union) >= iou_threshold
    else:
        covered = False
    if not covered:
        return False
    return all(any(contained_fraction_xywh(part, pb) >= ENVELOPE_PART_COVERAGE for pb in boxes) for part in parts)


def index_citations(
    field_citations: list[Any],
) -> tuple[BoxIndex, dict[str, set[int]]]:
    """field_path -> citation boxes; field_path -> citation pages.

    A page-only citation (page present, bbox missing) is indexed for pages but
    not for boxes, so it can satisfy a page match without ever being credited as
    a bbox match.
    """
    boxes: BoxIndex = {}
    pages: dict[str, set[int]] = {}
    for cit in field_citations or []:
        path = cit.get("field_path") if isinstance(cit, dict) else getattr(cit, "field_path", None)
        page = cit.get("page") if isinstance(cit, dict) else getattr(cit, "page", None)
        bbox = cit.get("bbox") if isinstance(cit, dict) else getattr(cit, "bbox", None)
        if not path or page is None:
            continue
        pages.setdefault(path, set()).add(int(page))
        parsed = validated_bbox(bbox) if isinstance(bbox, (list, tuple)) else None
        if parsed is not None:
            boxes.setdefault(path, []).append((int(page), parsed))
    return boxes, pages


def _prf(tp: int, denom_p: int, denom_r: int) -> tuple[float, float, float]:
    precision = tp / denom_p if denom_p else 0.0
    recall = tp / denom_r if denom_r else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def compute_unified_evidence_metrics(
    expected_output: Any,
    extracted_data: Any,
    field_rules: list[ExtractFieldTestRule],
    field_citations: list[Any] | None = None,
    data_schema: dict[str, Any] | None = None,
    *,
    fuzzy_field_thresholds: Mapping[str, float] | None = None,
    normalize_dates: bool = True,
    bbox_iou_threshold: float = 0.5,
    graded_cells: list[GradedCell] | None = None,
    grounding_diagnostics: list[GroundingDiagnostic] | None = None,
    value_cells: MutableSequence[ValueCell] | None = None,
    include_grounding_pr: bool = True,
) -> list[MetricValue]:
    """Value + grounded precision/recall/F1 with per-array row alignment.

    Returns an empty list when either side is not a dict (no array structure to
    score), matching ``array_record``'s ``counts is None`` guard.

    Pass a list as ``graded_cells`` to collect the per-cell verdicts the pass
    would otherwise discard (see ``GradedCell``). It is a pure side-channel: the
    metrics and their metadata are identical either way.

    ``grounding_diagnostics`` adds the aligned paths, eligible locations and IoU
    for detailed reporting, including annotations without a grading claim.

    ``include_grounding_pr`` also enables continuous bbox precision and recall
    over correct readings with eligible box evidence.

    ``value_cells`` collects every Value-F1 leaf, including one-sided misses
    and cells with no citations. Paths address the normalized scoring inputs.
    """
    source_data, source_schema, source_rules = extracted_data, data_schema, field_rules
    removed_paths: set[str] = set()
    expected_output, extracted_data, data_schema, field_rules = project_evaluation_fields(
        expected_output,
        extracted_data,
        data_schema,
        field_rules,
        removed_paths=removed_paths,
    )
    field_citations = project_evaluation_citations(
        source_data,
        source_schema,
        source_rules,
        field_citations or [],
        removed_paths=removed_paths,
    )
    expected = unwrap_value(expected_output, data_schema=data_schema)
    actual = unwrap_value(extracted_data, data_schema=data_schema)
    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return []
    if normalize_dates:
        expected = normalize_dates_deep(expected)
        actual = normalize_dates_deep(actual)

    fuzzy = dict(DEFAULT_FUZZY_FIELD_THRESHOLDS if fuzzy_field_thresholds is None else fuzzy_field_thresholds)
    alt, ev_boxes, ev_pages, normalizers = build_rule_indexes(field_rules)
    ev_targets = build_value_evidence(
        field_rules,
        normalize_dates=normalize_dates,
    )
    field_targets = build_evidence_targets([rule for rule in field_rules if rule.field_path not in ev_targets])
    for path, pages in ev_pages.items():
        if path not in ev_targets:
            ev_targets[path] = (
                ValueEvidence(
                    value=None,
                    pages=frozenset(pages),
                    targets=field_targets.get(path, ()),
                ),
            )
    if normalize_dates:
        alt = {p: normalize_dates_deep(v) for p, v in alt.items()}
    pred_boxes, pred_pages = index_citations(field_citations or [])
    # Same inliner extract GT lint uses: root ``#/$defs/X`` (and ``definitions``).
    resolved = resolve_refs(data_schema) if isinstance(data_schema, Mapping) else {}
    schema_props = schema_properties(resolved)

    c = Scorer(
        alt_values=alt,
        evidence_boxes=ev_boxes,
        evidence_pages=ev_pages,
        normalizers=normalizers,
        numeric_ranges=_numeric_ranges(field_rules),
        pred_boxes=pred_boxes,
        pred_pages=pred_pages,
        fuzzy=fuzzy,
        iou_threshold=bbox_iou_threshold,
        graded_cells=graded_cells,
        diagnostics=grounding_diagnostics,
        annotated=frozenset(r.field_path for r in field_rules) if grounding_diagnostics is not None else frozenset(),
        value_cells=value_cells,
        evidence_targets=ev_targets,
        ordered_arrays=_ordered_record_paths(field_rules, resolved),
    ).score_root(expected, actual, schema_props, include_bbox_area=include_grounding_pr)
    if c.expected == 0 and c.predicted == 0:
        return []

    vp, vr, vf1 = _prf(c.v_correct, c.predicted, c.expected)
    meta = {
        "v_correct": c.v_correct,
        "expected_cells": c.expected,
        "predicted_cells": c.predicted,
        "g_correct": c.g_correct,
        "grounded_expected_cells": c.g_expected,
        "grounded_pred_claims": c.g_claims,
        "p_correct": c.p_correct,
        "page_expected_cells": c.p_expected,
        "page_pred_claims": c.p_claims,
        "expected_rows": c.expected_rows,
        "predicted_rows": c.predicted_rows,
        "bbox_iou_threshold": bbox_iou_threshold,
        "grounded_incomplete": False,
        "value_incomplete": False,
    }
    metrics = [
        MetricValue(metric_name="extract_unified_value_precision", value=vp, metadata={**meta, "tp": c.v_correct}),
        MetricValue(metric_name="extract_unified_value_recall", value=vr, metadata={**meta, "tp": c.v_correct}),
        MetricValue(metric_name="extract_unified_value_f1", value=vf1, metadata=meta),
    ]
    # Page evidence alone suffices for page credit. Box grounding also requires IoU.
    if c.p_expected > 0:
        pp, pr, pf1 = _prf(c.p_correct, c.p_claims, c.p_expected)
        if include_grounding_pr:
            metrics.extend(
                [
                    MetricValue(
                        metric_name="extract_unified_page_precision", value=pp, metadata={**meta, "tp": c.p_correct}
                    ),
                    MetricValue(
                        metric_name="extract_unified_page_recall", value=pr, metadata={**meta, "tp": c.p_correct}
                    ),
                ]
            )
        metrics.append(MetricValue(metric_name="extract_unified_page_f1", value=pf1, metadata=meta))
    # Grounding is only defined where the ground truth carries bounding boxes.
    # A document whose GT has NO evidence bbox (``c.g_expected == 0``) cannot be
    # scored for grounding at all, so we emit NO ``*_grounded_*`` metric for it
    # -- rather than a 0.0 that the runner would average in as if the pipeline
    # had failed to ground. This makes the dataset-level grounded P/R/F1 an
    # average over bbox-bearing documents only (mirroring how the runner already
    # excludes docs that don't emit a metric). Within a bbox-bearing document the
    # same principle applies per cell: precision's denominator (``g_claims``)
    # only counts citation-bbox claims on cells aligned to a bbox-bearing GT
    # cell, so a sparsely annotated GT (few bbox cells among many value-only
    # cells) grades only what it can verify instead of pinning precision to ~0.
    # A document whose GT *does* carry boxes but whose prediction emits none on
    # those cells still scores 0.0 here (``g_claims``/``g_correct == 0``): that
    # is a real grounding miss and the 0.0 is kept.
    if c.g_expected > 0:
        gp, gr, gf1 = _prf(c.g_correct, c.g_claims, c.g_expected)
        if include_grounding_pr:
            metrics.extend(
                [
                    MetricValue(
                        metric_name="extract_unified_grounded_precision", value=gp, metadata={**meta, "tp": c.g_correct}
                    ),
                    MetricValue(
                        metric_name="extract_unified_grounded_recall", value=gr, metadata={**meta, "tp": c.g_correct}
                    ),
                ]
            )
        metrics.append(MetricValue(metric_name="extract_unified_grounded_f1", value=gf1, metadata=meta))
    area = c.bbox_area
    if area is not None and area.fields > 0:
        for name, total in (
            ("extract_unified_bbox_precision", area.precision_sum),
            ("extract_unified_bbox_recall", area.recall_sum),
        ):
            metrics.append(
                MetricValue(
                    metric_name=name,
                    value=total / area.fields,
                    metadata={"score_sum": total, "score_count": area.fields},
                ),
            )
    return metrics
