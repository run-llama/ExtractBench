"""JSON subset matching metric for extract evaluation.

Ports json_subset_match_score from extract-tests with date normalization support.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from autoevals.number import NumericDiff
from autoevals.string import EmbeddingSimilarity, Levenshtein
from dateutil import parser as date_parser

from extract_bench.evaluation.metrics.field_grounding.evidence_comparator import stable_value_key

if TYPE_CHECKING:
    import numpy as np
    from scipy import sparse

_COMMA_WS_RE = re.compile(r"\s*,\s*")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{10,}")

# A replacement supplies explicit year-month-day order to the parser.
_DATE_PATTERNS = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"\d{4}-\d{1,2}-\d{1,2}", None),  # 2024-03-04 or 2024-3-4
        (r"\d{1,2}/\d{1,2}/\d{4}", None),  # 03/04/2024 or 3/4/2024
        (r"\d{1,2}/\d{1,2}/\d{2}\b", None),  # 03/04/24 or 3/4/24
        (
            r"\A\s*(?P<day>[0-9]{1,2})\.(?P<month>[0-9]{1,2})\.(?P<year>[0-9]{4})\s*\Z",
            r"\g<year>-\g<month>-\g<day>",
        ),  # 04.03.2024 or 4.3.2024
        (r"\d{1,2}-\d{1,2}-\d{4}", None),  # 03-04-2024 or 3-4-2024
        (r"\d{1,2}-\d{1,2}-\d{2}\b", None),  # 03-04-24 or 3-4-24
        (r"[A-Za-z]+ \d{1,2},? \d{4}", None),  # March 4, 2024 or Mar 04 2024
        (r"[A-Za-z]+\.? [A-Za-z]+\.? \d{1,2},? \d{4}", None),  # Monday March 4 2024 or Mon. Mar. 04, 2024
        (r"\d{1,2} [A-Za-z]+ \d{4}", None),  # 4 March 2024 or 04 Mar 2024
    )
)

# Date normalization runs on every string leaf of both sides, and both metric
# families walk the same document repeatedly (the accuracy metric alone runs
# once overall, once per top-level field, and once per declared metric group).
# The rewrite is a pure function of the string, so the same leaf text resolves
# to the same answer every time; memoizing it turns those repeats into a dict
# hit. Bounded so a pathological corpus cannot grow the table without limit,
# and keyed on the whole string so the key is complete.
_DATE_CACHE_MAX_ENTRIES = 200_000


@lru_cache(maxsize=_DATE_CACHE_MAX_ENTRIES)
def _normalize_date_text(date_str: str) -> str:
    """Date-normalize a string of date-plausible length. See ``normalize_date_string``."""
    if date_str.isdigit():
        return date_str

    # Long digit runs (10+) are almost certainly IDs, not dates.
    if _LONG_DIGIT_RUN_RE.search(date_str):
        return date_str

    # Normalize comma spacing on the probe so unparseable values keep the original text.
    probe = _COMMA_WS_RE.sub(", ", date_str) if "," in date_str else date_str
    for pattern, replacement in _DATE_PATTERNS:
        match = pattern.search(probe)
        if match is None:
            continue
        if replacement is not None:
            probe = match.expand(replacement)
        break
    else:
        return date_str

    try:
        parsed = date_parser.parse(probe, fuzzy=False)
        if parsed.year < 1900 or parsed.year > 2100:
            return date_str
        return str(parsed.strftime("%Y-%m-%d"))
    except (ValueError, TypeError, date_parser.ParserError, OverflowError):
        return date_str


def normalize_date_string(date_str: Any) -> Any:
    """Normalise a date string to ISO format (YYYY-MM-DD).

    Returns the input unchanged if it does not look like a date.
    """
    if not isinstance(date_str, str):
        return date_str
    # Length gate ahead of the memo so long strings -- descriptions, addresses,
    # the bulk of a long array -- neither take a cache slot nor pay a lookup.
    if len(date_str) < 4 or len(date_str) > 50:
        return date_str
    return _normalize_date_text(date_str)


# Normalize the legacy rendering-provider NPI key on both sides before comparison.
_RENDERING_PROVIDER_KEY = "rendering_provider"
_NPI_OLD_KEY = "rendering_provider_identification_number"
_NPI_NEW_KEY = "provider_npi"


def _normalize_rendering_provider(rp: Any) -> Any:
    """Rename the old NPI key to the new one inside a rendering_provider dict."""
    if not isinstance(rp, dict) or _NPI_OLD_KEY not in rp:
        return rp
    return {(_NPI_NEW_KEY if k == _NPI_OLD_KEY else k): v for k, v in rp.items()}


# Back-compat shapes for payment_details entries seen in v0.3-rough-draft GTs.
# Some GTs use `checks: [<dict>]` (plural list) instead of `check: <dict>`.
# Some GTs put `check_amount` / `check_date` / `payment_method` flat on the
# entry instead of nested under `check`. Some also surface payee information
# as flat `provider_id` / `provider_name` / `provider_address` at the entry
# level instead of nested under `payee`.
#
# Check numbers serve as identity keys at the PaymentDetails level.
# Lift legacy nested check numbers before comparison.
_PAYMENT_DETAILS_KEY = "payment_details"
_FLAT_CHECK_FIELDS = ("check_amount", "check_date", "payment_method")


def _normalize_payment_details_entry(entry: Any) -> Any:
    """Rewrite legacy payment_details shapes into the current schema shape."""
    if not isinstance(entry, dict):
        return entry
    out = dict(entry)

    # checks: [<dict>] -> check: <dict>. Take the first element if multi.
    if "checks" in out and "check" not in out:
        checks = out["checks"]
        if isinstance(checks, list) and checks and isinstance(checks[0], dict):
            # Copy: ``out`` is only a shallow copy of ``entry``, so ``checks[0]``
            # is still the caller's dict and later rewrites of ``out["check"]``
            # would reach back into the input.
            out["check"] = dict(checks[0])
            out.pop("checks", None)

    # Flat check_* fields -> nested check: {...}.
    flat_check = {k: out.pop(k) for k in _FLAT_CHECK_FIELDS if k in out}
    if flat_check:
        existing_check = out.get("check")
        existing: dict[Any, Any] = existing_check if isinstance(existing_check, dict) else {}
        out["check"] = {**flat_check, **existing}

    # Lift check.check_number to top-level check_number. Schema moved
    # check_number out of the nested Check object; gold files still nest it.
    # Top-level value (if already present) wins over the nested fallback.
    nested_check = out.get("check") if isinstance(out.get("check"), dict) else None
    if nested_check is not None and "check_number" in nested_check:
        nested_value = nested_check["check_number"]
        # Rebuild the nested check without check_number instead of pop()-ing it:
        # ``out`` is only a shallow copy of ``entry``, so ``out["check"]`` may be
        # the caller's dict. Popping mutates the caller's input, so a second score
        # of the same objects sees ground truth that no longer carries the nested
        # check_number. Assigning a fresh dict leaves ``entry`` untouched.
        out["check"] = {k: v for k, v in nested_check.items() if k != "check_number"}
        if "check_number" not in out:
            out["check_number"] = nested_value

    # Flat provider_* fields -> nested payee: {...}, only if no existing payee.
    if not isinstance(out.get("payee"), dict):
        payee: dict[str, Any] = {}
        provider_id = out.pop("provider_id", None)
        provider_name = out.pop("provider_name", None)
        provider_address = out.pop("provider_address", None)
        if provider_id is not None:
            if isinstance(provider_id, str) and re.fullmatch(r"\d{10}", provider_id):
                payee["payee_npi"] = provider_id
            else:
                payee["payee_tin"] = provider_id
        if provider_name is not None:
            payee["payee_name"] = provider_name
        if provider_address is not None:
            if isinstance(provider_address, dict):
                payee["payee_address"] = provider_address
            else:
                payee["payee_address"] = {"payee_address_one": provider_address}
        if payee:
            out["payee"] = payee

    return out


def normalize_field_aliases(obj: Any) -> Any:
    """Recursively rewrite back-compat field aliases on both expected and actual.

    Only dicts and lists can carry an alias, so leaves are returned in place
    rather than through a recursive call. Leaves are the bulk of every
    document, and this walk runs once per side per scored subtree.
    """
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for key, value in obj.items():
            if key == _RENDERING_PROVIDER_KEY:
                normalized = _normalize_rendering_provider(value)
            elif key == _PAYMENT_DETAILS_KEY and isinstance(value, list):
                normalized = [_normalize_payment_details_entry(entry) for entry in value]
            else:
                normalized = value
            result[key] = normalize_field_aliases(normalized) if isinstance(normalized, (dict, list)) else normalized
        return result
    if isinstance(obj, list):
        return [normalize_field_aliases(item) if isinstance(item, (dict, list)) else item for item in obj]
    return obj


# Field names that identify a record so list elements can be paired by
# identity instead of by index. Conservative on purpose: only keys that are
# unambiguously identifiers — generic ``name`` or ``date`` would false-pair.
_IDENTITY_FIELD_NAMES: tuple[str, ...] = (
    "claim_number",
    "claim_id",
    "check_number",
    "invoice_number",
    "payment_id",
    "record_id",
)


def _record_identity(record: Any) -> str | None:
    """Return a normalized identity string for a record, or ``None`` if no
    identity field carries a non-empty value.

    Used by the list-pairing logic so a list of records with mismatched
    *position* but matching *identity* is scored against the right
    counterpart, not the one that happens to live at the same index.
    """
    if not isinstance(record, dict):
        return None
    for k in _IDENTITY_FIELD_NAMES:
        v = record.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            s = v.strip()
            if s:
                return s.lower()
        else:
            s = str(v).strip()
            if s:
                return s.lower()
    return None


# A value that is entirely one number (optionally with thousands separators,
# a decimal part, or a trailing dot). Full-match only — substring extraction
# would equate "INV-100" with "100".
_FULL_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _is_nullable_numeric_field(schema_node: Any) -> bool:
    """True when a field's JSON Schema shape is a nullable number.

    Recognizes both idiomatic Pydantic/JSON Schema encodings used across
    extract test cases:

    * ``{"anyOf": [{"type": "number"}, {"type": "null"}], "default": null}``
    * ``{"anyOf": [{"type": "null"}, {"type": "number"}], ...}`` (order-agnostic)
    * ``{"type": ["number", "null"]}`` / ``{"type": ["null", "number"]}``

    Only the shape gate — the ``default`` clause is not required. Callers use
    this to treat ``0`` / ``0.0`` and ``None`` as equivalent on such fields,
    because "not present on this row" and "amount = zero" are not distinguished
    semantically in financial extraction ground truth.
    """
    if not isinstance(schema_node, dict):
        return False
    any_of = schema_node.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2:
        types = {branch.get("type") for branch in any_of if isinstance(branch, dict)}
        if types == {"number", "null"}:
            return True
    type_field = schema_node.get("type")
    if isinstance(type_field, list) and set(type_field) == {"number", "null"}:
        return True
    return False


def _normalize_nullable_numeric(value: Any) -> Any:
    """Collapse ``0`` / ``0.0`` to ``None`` on nullable numeric fields.

    Everything else (non-zero numbers, non-numeric types) is returned as-is.
    Booleans are explicitly excluded from the zero collapse so that ``False``
    is never conflated with an absent value.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value == 0:
        return None
    return value


# A shuffled 3,000-row array needs 9M pairs (~3s of Python cost building
# before nested lists). Use index pairing above this matrix budget.
_ASSIGNMENT_MAX_PAIRS = 250_000


def _exact_number_text(number: Decimal) -> str:
    """Write a number out in full, without trailing decimal zeros."""
    if number.is_zero():
        return "0"
    # Decimal.normalize() would round to 28 digits.
    text = format(number, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _identity_cell_key(value: Any) -> str:
    """Normalize identity cells for row pairing.

    Surface-form drift in an identity cell (trailing punctuation, casing,
    numeric formatting like ``100`` vs ``"100.00"``) must not unpair the
    row — declared-identity strictness is about *wrong* identity, and the
    drifted cell still pays its own per-field score after pairing. Values
    that are entirely one number canonicalize numerically; everything else
    uses ``stable_value_key``'s text normalization. Numbers keep every digit,
    so long IDs such as CUSIPs do not collide.
    """
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return format(value, "g")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # repr gives the shortest text that round-trips, so 0.1 matches "0.1".
        return _exact_number_text(Decimal(repr(value)))
    if isinstance(value, str):
        text = value.strip()
        if _FULL_NUMBER_RE.fullmatch(text):
            try:
                return _exact_number_text(Decimal(text.replace(",", "")))
            except InvalidOperation:
                pass
    return stable_value_key(value)


def _declared_identity(record: dict[str, Any], keys: list[str]) -> tuple[str, ...]:
    """Composite identity tuple for dataset-declared identity keys.

    Absent and null cells normalize to the empty string — providers may omit
    keys whose value is null, and a null identity cell (e.g. ``put_call``)
    is a legitimate value that still discriminates via the other keys.
    """
    return tuple(_identity_cell_key(record.get(key)) for key in keys)


def _count_leaves(value: Any) -> int:
    """Count leaf nodes in a JSON-like value.

    A leaf is any primitive (str, number, bool, None) or an empty dict / list.
    Used to weight a missing field by the structural cost of what it contains
    in `expected`, so that dropping a 15-claim array isn't scored the same
    as dropping a single scalar.

    Conservative behavior:
    - Empty dict or empty list contribute weight 1 (matches the existing
      "empty == empty" success path which also uses weight 1).
    - Any non-dict / non-list value contributes weight 1.
    """
    if isinstance(value, dict):
        if not value:
            return 1
        return sum(_count_leaves(v) for v in value.values())
    if isinstance(value, list):
        if not value:
            return 1
        return sum(_count_leaves(item) for item in value)
    return 1


def _flatten_normalized_leaves(
    value: Any,
    *,
    case_sensitive: bool,
    normalize_dates: bool,
    _path: tuple[Any, ...] = (),
) -> dict[tuple[Any, ...], Any]:
    """Flatten a JSON-like value into {path: normalized_leaf}.

    Used to build the assignment cost matrix for order-invariant list
    pairing. Strings are normalized the same way the scalar scoring path
    normalizes them (lowercase unless case_sensitive, then date
    normalization) so the approximate cost agrees with the real scorer on
    exact matches. Empty dicts / lists are kept as leaves, matching
    `_count_leaves` semantics.
    """
    if isinstance(value, dict) and value:
        flat: dict[tuple[Any, ...], Any] = {}
        for k, v in value.items():
            flat.update(
                _flatten_normalized_leaves(
                    v, case_sensitive=case_sensitive, normalize_dates=normalize_dates, _path=(*_path, k)
                )
            )
        return flat
    if isinstance(value, list) and value:
        flat = {}
        for i, v in enumerate(value):
            flat.update(
                _flatten_normalized_leaves(
                    v, case_sensitive=case_sensitive, normalize_dates=normalize_dates, _path=(*_path, i)
                )
            )
        return flat
    if isinstance(value, str):
        normalized = value if case_sensitive else value.lower()
        if normalize_dates:
            normalized = normalize_date_string(normalized)
        return {_path: normalized}
    return {_path: value}


# Tagged stand-ins for the empty-container leaves ``_flatten_normalized_leaves``
# keeps. They are not hashable, so they cannot be interned directly; `{}` and
# `[]` get different tags because they do not compare equal to each other.
_EMPTY_DICT_LEAF = ("<empty dict>",)
_EMPTY_LIST_LEAF = ("<empty list>",)


def _intern_leaf_items(
    flats: list[dict[tuple[Any, ...], Any]],
) -> tuple[list[list[int]], int] | None:
    """Intern every element's ``(path, leaf)`` pairs to ids on a shared map.

    Two elements get the same id for a pair exactly when the paths are equal
    and the leaves compare equal, which is the test the pairwise cost build
    runs. Returns ``None`` when a leaf cannot be interned on those terms: an
    unhashable leaf, or a NaN, which a dict lookup finds by identity while
    ``!=`` still reports it as different from itself.
    """
    slots: dict[tuple[Any, ...], int] = {}
    interned: list[list[int]] = []
    for flat in flats:
        ids: list[int] = []
        for path, leaf in flat.items():
            if isinstance(leaf, dict):
                key: tuple[Any, ...] = (path, _EMPTY_DICT_LEAF)
            elif isinstance(leaf, list):
                key = (path, _EMPTY_LIST_LEAF)
            else:
                if isinstance(leaf, float) and leaf != leaf:
                    return None
                try:
                    hash(leaf)
                except TypeError:
                    return None
                key = (path, leaf)
            slot = slots.get(key)
            if slot is None:
                slot = len(slots)
                slots[key] = slot
            ids.append(slot)
        interned.append(ids)
    return interned, len(slots)


def _leaf_indicator(rows: list[list[int]], n_slots: int) -> sparse.csr_array:
    """Sparse 0/1 matrix marking which interned items each element carries."""
    import numpy as np
    from scipy import sparse

    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(np.fromiter((len(row) for row in rows), dtype=np.int64, count=len(rows)), out=indptr[1:])
    nnz = int(indptr[-1])
    indices = np.fromiter((slot for row in rows for slot in row), dtype=np.int64, count=nnz)
    return sparse.csr_array((np.ones(nnz, dtype=np.int64), indices, indptr), shape=(len(rows), n_slots))


def _leaf_mismatch_counts(
    expected_flat: list[dict[tuple[Any, ...], Any]],
    actual_flat: list[dict[tuple[Any, ...], Any]],
) -> np.ndarray | None:
    """``(n_expected, n_actual)`` counts of expected leaves the actual element
    does not carry at the same path with an equal value.

    The same count as testing every leaf of every element pair, but as
    ``len(expected leaves) - overlap`` from one sparse product rather than an
    n * m * leaves Python loop. A path appears at most once per element, so the
    product counts each shared item once. Returns ``None`` when the leaves
    cannot be interned and the caller must fall back to the pairwise build.
    """
    import numpy as np

    interned = _intern_leaf_items(expected_flat + actual_flat)
    if interned is None:
        return None
    ids, n_slots = interned
    expected_ids = ids[: len(expected_flat)]
    actual_ids = ids[len(expected_flat) :]
    overlap = (_leaf_indicator(expected_ids, n_slots) @ _leaf_indicator(actual_ids, n_slots).T).toarray()
    sizes = np.fromiter((len(row) for row in expected_ids), dtype=np.int64, count=len(expected_ids))
    counts: np.ndarray = sizes[:, None] - overlap
    return counts


def _descend_schema_for_key(schema_node: Any, key: str) -> Any:
    """Return the child schema for ``key`` under ``schema_node`` if declared."""
    if not isinstance(schema_node, dict):
        return None
    props = schema_node.get("properties")
    if isinstance(props, dict) and key in props:
        return props[key]
    return None


def _descend_schema_for_items(schema_node: Any) -> Any:
    """Return the ``items`` schema for an array node."""
    if not isinstance(schema_node, dict):
        return None
    items = schema_node.get("items")
    if isinstance(items, dict):
        return items
    return None


def _compute_score_with_weight(
    expected: Any,
    actual: Any,
    weighted: bool,
    case_sensitive: bool,
    cosine_similarity: bool,
    normalize_dates: bool,
    string_scorer: Any,
    number_scorer: Any,
    identity_keys_by_path: dict[tuple[str, ...], list[str]] | None = None,
    path: tuple[str, ...] = (),
    schema_node: Any = None,
) -> tuple[float, int]:
    """
    Recursively compute match score and weight.

    :param expected: Expected JSON structure
    :param actual: Actual JSON structure
    :param weighted: If True, aggregate by leaf node weights; if False, simple average
    :param case_sensitive: Whether string comparison should be case-sensitive
    :param cosine_similarity: Use embedding similarity for strings
    :param normalize_dates: Normalize date strings before comparison
    :param string_scorer: Scorer for string comparison
    :param number_scorer: Scorer for number comparison
    :param identity_keys_by_path: Dataset-declared identity keys per array
        field path (dict keys only, no list indices); list elements at a
        declared path are paired by composite identity instead of by index
    :param path: Dict-key path from the root to the current value
    :return: (score, weight) where weight is the number of leaf nodes in expected

    When `expected` has structure (dict/list) but `actual` is missing or of
    a non-matching type (most commonly: the key was absent from a parent dict
    so `dict.get(k)` returned None), the score is 0 with weight equal to the
    full leaf count of `expected`. This ensures a dropped 15-claim array is
    penalized by 15 × per-claim leaves rather than weight=1.
    """
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            # actual is missing the key entirely (or wrong type). Score 0
            # with weight equal to expected's full leaf count.
            return (0.0, _count_leaves(expected))
        if len(expected) == 0 and len(actual) == 0:
            return (1.0, 1)
        if len(expected) == 0:
            return (1.0, 1)

        # Compute scores and weights for each key
        results: list[tuple[float, int]] = []
        for k in expected.keys():
            score, weight = _compute_score_with_weight(
                expected.get(k),
                actual.get(k),
                weighted=weighted,
                case_sensitive=case_sensitive,
                cosine_similarity=cosine_similarity,
                normalize_dates=normalize_dates,
                string_scorer=string_scorer,
                number_scorer=number_scorer,
                identity_keys_by_path=identity_keys_by_path,
                path=(*path, k),
                schema_node=_descend_schema_for_key(schema_node, k),
            )
            results.append((score, weight))

        if not results:
            return (0.0, 1)

        total_weight = sum(w for _, w in results)
        # When weighted=False, treat each field as weight=1
        effective_weights = [w if weighted else 1 for _, w in results]
        total_eff_weight = sum(effective_weights)
        if total_eff_weight == 0:
            return (0.0, max(total_weight, 1))
        weighted_sum = sum(s * ew for (s, _), ew in zip(results, effective_weights, strict=True))
        agg_score = weighted_sum / total_eff_weight

        return (agg_score, max(total_weight, 1))

    if isinstance(expected, list):
        if not isinstance(actual, list):
            # actual is missing the key entirely (or wrong type). Score 0
            # with weight equal to expected's full leaf count, recursively.
            return (0.0, _count_leaves(expected))
        if len(expected) == 0 and len(actual) == 0:
            return (1.0, 1)
        if len(expected) == 0:
            # `actual` is non-empty here. Weighted mode (the default) keeps
            # subset semantics: an empty expected list makes no claim about
            # what the extractor returned. Unweighted mode mirrors upstream
            # scoring, which divides by max(len(expected), len(actual)) and so
            # scores the over-extraction 0.
            return (1.0, 1) if weighted else (0.0, 1)
        if len(actual) == 0:
            # All expected items missing - weight by expected's full leaf
            # count so a dropped 15-claim array is penalized by 15 × per-claim
            # leaves, not just len(expected).
            return (0.0, max(_count_leaves(expected), 1))

        # Dataset-declared identity pairing: when the test case declares
        # identity keys for this array (the ``match_by:<keys>`` structural
        # rule), pair each expected row with the predicted row carrying the
        # same composite identity. Duplicate identities claim predictions in
        # occurrence order so relative order is preserved among them.
        declared_keys = identity_keys_by_path.get(path) if identity_keys_by_path else None
        item_schema = _descend_schema_for_items(schema_node)
        if declared_keys and all(isinstance(item, dict) for item in expected):
            actual_by_declared: dict[tuple[str, ...], list[Any]] = {}
            for item in actual:
                if isinstance(item, dict):
                    actual_by_declared.setdefault(_declared_identity(item, declared_keys), []).append(item)
            declared_results: list[tuple[float, int]] = []
            for exp_item in expected:
                bucket = actual_by_declared.get(_declared_identity(exp_item, declared_keys))
                if bucket:
                    score, weight = _compute_score_with_weight(
                        exp_item,
                        bucket.pop(0),
                        weighted=weighted,
                        case_sensitive=case_sensitive,
                        cosine_similarity=cosine_similarity,
                        normalize_dates=normalize_dates,
                        string_scorer=string_scorer,
                        number_scorer=number_scorer,
                        identity_keys_by_path=identity_keys_by_path,
                        path=path,
                        schema_node=item_schema,
                    )
                    declared_results.append((score, weight))
                else:
                    declared_results.append((0.0, _count_leaves(exp_item)))

            total_weight = sum(w for _, w in declared_results) or 1
            if weighted:
                agg_score = sum(s * w for s, w in declared_results) / total_weight
            else:
                agg_score = sum(s for s, _ in declared_results) / max(len(expected), len(actual))
            return (agg_score, max(total_weight, 1))

        # Identity-keyed pairing: when every expected element carries an
        # identity field (claim_number, payment_id, etc.) the right
        # comparison counterpart is the actual element with the same identity,
        # not the one with the most overlapping fields. Falls back to
        # order-invariant assignment pairing when expected has no identity
        # or the identities are mixed.
        exp_identities = [_record_identity(item) for item in expected]
        if exp_identities and all(i is not None for i in exp_identities):
            actual_by_identity: dict[str, Any] = {}
            for item in actual:
                aid = _record_identity(item)
                if aid is not None and aid not in actual_by_identity:
                    actual_by_identity[aid] = item
            list_results: list[tuple[float, int]] = []
            for i, exp_item in enumerate(expected):
                eid = exp_identities[i]
                if eid in actual_by_identity:
                    score, weight = _compute_score_with_weight(
                        exp_item,
                        actual_by_identity[eid],
                        weighted=weighted,
                        case_sensitive=case_sensitive,
                        cosine_similarity=cosine_similarity,
                        normalize_dates=normalize_dates,
                        string_scorer=string_scorer,
                        number_scorer=number_scorer,
                        identity_keys_by_path=identity_keys_by_path,
                        path=path,
                        schema_node=item_schema,
                    )
                    list_results.append((score, weight))
                else:
                    list_results.append((0.0, _count_leaves(exp_item)))

            if not list_results:
                return (0.0, 1)

            total_weight = sum(w for _, w in list_results) or 1
            if weighted:
                agg_score = sum(s * w for s, w in list_results) / total_weight
            else:
                agg_score = sum(s for s, _ in list_results) / max(len(expected), len(actual))
            return (agg_score, max(total_weight, 1))

        # Order-invariant pairing: optimal one-to-one assignment between
        # expected and actual elements (Hungarian algorithm), mirroring
        # ArrayRecordMatchMetric. The assignment cost is an approximate
        # mismatch count over pre-normalized leaves (cheap exact equality,
        # computed once per element so the n×m matrix stays cheap); the
        # score for each assigned pair is then the full recursive
        # partial-credit score. Unmatched expected elements score 0 with
        # their full leaf weight; extra actual elements are ignored in
        # weighted mode (subset semantics) and penalized through the
        # max-length denominator in unweighted mode.
        if len(expected) * len(actual) > _ASSIGNMENT_MAX_PAIRS:
            # Pathologically long arrays: building the cost matrix is
            # O(n·m·leaves) in Python, so beyond the pair budget pair by
            # index instead of stalling the evaluator.
            assigned = {i: i for i in range(min(len(expected), len(actual)))}
        else:
            import numpy as np
            from scipy.optimize import linear_sum_assignment

            expected_flat = [
                _flatten_normalized_leaves(item, case_sensitive=case_sensitive, normalize_dates=normalize_dates)
                for item in expected
            ]
            actual_flat = [
                _flatten_normalized_leaves(item, case_sensitive=case_sensitive, normalize_dates=normalize_dates)
                for item in actual
            ]
            # Tie-break toward index order: scipy does not document which
            # optimal assignment it returns when several are tied (e.g.
            # every row is a near-miss and the cost matrix is uniform), so
            # without this a scipy upgrade could legally swap aligned
            # near-miss rows for crossed ones and silently drop their
            # Levenshtein partial credit. The index distance term is scaled
            # so its total over any assignment stays below 1 (sum of |i-j|
            # is bounded by n*m), which means it can never override a real
            # integer mismatch-count difference.
            tiebreak_eps = 1.0 / (len(expected) * len(actual) + 1)
            index_bias = tiebreak_eps * np.abs(
                np.arange(len(expected), dtype=np.int64)[:, None] - np.arange(len(actual), dtype=np.int64)[None, :]
            )
            mismatch_counts = _leaf_mismatch_counts(expected_flat, actual_flat)
            if mismatch_counts is not None:
                cost = mismatch_counts + index_bias
            else:
                cost = np.empty((len(expected), len(actual)))
                for i, exp_leaves in enumerate(expected_flat):
                    for j, act_leaves in enumerate(actual_flat):
                        mismatches = sum(
                            1
                            for leaf_path, leaf in exp_leaves.items()
                            if leaf_path not in act_leaves or act_leaves[leaf_path] != leaf
                        )
                        cost[i, j] = mismatches + tiebreak_eps * abs(i - j)
            exp_indices, act_indices = linear_sum_assignment(cost)
            assigned = dict(zip(exp_indices.tolist(), act_indices.tolist(), strict=True))

        list_results = []
        for i, exp_item in enumerate(expected):
            paired_index = assigned.get(i)
            if paired_index is None:
                # More expected than actual: this element went unmatched.
                # Weight by full leaf count so dropping rows of a long
                # array isn't under-penalized.
                list_results.append((0.0, _count_leaves(exp_item)))
                continue
            score, weight = _compute_score_with_weight(
                exp_item,
                actual[paired_index],
                weighted=weighted,
                case_sensitive=case_sensitive,
                cosine_similarity=cosine_similarity,
                normalize_dates=normalize_dates,
                string_scorer=string_scorer,
                number_scorer=number_scorer,
                identity_keys_by_path=identity_keys_by_path,
                path=path,
                schema_node=item_schema,
            )
            list_results.append((score, weight))

        if not list_results:
            return (0.0, 1)

        total_weight = sum(w for _, w in list_results)
        if weighted:
            # Weighted: each element contributes proportionally to its leaf count
            if total_weight == 0:
                return (0.0, 1)
            agg_score = sum(s * w for s, w in list_results) / total_weight
        else:
            # Unweighted: divide by max length to penalize extra items in actual
            agg_score = sum(s for s, _ in list_results) / max(len(expected), len(actual))

        return (agg_score, max(total_weight, 1))

    if isinstance(expected, str):
        if not isinstance(actual, str):
            return (0.0, 1)

        expected_normalized = expected
        actual_normalized = actual

        if not case_sensitive:
            expected_normalized = expected_normalized.lower()
            actual_normalized = actual_normalized.lower()

        if normalize_dates:
            expected_normalized = normalize_date_string(expected_normalized)
            actual_normalized = normalize_date_string(actual_normalized)

        result = string_scorer.eval(expected_normalized, actual_normalized)
        score = result.score if hasattr(result, "score") else 0.0
        return (score, 1)

    if isinstance(expected, (int, float)):
        # Nullable numeric fields treat 0 / 0.0 and None as equivalent — the
        # semantic on financial extraction ground truth is that null means
        # "not present on this row" and there is no meaningful distinction
        # between "not present" and "amount = zero". Gated strictly on the
        # JSON Schema shape so plain numeric fields keep strict semantics.
        # Booleans are excluded from the collapse (they are a subclass of int
        # but ``False`` is never conflated with an absent value).
        if not isinstance(expected, bool) and _is_nullable_numeric_field(schema_node):
            norm_expected = _normalize_nullable_numeric(expected)
            norm_actual = _normalize_nullable_numeric(actual)
            if norm_expected is None and norm_actual is None:
                return (1.0, 1)
        if not isinstance(actual, (int, float)):
            return (0.0, 1)
        result = number_scorer.eval(expected, actual)
        score = result.score if hasattr(result, "score") else 0.0
        return (score, 1)

    if expected is None:
        if actual is None:
            return (1.0, 1)
        # Same nullable-numeric gate for the None-expected direction: 0/0.0
        # predicted against a null-expected cell scores as a match.
        if (
            _is_nullable_numeric_field(schema_node)
            and isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and _normalize_nullable_numeric(actual) is None
        ):
            return (1.0, 1)
        return (0.0, 1)

    # Type mismatch or unsupported type
    return (0.0, 1)


def json_subset_match_score(
    expected: Any,
    actual: Any,
    case_sensitive: bool = True,
    cosine_similarity: bool = False,
    normalize_dates: bool = True,
    weighted: bool = True,
    identity_keys_by_path: dict[tuple[str, ...], list[str]] | None = None,
    data_schema: dict[str, Any] | None = None,
) -> float:
    """
    Calculate similarity score between expected and actual JSON structures.

    Adapted from autoevals.JsonDiff to only test on the subset of keys within
    the expected json. This means extra keys in actual are ignored.

    :param expected: Expected JSON structure (dict, list, or primitive)
    :param actual: Actual JSON structure to compare
    :param case_sensitive: Whether string comparison should be case-sensitive
    :param cosine_similarity: Use embedding similarity for strings (slower but more semantic)
    :param normalize_dates: Normalize date strings before comparison
    :param weighted: If True (default), weight fields by their number of leaf nodes.
                     If False, use simple averaging (each field/element counts equally).
    :param identity_keys_by_path: Dataset-declared identity keys per array field
        path (dict-key tuples, e.g. ``{("line_items",): ["item_no"]}``); list
        elements at a declared path are paired by composite identity instead of
        by index, so reordered or dropped rows fail only themselves
    :return: Similarity score between 0.0 and 1.0
    """
    string_scorer = Levenshtein() if not cosine_similarity else EmbeddingSimilarity()
    number_scorer = NumericDiff()

    # Normalize back-compat field aliases on both sides before comparison.
    # Handles rendering_provider NPI rename and legacy payment_details shapes
    # (checks-plural, flat check_* fields, nested check_number lifted to top).
    expected = normalize_field_aliases(expected)
    actual = normalize_field_aliases(actual)

    score, _ = _compute_score_with_weight(
        expected=expected,
        actual=actual,
        weighted=weighted,
        case_sensitive=case_sensitive,
        cosine_similarity=cosine_similarity,
        normalize_dates=normalize_dates,
        string_scorer=string_scorer,
        number_scorer=number_scorer,
        identity_keys_by_path=identity_keys_by_path,
        schema_node=data_schema,
    )
    return score
