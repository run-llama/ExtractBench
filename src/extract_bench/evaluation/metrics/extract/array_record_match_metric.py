"""Order-insensitive record matching metric for long extract arrays."""

from __future__ import annotations

import re
from array import array
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from extract_bench.evaluation.metrics.extract.json_subset_match import (
    _identity_cell_key,
    normalize_date_string,
)
from extract_bench.inference.providers.extract.table_codegen.schema_utils import (
    resolve_refs,
    schema_items,
    schema_properties,
)
from extract_bench.schemas.evaluation import MetricValue

# Above this many residual cells (unmatched_actual x unmatched_expected, after the
# exact-row peel) the dense assignment matrix is skipped to bound eval memory.
# Matches unified_evidence's _GROUNDED_MAX_CELLS; a 77.4k-row array would need
# ~67 GB otherwise and OOM-kill the runner. When identity keys are supplied for
# an array whose full row product is over this cap, rows are paired inside
# those identity buckets first. A bucket that is still over the cap keeps the
# residual skip.
_MAX_RESIDUAL_ASSIGNMENT_CELLS = 100_000_000

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+", re.UNICODE)
_TYPOGRAPHIC_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
# Sign variants used in printed numeric cells. Match the whole number so ranges
# and identifiers keep their punctuation, and preserve the remaining number text.
_NUMERIC_MINUS_RE = re.compile(r"[–−﹣－](?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

# Reserved output keys that carry attribution metadata, not schema content, and must
# NEVER be scored as extracted cells. Kept in sync with the codegen provider's
# ``PROVENANCE_KEY`` (table_codegen/schema_utils.py): a record may carry
# ``_provenance: {"page": N}`` for source attribution, which the validity gate tolerates
# and these value metrics ignore (nested object-array subfields already come from the schema /
# expected rows, so the only leak was the top-level union walk over actual keys).
RESERVED_OUTPUT_KEYS: frozenset[str] = frozenset({"_provenance"})

DEFAULT_FUZZY_FIELD_THRESHOLDS: dict[str, float] = {
    # Matches the public LongArray-Extract reference scorer.
    "description": 0.95,
    "court": 0.85,
}

# Intern / Hungarian column id: a JSON key on a raw row (`str`) or a flattened
# pairing path (`tuple[str, ...]`). A singleton tuple is not a JSON key.
type CellKey = str | tuple[str, ...]


@dataclass(frozen=True)
class ArrayRecordMatchCounts:
    correct: int
    expected_total: int
    predicted_total: int
    expected_rows: int
    predicted_rows: int
    arrays_scored: int
    scalar_fields_scored: int

    @property
    def false_positive(self) -> int:
        return max(self.predicted_total - self.correct, 0)

    @property
    def false_negative(self) -> int:
        return max(self.expected_total - self.correct, 0)


@dataclass(frozen=True)
class _RowAssignment:
    pairs: list[tuple[int, int]]
    unmatched_actual_indices: list[int]
    unmatched_expected_indices: list[int]


def _normalize_text(value: str) -> str:
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", value)).strip().lower()


def unwrap_value(value: Any, *, data_schema: Mapping[str, Any] | None = None) -> Any:
    if not isinstance(value, dict) or len(value) != 1 or "value" not in value:
        return value
    # A schema-declared value property is document content, even when it is
    # the only property left after evaluation exclusions.
    if data_schema is not None and "value" in schema_properties(resolve_refs(dict(data_schema))):
        return value
    return value["value"]


def normalize_dates_deep(value: Any) -> Any:
    """Canonicalize date-like strings to ISO format everywhere in a JSON value.

    Applied once to both sides up front (not per cell pair) so the n×m
    assignment cost matrix stays cheap. `normalize_date_string` only rewrites
    strings that parse as a whole date, so IDs, amounts, and descriptions
    that merely contain digits pass through untouched.
    """
    if isinstance(value, str):
        return normalize_date_string(value)
    if isinstance(value, dict):
        return {k: normalize_dates_deep(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_dates_deep(v) for v in value]
    return value


def _fold_typographic_quotes(value: str) -> str:
    return value if value.isascii() else value.translate(_TYPOGRAPHIC_QUOTES)


def normalize_ws(value: str) -> str:
    """Collapse whitespace and fold curly quotes and numeric minus glyphs.

    The whole-string numeric pattern confines sign normalization to numeric
    cells. This shared normalization also defines row-assignment intern keys.
    """
    normalized = _fold_typographic_quotes(_WS_RE.sub(" ", value).strip())
    if _NUMERIC_MINUS_RE.fullmatch(normalized) is not None:
        return "-" + normalized[1:]
    return normalized


def same_json_value(left: Any, right: Any) -> bool:
    """Compare JSON values without treating booleans as numbers."""
    if left != right:
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_json_value(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_json_value(value, right[key]) for key, value in left.items())
    return bool(left == right)


def cell_match[K: CellKey](
    expected: Any,
    actual: Any,
    field: K,
    *,
    fuzzy_field_thresholds: Mapping[K, float],
    field_schema: Any = None,
) -> bool:
    threshold = fuzzy_field_thresholds.get(field)
    if threshold is not None and isinstance(expected, str) and isinstance(actual, str):
        return _fuzzy_string_match(_normalize_text(expected), _normalize_text(actual), threshold * 100.0)
    return _exact_cell_match(expected, actual)


def _fuzzy_string_match(expected: str, actual: str, cutoff: float) -> bool:
    return expected == actual or (len(expected) > 0 and len(actual) > 0 and fuzz.ratio(expected, actual) >= cutoff)


def _exact_cell_match(expected: Any, actual: Any, *, in_array: bool = False) -> bool:
    """Compare scalar cells and ordered arrays with their respective string rules."""
    if isinstance(expected, str) and isinstance(actual, str):
        normalize = _fold_typographic_quotes if in_array else normalize_ws
        return normalize(expected) == normalize(actual)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _exact_cell_match(left, right, in_array=True) for left, right in zip(expected, actual, strict=True)
        )
    return same_json_value(expected, actual)


_UNHASHABLE = object()


def _eq_key(value: Any) -> Any:
    """Hashable snapshot of typed JSON equality (not the string-cell rule).

    JSON containers freeze to tagged tuples so intern keys stay plain hashable
    values (no FrozenDict) and JSON-dump after replacing tuples with lists:
    lists as ``("l", items...)`` in order, dicts as ``("d", sorted (key, value)
    pairs)`` because ``dict ==`` is key-order independent. Strings keep their
    original characters. Values that cannot freeze, such as a set or a dict
    with incomparable keys, return ``_UNHASHABLE`` for pairwise comparison.
    """
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, list):
        parts = tuple(_eq_key(item) for item in value)
        if any(part is _UNHASHABLE for part in parts):
            return _UNHASHABLE
        return ("l", parts)
    if isinstance(value, dict):
        items: list[tuple[Any, Any]] = []
        for key, item in value.items():
            frozen_key = _eq_key(key)
            frozen_item = _eq_key(item)
            if frozen_key is _UNHASHABLE or frozen_item is _UNHASHABLE:
                return _UNHASHABLE
            items.append((frozen_key, frozen_item))
        try:
            items.sort()
        except TypeError:
            return _UNHASHABLE
        return ("d", tuple(items))
    try:
        hash(value)
    except TypeError:
        return _UNHASHABLE
    return ("v", value)


def _ordered_element_key(value: Any) -> Any:
    """Intern key for an ordered array element, mirroring ``_exact_cell_match``.

    Strings are quote-folded and tagged ``"s"`` like the top-level string
    branch of ``_cell_key``; nested arrays recurse; dicts and scalars stay exact.
    """
    if isinstance(value, str):
        return ("s", _fold_typographic_quotes(value))
    if isinstance(value, list):
        parts = tuple(_ordered_element_key(item) for item in value)
        if any(part is _UNHASHABLE for part in parts):
            return _UNHASHABLE
        return ("l", parts)
    return _eq_key(value)


def _cell_key(
    value: Any,
    field_schema: Any = None,
) -> Any:
    """Hashable interning key that mirrors ``cell_match`` for non-fuzzy fields.

    String cells fold whitespace and quote glyphs. Array elements fold quote
    glyphs and keep their whitespace, and dictionaries use typed JSON equality.
    Type tags distinguish strings from look-alike scalars. A cell that cannot
    be interned returns ``_UNHASHABLE`` for pairwise comparison.

    ``field_schema`` matches ``cell_match``'s keyword; intern keys come from
    the value (normalized strings, tagged scalars, frozen JSON).
    """
    if isinstance(value, str):
        return ("s", normalize_ws(value))
    if isinstance(value, list):
        return _ordered_element_key(value)
    return _eq_key(value)


def _intern_field[K: CellKey](
    actual_list: Sequence[Any],
    expected_list: Sequence[Any],
    field: K,
    field_schema: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Map each row's ``field`` cell to an int id shared across both sides.

    Equal cells (per ``cell_match``) receive the same id, so a single
    broadcasted integer ``!=`` reproduces the per-pair mismatch test while
    normalizing each cell once, not once per pair. Returns ``None`` if any
    cell cannot be interned so the caller scores that column pairwise.
    """
    return intern_cell_values(
        [row.get(field) if isinstance(row, dict) else None for row in actual_list],
        [row.get(field) if isinstance(row, dict) else None for row in expected_list],
        field_schema,
    )


def intern_cell_values(
    actual: Sequence[Any],
    expected: Sequence[Any],
    field_schema: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Encode a pair of exact-match columns in one shared integer vocabulary."""
    keymap: dict[Any, int] = {}
    out: list[np.ndarray] = []
    for values in (actual, expected):
        ids = np.empty(len(values), dtype=np.int64)
        for idx, value in enumerate(values):
            key = _cell_key(value, field_schema)
            if key is _UNHASHABLE:
                return None
            slot = keymap.get(key)
            if slot is None:
                slot = len(keymap)
                keymap[key] = slot
            ids[idx] = slot
        out.append(ids)
    return out[0], out[1]


def assign_rows_prefer_literal(
    costs: np.ndarray,
    left_rows: Sequence[Any],
    right_rows: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Break optimal-assignment ties by favoring literally identical rows."""
    left_by_key: dict[Any, list[int]] = defaultdict(list)
    for index, row in enumerate(left_rows):
        key = _eq_key(row)
        if key is not _UNHASHABLE:
            left_by_key[key].append(index)
    literal_pairs = [
        (matches, index)
        for index, row in enumerate(right_rows)
        if (matches := left_by_key.get(_eq_key(row))) is not None
    ]
    if len(literal_pairs) == 0:
        return linear_sum_assignment(costs)

    # Every assignment pairs at most min(costs.shape) rows, so all literal
    # bonuses combined are worth less than one step of the primary objective.
    # SciPy consumes a contiguous float64 cost matrix.
    weighted = costs.astype(np.float64)
    weighted *= min(costs.shape) + 1
    for matches, index in literal_pairs:
        weighted[matches, index] -= 1
    return linear_sum_assignment(weighted)


def _row_match_key[K: CellKey](
    row: Any,
    subfields: Sequence[K],
    field_schemas: Mapping[K, Any] | None = None,
) -> tuple[Any, ...] | None:
    """Hashable full-row key whose equality implies zero assignment cost."""
    row_dict = row if isinstance(row, dict) else {}
    parts: list[Any] = []
    schemas: Mapping[K, Any] = field_schemas if field_schemas is not None else {}
    for field in subfields:
        value = row_dict.get(field)
        cell_key = _cell_key(value, schemas.get(field))
        if cell_key is _UNHASHABLE:
            return None
        parts.append(cell_key)
    return tuple(parts)


def _can_peel_exact_rows[K: CellKey](
    subfields: Sequence[K],
    fuzzy_field_thresholds: Mapping[K, float],
) -> bool:
    return all(fuzzy_field_thresholds.get(field) is None for field in subfields)


def peel_exact_row_matches[K: CellKey](
    actual_list: Sequence[Any],
    expected_list: Sequence[Any],
    *,
    subfields: Sequence[K],
    fuzzy_field_thresholds: Mapping[K, float],
    field_schemas: Mapping[K, Any] | None = None,
) -> _RowAssignment:
    """Pre-align zero-cost rows before building an expensive residual matrix.

    Long-array predictions are often mostly exact with a few inserted, dropped,
    or shifted rows. Removing exact full-row matches first preserves the value
    score while shrinking the dense Hungarian problem to the true residual.
    """
    if not _can_peel_exact_rows(subfields, fuzzy_field_thresholds):
        return _RowAssignment(
            pairs=[],
            unmatched_actual_indices=list(range(len(actual_list))),
            unmatched_expected_indices=list(range(len(expected_list))),
        )

    actual_by_key: defaultdict[tuple[Any, ...], deque[int]] = defaultdict(deque)
    for actual_idx, row in enumerate(actual_list):
        key = _row_match_key(row, subfields, field_schemas)
        if key is not None:
            actual_by_key[key].append(actual_idx)

    pairs: list[tuple[int, int]] = []
    matched_actual: set[int] = set()
    unmatched_expected_indices: list[int] = []
    for expected_idx, row in enumerate(expected_list):
        key = _row_match_key(row, subfields, field_schemas)
        bucket = actual_by_key.get(key) if key is not None else None
        if bucket is not None and len(bucket) > 0:
            actual_idx = bucket.popleft()
            pairs.append((actual_idx, expected_idx))
            matched_actual.add(actual_idx)
        else:
            unmatched_expected_indices.append(expected_idx)

    unmatched_actual_indices = [idx for idx in range(len(actual_list)) if idx not in matched_actual]
    return _RowAssignment(
        pairs=pairs,
        unmatched_actual_indices=unmatched_actual_indices,
        unmatched_expected_indices=unmatched_expected_indices,
    )


def _fuzzy_column_cells[K: CellKey](rows: Sequence[Any], field: K) -> list[tuple[str | None, Any]]:
    """Per-row ``(normalized_text, raw_value)`` for one fuzzy-threshold column.

    ``normalized_text`` is ``None`` exactly when the cell is not a string, which
    is the condition under which ``cell_match`` skips its fuzzy branch.
    """
    cells: list[tuple[str | None, Any]] = []
    for row in rows:
        value = row.get(field) if isinstance(row, dict) else None
        cells.append((_normalize_text(value) if isinstance(value, str) else None, value))
    return cells


def _add_fuzzy_column_mismatches[K: CellKey](
    cost: np.ndarray,
    actual_list: Sequence[Any],
    expected_list: Sequence[Any],
    field: K,
    *,
    threshold: float,
) -> None:
    """Add one fuzzy-threshold column's mismatch counts to ``cost`` in place.

    Same decision as ``cell_match`` on every pair, but each cell is normalized
    once instead of once per pair. ``cell_match`` calls ``_normalize_text`` on
    both operands every time it runs, so the plain pairwise build normalized the
    same n + m cells n * m times -- two regex substitutions per call, and the
    single largest cost in this metric on long arrays.
    """
    cutoff = threshold * 100.0
    actual_cells = _fuzzy_column_cells(actual_list, field)
    expected_cells = _fuzzy_column_cells(expected_list, field)
    for i, (actual_norm, actual_value) in enumerate(actual_cells):
        cost[i] += [
            not _fuzzy_string_match(expected_norm, actual_norm, cutoff)
            if expected_norm is not None and actual_norm is not None
            else not _exact_cell_match(expected_value, actual_value)
            for expected_norm, expected_value in expected_cells
        ]


def mismatch_cost_matrix[K: CellKey](
    actual_list: Sequence[Any],
    expected_list: Sequence[Any],
    *,
    subfields: Sequence[K],
    fuzzy_field_thresholds: Mapping[K, float],
    field_schemas: Mapping[K, Any] | None = None,
) -> np.ndarray:
    """Vectorized ``(n_actual, n_expected)`` matrix of mismatched-subfield counts.

    Bit-identical to the per-pair ``sum(not cell_match(...))`` build but without
    the n*m*k Python loop: each exact-match subfield is interned to ints and
    compared with one broadcasted ``!=`` (each cell normalized once, not once per
    pair). Fuzzy fields and unhashable cells fall back to the original pairwise
    compare for that column only. The matrix is ``int16`` (counts are bounded by
    ``len(subfields)``) -- a 4x smaller cost matrix than the old ``float64`` and
    the change that lifts the giant-array build time and OOM.
    """
    na, ne = len(actual_list), len(expected_list)
    cost = np.zeros((na, ne), dtype=np.int16)
    if na == 0 or ne == 0:
        return cost
    for field in subfields:
        add_column_mismatches(
            cost,
            actual_list,
            expected_list,
            field,
            fuzzy_field_thresholds=fuzzy_field_thresholds,
            field_schema=(field_schemas or {}).get(field),
        )
    return cost


# When a dense matrix fits, the crossover also determines how assignment ties
# resolve. The separate ceiling bounds sparse storage when dense cannot fit.
_DENSE_SOLVER_CROSSOVER_EDGES = 20_000_000
_MAX_SPARSE_EDGES = 100_000_000


def assign_flat_rows[K: CellKey](
    actual: Sequence[Mapping[K, Any]],
    expected: Sequence[Mapping[K, Any]],
    *,
    subfields: Sequence[K],
    fuzzy_field_thresholds: Mapping[K, float],
    field_schemas: Mapping[K, Any],
    prefer_literal: bool,
    field_path: str,
    indexed: bool,
    absent: object,
    alternate_hits: Iterator[Mapping[int, int]] | None = None,
    grounded_hits: Iterator[Mapping[int, int]] | None = None,
    constant_fields: frozenset[K] = frozenset(),
) -> tuple[np.ndarray, np.ndarray]:
    """Use one canonical assignment for dense and indexed candidate generation.

    Each edge earns cell, literal-row, then grounded-cell credit, lexicographically.
    Constant exact columns add equal credit to every rectangular assignment.
    Both builders omit that constant and emit the same sorted CSR rows. Private
    dummies allow zero-credit matches, completed in input order after solving.
    """
    na, ne = len(actual), len(expected)
    columns = []
    pairwise = []
    # Missing values earn no cell credit. Keep the original rows for the
    # literal-row tie-break and give predicted omissions a separate column ID.
    predicted_absent = object()
    for field in subfields:
        # A universally accepted range still participates in literal and
        # grounding tie-breaks, including the bound on grounding credit.
        if field in constant_fields:
            continue
        column = (
            None
            if field in fuzzy_field_thresholds
            else intern_cell_values(
                [predicted_absent if row[field] is absent else row[field] for row in actual],
                [row[field] for row in expected],
                field_schemas.get(field),
            )
        )
        if column is None:
            pairwise.append(field)
            continue
        left, right = column
        if np.all(left == left[0]) and np.all(right == left[0]):
            continue
        columns.append((left, right))

    dense_fits = na * ne <= _MAX_RESIDUAL_ASSIGNMENT_CELLS
    if not dense_fits and na == ne and len(columns) > 0 and len(pairwise) == 0 and alternate_hits is None:
        # Sorting the exact cell IDs lines up complete row keys. A bijection of
        # distinct keys earns every cell; any other pairing loses a value hit.
        # This proves the optimum before building edges for common values.
        left_keys, right_keys = zip(*columns, strict=True)
        act_order, exp_order = np.lexsort(left_keys), np.lexsort(right_keys)
        distinct = np.zeros(na - 1, dtype=bool)
        for left, right in columns:
            ordered = left[act_order]
            if not np.array_equal(ordered, right[exp_order]):
                break
            distinct |= ordered[1:] != ordered[:-1]
        else:
            if distinct.all():
                return act_order, exp_order

    postings = []
    if indexed:
        for left, right in columns:
            by_value: dict[int, list[int]] = defaultdict(list)
            for j, val in enumerate(right.tolist()):
                by_value[val].append(j)
            postings.append((left, {v: np.asarray(js, dtype=np.int32) for v, js in by_value.items()}))

    literal_columns: dict[Any, list[int]] = defaultdict(list)
    if prefer_literal:
        for j, row in enumerate(expected):
            key = _eq_key(row)
            if key is not _UNHASHABLE:
                literal_columns[key].append(j)
    pairs = min(na, ne)
    box_scale = pairs * len(subfields) + 1 if grounded_hits is not None else 1
    value_scale = (pairs + 1 if prefer_literal else 1) * box_scale
    # Positive costs are required for sparse edges; a dummy earns no credit.
    dummy_cost = (len(columns) + len(pairwise) + 1) * value_scale + box_scale
    if dummy_cost * (pairs + 1) >= 2**53:
        raise ValueError(f"{field_path}: exact assignment weights exceed float64 integer precision")

    indices = array("i")
    costs = array("d")
    indptr = array("i", [0])
    edge_limit = _DENSE_SOLVER_CROSSOVER_EDGES if dense_fits else _MAX_SPARSE_EDGES
    dense_solver_costs = None
    # Reuse the credit vector. The indexed builder touches and clears only
    # positive edges; both builders emit columns in the same ascending order.
    scores = np.zeros(ne, dtype=np.int64)
    empty = np.empty(0, dtype=np.int32)
    for i, row in enumerate(actual):
        touched = []
        if indexed:
            for left, by_value in postings:
                js = by_value.get(left[i], empty)
                scores[js] += value_scale
                touched.append(js)
        else:
            for left, right in columns:
                scores += (left[i] == right) * value_scale
        present = [field for field in pairwise if row[field] is not absent]
        if len(present) > 0:
            mismatch = mismatch_cost_matrix(
                [row],
                expected,
                subfields=present,
                fuzzy_field_thresholds=fuzzy_field_thresholds,
                field_schemas=field_schemas,
            )[0]
            js = np.flatnonzero(mismatch < len(present))
            scores[js] += (len(present) - mismatch[js].astype(np.int64)) * value_scale
            touched.append(js)
        if alternate_hits is not None:
            extra = next(alternate_hits)
            js = np.fromiter(extra, dtype=np.int32)
            scores[js] += np.fromiter(extra.values(), dtype=np.int64) * value_scale
            touched.append(js)
        if prefer_literal:
            js = np.asarray(literal_columns.get(_eq_key(row), ()), dtype=np.int32)
            scores[js] += box_scale
            touched.append(js)
        if grounded_hits is not None:
            ground = next(grounded_hits)
            js = np.fromiter(ground, dtype=np.int32)
            scores[js] += np.fromiter(ground.values(), dtype=np.int64)
            touched.append(js)
        if indexed:
            js = np.unique(np.concatenate(touched)) if len(touched) > 0 else empty
        else:
            js = np.flatnonzero(scores)
        weights = dummy_cost - scores[js]
        scores[js] = 0

        # Choose solver storage by graph density independently of the builder.
        # Dense LAP fits some graphs whose packed sparse edges exceed budget.
        if dense_solver_costs is None and len(indices) + len(js) + na - i > edge_limit:
            if not dense_fits:
                raise ValueError(
                    f"{field_path}: exact assignment for {na:,} predicted × {ne:,} expected residual rows "
                    f"exceeds the {_MAX_SPARSE_EDGES:,}-edge memory budget."
                )
            dense_solver_costs = np.full((na, ne), dummy_cost, dtype=np.float64)
            ci, cv = np.frombuffer(indices, np.int32), np.frombuffer(costs, np.float64)
            for r in range(i):
                lo, hi = indptr[r], indptr[r + 1] - 1
                dense_solver_costs[r, ci[lo:hi]] = cv[lo:hi]
            del ci, cv, indices, costs, indptr
        if dense_solver_costs is not None:
            dense_solver_costs[i, js] = weights
        else:
            indices.frombytes(js.astype(np.int32, copy=False).tobytes())
            costs.frombytes(weights.astype(np.float64).tobytes())
            indices.append(ne + i)
            costs.append(dummy_cost)
            indptr.append(len(indices))

    if dense_solver_costs is not None:
        return linear_sum_assignment(dense_solver_costs)
    graph = csr_matrix(
        (np.frombuffer(costs, np.float64), np.frombuffer(indices, np.int32), np.frombuffer(indptr, np.int32)),
        shape=(na, ne + na),
    )
    rows, cols = min_weight_full_bipartite_matching(graph)
    real = cols < ne
    used = cols[real]
    spare = np.ones(ne, dtype=bool)
    spare[used] = False
    free_cols = np.flatnonzero(spare)
    free_rows = rows[~real]
    fill = min(len(free_rows), len(free_cols))
    return np.concatenate((rows[real], free_rows[:fill])), np.concatenate((used, free_cols[:fill]))


def add_column_mismatches[K: CellKey](
    cost: np.ndarray,
    actual_list: Sequence[Any],
    expected_list: Sequence[Any],
    field: K,
    *,
    fuzzy_field_thresholds: Mapping[K, float],
    field_schema: Any = None,
) -> None:
    """Accumulate one field into the shared actual-by-expected cost matrix."""
    threshold = fuzzy_field_thresholds.get(field)
    if threshold is not None:
        _add_fuzzy_column_mismatches(cost, actual_list, expected_list, field, threshold=threshold)
        return
    interned = _intern_field(actual_list, expected_list, field, field_schema)
    if interned is not None:
        act_ids, exp_ids = interned
        cost += act_ids[:, None] != exp_ids[None, :]
        return
    # Unhashable cell in an exact column: original per-pair compare, this column only.
    for i, actual_row in enumerate(actual_list):
        actual_dict = actual_row if isinstance(actual_row, dict) else {}
        actual_value = actual_dict.get(field)
        cost_row = cost[i]
        for j, expected_row in enumerate(expected_list):
            expected_dict = expected_row if isinstance(expected_row, dict) else {}
            if not cell_match(
                expected_dict.get(field),
                actual_value,
                field,
                fuzzy_field_thresholds=fuzzy_field_thresholds,
                field_schema=field_schema,
            ):
                cost_row[j] += 1


def _assign_rows(
    actual_list: list[Any],
    expected_list: list[Any],
    *,
    subfields: Sequence[str],
    fuzzy_field_thresholds: Mapping[str, float],
    field_schemas: Mapping[str, Any] | None = None,
    identity_keys: Sequence[str] | None = None,
) -> list[tuple[int, int]]:
    assignment = peel_exact_row_matches(
        actual_list,
        expected_list,
        subfields=subfields,
        fuzzy_field_thresholds=fuzzy_field_thresholds,
        field_schemas=field_schemas,
    )
    pairs = list(assignment.pairs)
    if len(assignment.unmatched_actual_indices) == 0 or len(assignment.unmatched_expected_indices) == 0:
        return pairs

    residual_actual = [actual_list[idx] for idx in assignment.unmatched_actual_indices]
    residual_expected = [expected_list[idx] for idx in assignment.unmatched_expected_indices]
    # Memory ceiling on the residual assignment matrix (mirrors the
    # unified_evidence value-matrix guard). After the exact-row peel, a divergent
    # giant array leaves a residual ~= the full array; the dense int16 cost
    # matrix plus scipy's internal float64 copy is tens of GB at ~50k+ rows (a
    # 77,400-row array needs ~67 GB) and OOM-kills the eval runner. Over the cell
    # budget, skip the residual assignment: those rows stay unmatched (scored as
    # misses) rather than crashing the whole run -- a peel-only lower bound.
    residual_cells = len(residual_actual) * len(residual_expected)
    if residual_cells > _MAX_RESIDUAL_ASSIGNMENT_CELLS and identity_keys is not None and len(identity_keys) > 0:
        actual_buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)
        expected_buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for local_idx, row in enumerate(residual_actual):
            actual_buckets[_row_identity(row, identity_keys)].append(local_idx)
        for local_idx, row in enumerate(residual_expected):
            expected_buckets[_row_identity(row, identity_keys)].append(local_idx)
        for ident in set(actual_buckets) | set(expected_buckets):
            actual_indices = actual_buckets.get(ident, [])
            expected_indices = expected_buckets.get(ident, [])
            bucket_pairs = _assign_rows(
                [residual_actual[idx] for idx in actual_indices],
                [residual_expected[idx] for idx in expected_indices],
                subfields=subfields,
                fuzzy_field_thresholds=fuzzy_field_thresholds,
                field_schemas=field_schemas,
            )
            pairs.extend(
                (
                    assignment.unmatched_actual_indices[actual_indices[actual_idx]],
                    assignment.unmatched_expected_indices[expected_indices[expected_idx]],
                )
                for actual_idx, expected_idx in bucket_pairs
            )
        return pairs
    if residual_cells > _MAX_RESIDUAL_ASSIGNMENT_CELLS:
        return pairs
    cost = mismatch_cost_matrix(
        residual_actual,
        residual_expected,
        subfields=subfields,
        fuzzy_field_thresholds=fuzzy_field_thresholds,
        field_schemas=field_schemas,
    )
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs.extend(
        (
            assignment.unmatched_actual_indices[int(actual_idx)],
            assignment.unmatched_expected_indices[int(expected_idx)],
        )
        for actual_idx, expected_idx in zip(row_ind, col_ind, strict=True)
    )
    return pairs


def is_value_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    """List-like JSON arrays, not ``str`` / ``bytes`` (those are Sequences too)."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def as_rows(value: Any) -> list[Any]:
    return list(value) if is_value_sequence(value) else []


def is_array_schema(field_schema: Any) -> bool:
    """True when JSON Schema describes an array (incl. ``anyOf`` / ``oneOf`` / ``allOf``).

    Combinator-wrapped arrays (``anyOf: [{type: array, items: ...}, {type: null}]``)
    have no top-level ``type: array``; walk the same combinators as ``schema_items``.
    Gold/pred values are not consulted — a list in the extraction does not make
    a string field an array.
    """
    if not isinstance(field_schema, Mapping):
        return False
    raw = field_schema.get("type")
    types = raw if isinstance(raw, list) else [raw]
    if "array" in types or isinstance(field_schema.get("items"), dict):
        return True
    for key in ("anyOf", "oneOf", "allOf"):
        for alt in field_schema.get(key) or []:
            if is_array_schema(alt):
                return True
    return False


def array_item_properties(field_schema: Any) -> Mapping[str, Any]:
    """Column schemas for an array of objects: ``items.properties``, combinators flattened.

    ``field_schema`` is the array node (possibly ``anyOf`` [array, null]). Same
    ``schema_items`` / ``schema_properties`` helpers as extract GT lint. ``$ref``
    is not followed; callers inline with ``resolve_refs`` first. The mapping is
    not owned by the caller; do not mutate it.
    """
    if not isinstance(field_schema, Mapping):
        return {}
    return schema_properties(schema_items(field_schema))


def array_subfield_names(field_schema: Mapping[str, Any]) -> Sequence[str]:
    """Column names for one array of objects, from ``items.properties`` only."""
    return list(array_item_properties(field_schema).keys())


def _score_array(
    expected_rows: Any,
    actual_rows: Any,
    *,
    subfields: Sequence[str],
    fuzzy_field_thresholds: Mapping[str, float],
    field_schemas: Mapping[str, Any] | None = None,
    identity_keys: Sequence[str] | None = None,
) -> tuple[int, int, int, int, int]:
    expected_list = as_rows(expected_rows)
    actual_list = as_rows(actual_rows)
    expected_total = len(expected_list) * len(subfields)
    predicted_total = len(actual_list) * len(subfields)

    if len(expected_list) == 0 or len(subfields) == 0 or len(actual_list) == 0:
        return 0, expected_total, predicted_total, len(expected_list), len(actual_list)

    correct = 0
    for actual_idx, expected_idx in _assign_rows(
        actual_list,
        expected_list,
        subfields=subfields,
        fuzzy_field_thresholds=fuzzy_field_thresholds,
        field_schemas=field_schemas,
        identity_keys=identity_keys,
    ):
        actual_dict = actual_list[actual_idx] if isinstance(actual_list[actual_idx], Mapping) else {}
        expected_dict = expected_list[expected_idx] if isinstance(expected_list[expected_idx], Mapping) else {}
        correct += sum(
            cell_match(
                expected_dict.get(field),
                actual_dict.get(field),
                field,
                fuzzy_field_thresholds=fuzzy_field_thresholds,
                field_schema=(field_schemas or {}).get(field),
            )
            for field in subfields
        )

    return (
        correct,
        expected_total,
        predicted_total,
        len(expected_list),
        len(actual_list),
    )


def _row_identity(row: Any, keys: Sequence[str]) -> tuple[str, ...]:
    """Canonical identity, same cell key as declared-identity pairing."""
    if not isinstance(row, Mapping):
        return tuple("" for _ in keys)
    return tuple(_identity_cell_key(row.get(key)) for key in keys)


def compute_array_record_match_counts(
    expected: Any,
    actual: Any,
    data_schema: Mapping[str, Any] | None = None,
    fuzzy_field_thresholds: Mapping[str, float] | None = None,
    normalize_dates: bool = True,
    identity_keys_by_field: Mapping[str, Sequence[str]] | None = None,
) -> ArrayRecordMatchCounts | None:
    """Compute order-insensitive record matching counts for top-level arrays.

    The denominator follows the public LongArray-Extract scorer: every expected
    scalar field is one data point, and every expected array row subfield is one
    data point. Array row order is ignored through optimal one-to-one matching.

    When ``normalize_dates`` is set (the default), date-like strings on both
    sides are canonicalized to ISO format before comparison, aligned with the
    generic ``accuracy`` metric (json_subset_match).

    ``identity_keys_by_field`` maps a top-level array name to the row fields
    that identify a record. It applies only when the residual row product after
    exact-row matches are peeled exceeds ``_MAX_RESIDUAL_ASSIGNMENT_CELLS``.
    Otherwise pairing stays keyless.
    """
    expected = unwrap_value(expected, data_schema=data_schema)
    actual = unwrap_value(actual, data_schema=data_schema)
    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return None
    if normalize_dates:
        expected = normalize_dates_deep(expected)
        actual = normalize_dates_deep(actual)

    resolved = resolve_refs(data_schema) if isinstance(data_schema, Mapping) else {}
    schema_props = schema_properties(resolved)
    fuzzy = dict(DEFAULT_FUZZY_FIELD_THRESHOLDS if fuzzy_field_thresholds is None else fuzzy_field_thresholds)

    correct = 0
    expected_total = 0
    predicted_total = 0
    expected_rows = 0
    predicted_rows = 0
    arrays_scored = 0
    scalar_fields_scored = 0

    for field in sorted((set(expected) | set(actual)) - RESERVED_OUTPUT_KEYS):
        field_schema = schema_props.get(field, {})
        expected_value = expected.get(field)
        actual_value = actual.get(field)
        if is_array_schema(field_schema):
            subfield_names = array_subfield_names(field_schema)
            if len(subfield_names) == 0:
                continue
            field_schemas = array_item_properties(field_schema)
            identity_keys = None if identity_keys_by_field is None else identity_keys_by_field.get(field)
            expected_list = as_rows(expected_value)
            actual_list = as_rows(actual_value)
            scored = _score_array(
                expected_list,
                actual_list,
                subfields=subfield_names,
                fuzzy_field_thresholds=fuzzy,
                field_schemas=field_schemas,
                identity_keys=identity_keys,
            )
            (
                array_correct,
                array_expected_total,
                array_predicted_total,
                array_expected_rows,
                array_predicted_rows,
            ) = scored
            correct += array_correct
            expected_total += array_expected_total
            predicted_total += array_predicted_total
            expected_rows += array_expected_rows
            predicted_rows += array_predicted_rows
            arrays_scored += 1
        else:
            expected_total += 1
            # An omitted key is an implicit null prediction and always counts in
            # the precision denominator (an omitted GT-null field matches via
            # ``cell_match(None, None)``, so gating on ``field in actual`` let
            # correct exceed predicted_total and precision run past 1.0).
            predicted_total += 1
            scalar_fields_scored += 1
            if cell_match(
                expected_value,
                actual_value,
                field,
                fuzzy_field_thresholds=fuzzy,
                field_schema=field_schema,
            ):
                correct += 1

    if arrays_scored == 0 or expected_total <= 0:
        return None

    return ArrayRecordMatchCounts(
        correct=correct,
        expected_total=expected_total,
        predicted_total=predicted_total,
        expected_rows=expected_rows,
        predicted_rows=predicted_rows,
        arrays_scored=arrays_scored,
        scalar_fields_scored=scalar_fields_scored,
    )


class ArrayRecordMatchMetric:
    """Metric bundle for long-array extraction quality."""

    def __init__(
        self,
        fuzzy_field_thresholds: Mapping[str, float] | None = None,
        normalize_dates: bool = True,
    ):
        self._fuzzy_field_thresholds = fuzzy_field_thresholds
        self._normalize_dates = normalize_dates

    def compute(self, expected: Any, actual: Any, **kwargs: Any) -> list[MetricValue]:
        data_schema = kwargs.get("data_schema")
        fuzzy_field_thresholds = kwargs.get("fuzzy_field_thresholds", self._fuzzy_field_thresholds)
        normalize_dates = kwargs.get("normalize_dates", self._normalize_dates)
        identity_keys_by_field = kwargs.get("identity_keys_by_field")
        counts = compute_array_record_match_counts(
            expected=expected,
            actual=actual,
            data_schema=data_schema,
            fuzzy_field_thresholds=fuzzy_field_thresholds,
            normalize_dates=normalize_dates,
            identity_keys_by_field=identity_keys_by_field,
        )
        if counts is None:
            return []

        accuracy = counts.correct / counts.expected_total if counts.expected_total else 0.0
        precision = counts.correct / counts.predicted_total if counts.predicted_total else 0.0
        recall = accuracy
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        row_count_ratio = counts.predicted_rows / counts.expected_rows if counts.expected_rows else 0.0

        common_metadata = {
            "correct": counts.correct,
            "expected_total": counts.expected_total,
            "predicted_total": counts.predicted_total,
            "expected_rows": counts.expected_rows,
            "predicted_rows": counts.predicted_rows,
            "arrays_scored": counts.arrays_scored,
            "scalar_fields_scored": counts.scalar_fields_scored,
            "fuzzy_field_thresholds": dict(
                DEFAULT_FUZZY_FIELD_THRESHOLDS if fuzzy_field_thresholds is None else fuzzy_field_thresholds
            ),
            "normalize_dates": normalize_dates,
        }
        prf_metadata = {
            **common_metadata,
            "tp": counts.correct,
            "fp": counts.false_positive,
            "fn": counts.false_negative,
        }

        return [
            MetricValue(
                metric_name="array_record_accuracy",
                value=accuracy,
                metadata={
                    **common_metadata,
                    "passed": counts.correct,
                    "total": counts.expected_total,
                    "denominator": "expected_data_points",
                },
            ),
            MetricValue(
                metric_name="array_record_precision",
                value=precision,
                metadata=prf_metadata,
            ),
            MetricValue(
                metric_name="array_record_recall",
                value=recall,
                metadata=prf_metadata,
            ),
            MetricValue(metric_name="array_record_f1", value=f1, metadata=prf_metadata),
            MetricValue(
                metric_name="array_record_row_count_ratio",
                value=row_count_ratio,
                metadata={
                    **common_metadata,
                    "count": counts.predicted_rows,
                },
            ),
        ]
