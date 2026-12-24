"""Shared metric display names and tooltip explanations.

Single source of truth for metric metadata used across all report generators
(aggregation dashboard, detailed report, comparison report).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable


@dataclasses.dataclass(frozen=True)
class MetricInfo:
    """Display metadata for a single evaluation metric."""

    display_name: str
    tooltip: str


# ---------------------------------------------------------------------------
# Master metric definitions — superset of all report display-name dicts.
# Tooltip text is derived from the actual evaluation / metric code.
# ---------------------------------------------------------------------------
METRIC_DEFINITIONS: dict[str, MetricInfo] = {
    # ── Extract: the three headline metrics ──
    # Definitions follow the ExtractBench paper (Metric Details appendix). The
    # three nest by construction on any document where all three are defined:
    # value F1 >= page F1 >= word-level grounding F1, because a cell is only
    # eligible for grounding credit once its value is already accepted.
    "extract_unified_value_f1": MetricInfo(
        "Value F1",
        "The headline metric. Output is flattened into cells (one per scalar field and per "
        "aligned record subfield) and a cell is correct when it matches its expected "
        "counterpart after normalization. Records pair by a globally optimal one-to-one "
        "assignment, so a correct record counts in any output position. Every scalar field "
        "enters both denominators and an omitted key scores as an explicit null, so a "
        "faithful null is credited and a hallucinated value costs both precision and recall. "
        "Per-document micro F1; slice scores are unweighted means over documents.",
    ),
    "extract_unified_grounded_f1": MetricInfo(
        "Bounding Box F1",
        "Word-level grounding. A cell counts only when its value is accepted AND its predicted "
        "citation box overlaps an accepted evidence box for that field at IoU >= 0.5 on the "
        "correct page. Precision counts only gradeable claims (citations on cells aligned to "
        "box-bearing ground truth); recall counts ground-truth cells carrying a verified box. "
        "Documents whose ground truth has no verified boxes emit no score at all rather than a "
        "zero, so this averages over box-bearing documents only.",
    ),
    "extract_unified_page_f1": MetricInfo(
        "Page F1",
        "Page-level grounding: the same rule as Bounding Box F1 with page membership replacing "
        "the box overlap test. A cell counts when its value is accepted and the page it cites "
        "is correct. Like the box metric, documents whose ground truth carries no page evidence "
        "emit no score rather than a zero.",
    ),
    "extract_unified_value_precision": MetricInfo(
        "Value Precision",
        "Precision half of Value F1: correct cells / predicted cells. Surplus or duplicated "
        "records lower it; a truncated list does not.",
    ),
    "extract_unified_value_recall": MetricInfo(
        "Value Recall",
        "Recall half of Value F1: correct cells / expected cells. Missing records lower it, "
        "which is why a precision-recall gap is the long-list truncation signature.",
    ),
    "extract_unified_bbox_precision": MetricInfo(
        "Box Area Precision",
        "Mean fraction of cited area inside accepted evidence for correct values. Missing boxes score zero.",
    ),
    "extract_unified_bbox_recall": MetricInfo(
        "Box Area Recall",
        "Mean fraction of the best-covered accepted source area cited for correct values. Missing boxes score zero.",
    ),
    "extract_unified_grounded_precision": MetricInfo(
        "Bounding Box Precision",
        "Precision half of Bounding Box F1, over gradeable citation claims only.",
    ),
    "extract_unified_grounded_recall": MetricInfo(
        "Bounding Box Recall",
        "Recall half of Bounding Box F1, over ground-truth cells carrying a verified box.",
    ),
    "extract_unified_page_precision": MetricInfo(
        "Page Precision",
        "Precision half of Page F1.",
    ),
    "extract_unified_page_recall": MetricInfo(
        "Page Recall",
        "Recall half of Page F1.",
    ),
    # ── Extract: everything else ──
    "accuracy": MetricInfo(
        "Accuracy",
        "JSON subset match comparing expected vs actual extracted data. Supports date "
        "normalization and weighted scoring by leaf node count.",
    ),
}


# ---------------------------------------------------------------------------
# Headline metric ordering.
# ---------------------------------------------------------------------------
# The three metrics the ExtractBench paper reports, in the order they should be
# shown. Everything else is secondary and sorts after a separator. Without this,
# metric menus sorted alphabetically and defaulted to whatever came first --
# "accuracy", a legacy JSON-subset score the paper does not report.
EXTRACT_HEADLINE_METRICS: tuple[str, ...] = (
    "extract_unified_value_f1",
    "extract_unified_grounded_f1",
    "extract_unified_page_f1",
)

# Sentinel inserted between the headline block and the rest so report UIs can
# draw a divider. It is not a metric and must never be selectable.
METRIC_GROUP_SEPARATOR = "__separator__"

# The metric a report opens on for an extract split.
EXTRACT_DEFAULT_METRIC = "extract_unified_value_f1"


def order_metrics(metric_names: Iterable[str], *, separator: bool = True) -> list[str]:
    """Headline metrics first (in paper order), then the rest alphabetically.

    ``separator`` inserts :data:`METRIC_GROUP_SEPARATOR` between the two blocks
    when both are non-empty, so a menu can render a divider. Callers that cannot
    represent a divider pass ``separator=False`` and get a plain ordering.
    """
    present = set(metric_names)
    head = [m for m in EXTRACT_HEADLINE_METRICS if m in present]
    tail = sorted(present - set(head))
    if separator and head and tail:
        return [*head, METRIC_GROUP_SEPARATOR, *tail]
    return [*head, *tail]


def display_name(metric_key: str) -> str:
    """Return human-friendly display name for a metric.

    Falls back to title-cased key with underscores replaced by spaces.
    """
    info = METRIC_DEFINITIONS.get(metric_key)
    if info is not None:
        return info.display_name
    return metric_key.replace("_", " ").title()


def tooltip(metric_key: str) -> str:
    """Return tooltip explanation for a metric.

    Returns empty string when no tooltip is available (dynamic fallbacks
    are handled by the JS ``tooltipIcon()`` function in each report).
    """
    info = METRIC_DEFINITIONS.get(metric_key)
    if info is not None:
        return info.tooltip
    return ""


def display_name_dict() -> dict[str, str]:
    """Return ``{metric_key: display_name}`` for embedding in report JS."""
    return {k: v.display_name for k, v in METRIC_DEFINITIONS.items()}


def tooltip_dict() -> dict[str, str]:
    """Return ``{metric_key: tooltip_text}`` for embedding in report JS."""
    return {k: v.tooltip for k, v in METRIC_DEFINITIONS.items()}
