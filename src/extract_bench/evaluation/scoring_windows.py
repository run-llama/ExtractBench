"""Fixed ExtractBench reporting windows, independent of execution deadlines."""

from collections.abc import Mapping, Sequence
from typing import Literal

from extract_bench.schemas.evaluation import MetricValue

ScoringWindow = Literal["30m", "3h"]


class ScoringWindowValues:
    OFFICIAL: ScoringWindow = "30m"
    EXTENDED: ScoringWindow = "3h"


SCORING_WINDOWS_MS: Mapping[ScoringWindow, int] = {
    ScoringWindowValues.OFFICIAL: 30 * 60 * 1_000,
    ScoringWindowValues.EXTENDED: 3 * 60 * 60 * 1_000,
}
CONFIDENCE_SIGNAL_COVERAGE = "confidence_signal_coverage"
_TRUE_POSITIVES = "tp"
_CREDIT_COUNTS = frozenset(
    {"passed", "verified_passed", "score_sum", "v_correct", "g_correct", "p_correct", "correct", "bbox_iou_pass_sum"}
)

_RULE_RESULTS = "rule_results"
_RULE_PASS_FLAGS = frozenset(
    {
        "passed",
        "value_pass",
        "page_pass",
        "page_qualified",
        "bbox_qualified",
        "bbox_covered_pass",
        "cls_pass",
        "loc_pass",
        "attr_pass",
        "element_pass",
    }
)
_RULE_IOU_SCORES = frozenset({"bbox_iou", "bbox_iou_pass"})


def metric_base_name(name: str) -> str:
    """Remove a reporting-window suffix before classifying a metric."""
    for window in SCORING_WINDOWS_MS:
        suffix = f"@{window}"
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def windowed_metrics(metrics: Sequence[MetricValue], latency_ms: int) -> list[MetricValue]:
    """Publish both timed views and alias unsuffixed scores to the official one.

    A late prediction earns zero credit, with its counts adjusted consistently
    for pooled metrics. Confidence ranks describe returned fields and exclude
    late predictions. Exactly-at-deadline results are included in each window.
    The original inference output and operational statistics are not modified.
    """
    result = []
    for metric in metrics:
        for window, cutoff_ms in SCORING_WINDOWS_MS.items():
            late = latency_ms > cutoff_ms
            if late and metric.metric_name.startswith("confidence_"):
                continue
            metadata = metric.metadata
            if late:
                metadata = {
                    **metadata,
                    **dict.fromkeys(_CREDIT_COUNTS.intersection(metadata), 0),
                }
                if _RULE_RESULTS in metadata:
                    metadata[_RULE_RESULTS] = [
                        {
                            **rule,
                            **dict.fromkeys(_RULE_PASS_FLAGS.intersection(rule), False),
                            **dict.fromkeys(_RULE_IOU_SCORES.intersection(rule), 0.0),
                            "reason": "completion_deadline_exceeded",
                        }
                        for rule in metadata[_RULE_RESULTS]
                    ]
                if _TRUE_POSITIVES in metadata:
                    tp = metadata[_TRUE_POSITIVES]
                    metadata[_TRUE_POSITIVES] = 0
                    # PRF counters preserve both predicted and reference totals;
                    # rule pass rates classify each trial once as passed or failed.
                    error_keys = (
                        ("fp", "fn") if metric.metric_name.endswith(("_precision", "_recall", "_f1")) else ("fp",)
                    )
                    for key in error_keys:
                        if key in metadata:
                            metadata[key] += tp
            bounded = metric.model_copy(
                update={
                    "metric_name": f"{metric.metric_name}@{window}",
                    "value": 0.0 if late else metric.value,
                    "metadata": metadata,
                },
            )
            result.append(bounded)
            if window == ScoringWindowValues.OFFICIAL:
                result.append(bounded.model_copy(update={"metric_name": metric.metric_name}))
    return result
