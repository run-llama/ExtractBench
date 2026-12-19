from __future__ import annotations

from pathlib import Path

import pytest

from extract_bench.evaluation.runner import EvaluationRunner
from extract_bench.schemas.evaluation import EvaluationResult, MetricValue, RunStat


def test_runner_uses_avg_for_macro_and_micro_for_pooled_extract_metrics() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        EvaluationResult(
            test_id="a",
            example_id="a",
            pipeline_name="p",
            product_type="extract",
            success=True,
            metrics=[
                MetricValue(
                    metric_name="extract_unified_value_precision",
                    value=0.5,
                    metadata={"tp": 1, "fp": 1, "fn": 1},
                ),
                MetricValue(
                    metric_name="extract_unified_value_recall",
                    value=0.5,
                    metadata={"tp": 1, "fp": 1, "fn": 1},
                ),
                MetricValue(
                    metric_name="extract_unified_value_f1",
                    value=0.5,
                    metadata={"tp": 1, "fp": 1, "fn": 1},
                ),
            ],
        ),
        EvaluationResult(
            test_id="b",
            example_id="b",
            pipeline_name="p",
            product_type="extract",
            success=True,
            metrics=[
                MetricValue(
                    metric_name="extract_unified_value_precision",
                    value=1.0,
                    metadata={"tp": 3, "fp": 0, "fn": 0},
                ),
                MetricValue(
                    metric_name="extract_unified_value_recall",
                    value=1.0,
                    metadata={"tp": 3, "fp": 0, "fn": 0},
                ),
                MetricValue(
                    metric_name="extract_unified_value_f1",
                    value=1.0,
                    metadata={"tp": 3, "fp": 0, "fn": 0},
                ),
            ],
        ),
    ]

    aggregate = runner._aggregate_metrics(results)

    assert aggregate["avg_extract_unified_value_f1"] == 0.75
    assert aggregate["micro_extract_unified_value_precision"] == pytest.approx(0.8)
    assert aggregate["micro_extract_unified_value_recall"] == pytest.approx(0.8)
    assert aggregate["micro_extract_unified_value_f1"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# Count-as-zero padding (genuine failures drag avg_* scores down)
# ---------------------------------------------------------------------------


def _success(test_id: str, metrics: list[MetricValue], product_type: str = "extract") -> EvaluationResult:
    return EvaluationResult(
        test_id=test_id,
        example_id=test_id,
        pipeline_name="p",
        product_type=product_type,
        success=True,
        metrics=metrics,
    )


def _failure(
    test_id: str,
    error: str = "provider produced no usable output",
    product_type: str = "extract",
) -> EvaluationResult:
    return EvaluationResult(
        test_id=test_id,
        example_id=test_id,
        pipeline_name="p",
        product_type=product_type,
        success=False,
        metrics=[],
        error=error,
    )


def test_genuine_failures_pad_score_metrics_with_zeros() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        _success("a", [MetricValue(metric_name="extract_unified_value_f1", value=0.8)]),
        _success("b", [MetricValue(metric_name="extract_unified_value_f1", value=0.6)]),
        _failure("c"),
        _failure("d"),
    ]

    aggregate = runner._aggregate_metrics(results)

    # Average over all 4 attempted examples, not just the 2 survivors
    assert aggregate["avg_extract_unified_value_f1"] == pytest.approx(0.35)
    assert aggregate["min_extract_unified_value_f1"] == 0.0
    assert aggregate["max_extract_unified_value_f1"] == 0.8


def test_infra_failures_do_not_pad() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        _success("a", [MetricValue(metric_name="extract_unified_value_f1", value=0.8)]),
        _success("b", [MetricValue(metric_name="extract_unified_value_f1", value=0.6)]),
        # Harness-side errors: must not move the provider's score
        _failure("c", error="Worker error: evaluator crashed"),
        _failure("d", error="Evaluation error: division by zero"),
        _failure("e", error="Task execution error: cancelled"),
    ]

    aggregate = runner._aggregate_metrics(results)

    assert aggregate["avg_extract_unified_value_f1"] == pytest.approx(0.7)
    assert aggregate["min_extract_unified_value_f1"] == 0.6


def test_count_metadata_metrics_are_not_padded() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        _success("a", [MetricValue(metric_name="custom_elements", value=1.0, metadata={"count": 1})]),
        _success("b", [MetricValue(metric_name="custom_elements", value=0.0, metadata={"count": 0})]),
        _failure("c"),
    ]

    aggregate = runner._aggregate_metrics(results)

    assert aggregate["avg_custom_elements"] == pytest.approx(0.5)
    assert aggregate["total_custom_elements"] == 1.0


def test_metrics_outside_unit_range_are_not_padded() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        _success("a", [MetricValue(metric_name="some_measure", value=0.5)]),
        _success("b", [MetricValue(metric_name="some_measure", value=3.0)]),
        _failure("c"),
    ]

    aggregate = runner._aggregate_metrics(results)

    assert aggregate["avg_some_measure"] == pytest.approx(1.75)


def test_no_failures_is_a_no_op() -> None:
    runner = EvaluationRunner(output_dir=Path("/tmp/unused"))
    results = [
        _success("a", [MetricValue(metric_name="extract_unified_value_f1", value=0.8)]),
        _success("b", [MetricValue(metric_name="extract_unified_value_f1", value=0.6)]),
    ]

    aggregate = runner._aggregate_metrics(results)

    assert aggregate["avg_extract_unified_value_f1"] == pytest.approx(0.7)
    assert aggregate["min_extract_unified_value_f1"] == 0.6


@pytest.mark.parametrize("success", [True, False])
def test_extract_operational_stats_include_spend_and_time_beyond_both_quality_windows(success: bool) -> None:
    results = [
        EvaluationResult(
            test_id="early",
            example_id="early",
            pipeline_name="p",
            product_type="extract",
            success=True,
            stats=[RunStat(name="cost_usd", value=1.0, unit="$"), RunStat(name="latency_ms", value=1_000, unit="ms")],
        ),
        EvaluationResult(
            test_id="late",
            example_id="late",
            pipeline_name="p",
            product_type="extract",
            success=success,
            stats=[
                RunStat(name="cost_usd", value=2.0, unit="$"),
                RunStat(name="latency_ms", value=10_800_001, unit="ms"),
            ],
        ),
    ]
    stats = EvaluationRunner(Path("/tmp/unused"))._aggregate_stats(results)
    assert stats["cost_usd"]["total"] == 3.0
    assert stats["latency_ms"]["total"] == 10_801_001
    assert stats["latency_ms"]["avg"] == 10_801_001 / 2
    assert stats["latency_ms"]["count"] == stats["cost_usd"]["count"] == 2
