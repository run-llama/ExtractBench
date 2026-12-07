"""Optional diagnostics from Datalab's published OmniExtractBench scorer."""

from collections.abc import Callable, Mapping
from functools import cache
from importlib.metadata import version
from typing import Any

from extract_bench.schemas.evaluation import MetricValue


class DatalabScoringError(ValueError):
    """An optional scorer error must never become an extraction failure."""


PREFIX = "datalab_field_matching_"
_METRICS = {key: f"{PREFIX}{key}" for key in ("accuracy", "precision", "recall", "f1")}


@cache
def load_scorer() -> tuple[Callable[..., dict[str, Any]], str]:
    """Check the optional install before inference or worker dispatch."""
    try:
        from omni_extract_bench import score
    except ModuleNotFoundError as exc:
        if exc.name != "omni_extract_bench":
            raise
        raise ValueError(
            'Install the scorer with pip install "llama-extract-bench[omniextractbench]" '
            "or use uv run --extra omniextractbench."
        ) from exc
    return score, version("omni-extract-bench")


def field_matching_metrics(
    prediction: Any,
    expected: Mapping[str, Any] | None,
    schema: Mapping[str, Any] | None,
    *,
    test_id: str,
) -> list[MetricValue]:
    if expected is None or schema is None or len(schema) == 0:
        return []
    score, scorer_version = load_scorer()
    # List normalization has already run. Datalab represents an unreadable
    # or missing object as None and defines all four rates on a 0–1 scale.
    try:
        result = score(prediction if isinstance(prediction, dict) else None, expected, schema)
    except Exception as exc:
        raise DatalabScoringError(f"{test_id}: OmniExtractBench scoring failed: {exc}") from exc
    metadata = {
        "scorer_version": scorer_version,
        "matching_exact": result["matching_exact"],
        "skipped_open_maps": result["skipped_open_maps"],
    }
    return [MetricValue(metric_name=name, value=result[key], metadata=metadata) for key, name in _METRICS.items()]
