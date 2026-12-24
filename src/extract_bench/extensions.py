"""Public extension points for building a benchmark harness on top of extract-bench.

Register custom inference providers, pipelines and output types.

- :func:`register_provider` / :func:`register_pipeline` — new extraction
  systems and their configurations.
- :func:`register_product_type` + :func:`register_output_model` — a new task
  (e.g. question answering) with its own normalized output schema.
- :meth:`ExtractEvaluator.compute_metrics` — this package's extract metric
  selection, returning :class:`ExtractMetricBundle` (metrics plus the
  normalized :class:`ExtractScoringInputs` they scored) instead of an
  ``EvaluationResult``. A harness with its own result model calls it, appends
  its own metrics, and builds its own result — so the metric wiring lives in
  one place rather than being copied and left to drift.

Registrations take effect when the extension module is imported, so an
extension package typically performs them in its top-level ``__init__``::

    from extract_bench.extensions import register_pipeline, register_provider
    from extract_bench.inference.providers.base import Provider
    from extract_bench.schemas.pipeline import PipelineSpec
    from extract_bench.schemas.product import ProductType

    @register_provider("my_extractor")
    class MyExtractor(Provider):
        ...

    register_pipeline(
        PipelineSpec(
            pipeline_name="my_extractor_default",
            provider_name="my_extractor",
            product_type=ProductType.EXTRACT,
            config={"model": "v1"},
        )
    )

The CLI is a Google Fire class; subclass :class:`extract_bench.cli.BenchCLI` and
add attributes for extra command groups.
"""

from extract_bench.evaluation.evaluators.extract import (
    ExtractEvaluator,
    ExtractMetricBundle,
    ExtractScoringInputs,
    is_extract_test_case,
)
from extract_bench.inference.pipelines import register_pipeline
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline_io import register_output_model, registered_output_models
from extract_bench.schemas.product import (
    ExtensionProductType,
    register_product_type,
    registered_product_types,
)

__all__ = [
    "ExtensionProductType",
    "ExtractEvaluator",
    "ExtractMetricBundle",
    "ExtractScoringInputs",
    "is_extract_test_case",
    "register_output_model",
    "register_pipeline",
    "register_product_type",
    "register_provider",
    "registered_output_models",
    "registered_product_types",
]
