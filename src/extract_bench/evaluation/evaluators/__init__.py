"""Product-specific evaluators."""

from typing import TYPE_CHECKING

from extract_bench.evaluation.evaluators.base import BaseEvaluator

__all__ = ["BaseEvaluator", "ExtractEvaluator"]

if TYPE_CHECKING:
    from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
else:

    def __getattr__(name: str) -> type[BaseEvaluator]:
        if name == "ExtractEvaluator":
            from extract_bench.evaluation.evaluators.extract import ExtractEvaluator

            return ExtractEvaluator
        raise AttributeError(name)
