from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.providers.extract import table_codegen_extract as tce
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest


def _provider(model: str, **base_config: object) -> tce.TableCodegenExtractProvider:
    return tce.TableCodegenExtractProvider("table_codegen_extract", {"model": model, **base_config})


def test_claude_codegen_cost_uses_listed_cache_rates() -> None:
    # Sonnet 5 listed rates: $2 in, $10 out, $0.20 cache read, $2.50 5m cache write.
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000}
    assert _provider("claude-sonnet-5")._codegen_cost(usage) == pytest.approx(2.0 + 10.0 + 0.20 + 2.50)


def test_custom_input_output_pricing_keeps_listed_cache_rates() -> None:
    provider = _provider("claude-opus-5-5", pricing={"claude-opus-5-5": (4.0, 20.0)})
    usage = {"cache_read": 1_000_000, "cache_write": 1_000_000}
    assert provider._codegen_cost(usage) == pytest.approx(0.20 + 5.0)


def test_cache_pricing_override() -> None:
    provider = _provider("claude-sonnet-5", cache_pricing={"claude-sonnet-5": (0.5, 3.0)})
    usage = {"cache_read": 1_000_000, "cache_write": 1_000_000}
    assert provider._codegen_cost(usage) == pytest.approx(0.5 + 3.0)


@pytest.mark.parametrize(
    ("model", "prompt", "expected"),
    [("gpt-5.4", 1000, 0.002875), ("claude-sonnet-5-5", 500, 0.00205), ("gemini-4-neon", 1000, 0.003075)],
)
def test_codegen_uses_provider_cache_accounting(model: str, prompt: int, expected: float) -> None:
    usage = {"input": prompt, "output": 100, "cache_read": 500}
    assert _provider(model)._codegen_cost(usage) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "second_prompt", "expected"),
    [
        ("gpt-5.4", 200_000, 400_000 * 2.5 + 200 * 15),
        ("gpt-5.4", 300_000, 500_000 * 5 + 200 * 22.5),
        ("gpt-6.2-sol", 300_000, 200_000 * 2 + 100 * 10 + 300_000 * 4 + 100 * 15),
    ],
)
def test_codegen_live_and_replay_apply_tiers_to_the_correct_calls(
    model: str,
    second_prompt: int,
    expected: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(model)
    document = SimpleNamespace(tables=lambda: [1], to_pages=list)
    monkeypatch.setattr(provider, "_parse_agentic", lambda request: (document, 1.25, 2, "parse-1"))

    def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        first = {"input": 200_000, "output": 100, "reported_calls": 1}
        total = {"input": 200_000 + second_prompt, "output": 200, "reported_calls": 2}
        kwargs["on_usage"](first)
        kwargs["on_usage"](total)
        return {"status": "done", "output": {}, "usage": total}

    monkeypatch.setattr(tce, "generate_extractor", generate)
    source = tmp_path / "document.pdf"
    source.touch()
    request = InferenceRequest.model_validate(
        {
            "example_id": "test",
            "source_file_path": str(source),
            "product_type": "extract",
            "schema_override": {"type": "object"},
        }
    )
    pipeline = PipelineSpec.model_validate(
        {
            "pipeline_name": "table_codegen_extract",
            "provider_name": "table_codegen_extract",
            "product_type": "extract",
        }
    )
    raw = provider.run_inference(pipeline, request).raw_output
    assert raw["codegen_cost_usd"] == pytest.approx(expected / 1e6)
    assert raw["cost_per_page_usd"] == pytest.approx((1.25 + expected / 1e6) / 2)
    assert provider.repriced_output({**raw, "codegen_cost_usd": 0.0, "cost_usd": 0.0}) == raw
    raw.pop("codegen_calls")
    ambiguous = provider.repriced_output(raw)
    assert ambiguous["_cost_complete"] is False
    assert ambiguous["cost_usd"] == 1.25


def test_codegen_write_lifetimes_are_disjoint_prompt_subsets() -> None:
    usage = {"input": 1000, "cache_read": 500, "cache_write": 300, "cache_write_12h": 100, "output": 100}
    assert _provider("gpt-6.2-sol")._codegen_cost(usage) == pytest.approx(
        (200 * 2 + 500 * 0.10 + 200 * 2.50 + 100 * 5 + 100 * 10) / 1e6,
    )
