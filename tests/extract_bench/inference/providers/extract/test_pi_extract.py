"""pi_extract runs a local stand-in for the pi CLI; no model is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.agent_evidence import agent_evidence_instruction
from extract_bench.inference.providers.extract.pi_extract import PiExtractProvider, summarize_pi_events
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType

PIPELINE = "pi_extract_hy4_vision_evidence"
_BASE_CONFIG = {
    "model": "hy4",
    "base_url": "https://example.invalid/v1",
    "max_tokens": 65_536,
    "context_window": 1_048_576,
    "input_price_per_1m": 1.0,
    "output_price_per_1m": 2.0,
    "cache_read_price_per_1m": 0.1,
}


def _provider(**config: Any) -> PiExtractProvider:
    return PiExtractProvider("pi_extract", {**_BASE_CONFIG, **config})


def _assistant_message_end(**usage_overrides: Any) -> str:
    usage = {
        "input": 1000,
        "cacheRead": 100,
        "cacheWrite": 0,
        "output": 20,
        "reasoning": 5,
        "totalTokens": 1020,
        "cost": {"input": 0.0005, "output": 0.0006, "cacheRead": 0.000005, "cacheWrite": 0, "total": 0.001105},
        **usage_overrides,
    }
    return json.dumps({"type": "message_end", "message": {"role": "assistant", "usage": usage}})


def _error_message_end(error_message: str) -> str:
    return json.dumps(
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": error_message}}
    )


def test_hy4_pipeline_uses_tokenhub_list_prices_and_runner_deadline() -> None:
    spec = get_pipeline(PIPELINE)
    assert spec.provider_name == "pi_extract"
    assert spec.product_type == ProductType.EXTRACT
    assert spec.per_file_timeout is None
    assert not {"timeout", "timeout_s"} & set(spec.config)
    assert spec.config["base_url"] == "https://tokenhub-intl.tencentcloudmaas.com/v1"
    assert spec.config["api_key_env"] == "TENCENT_TOKENHUB_API_KEY"
    assert spec.config["enable_vision"] is True
    assert spec.config["evidence_mode"] is True
    assert (
        spec.config["input_price_per_1m"],
        spec.config["output_price_per_1m"],
        spec.config["cache_read_price_per_1m"],
    ) == (0.834, 2.501, 0.042)
    assert EXTRACT_HARD_TIMEOUT_S == 3 * 60 * 60
    provider = create_provider(spec)
    assert isinstance(provider, PiExtractProvider)


@pytest.mark.parametrize("missing", ["model", "base_url", "input_price_per_1m", "max_tokens", "context_window"])
def test_missing_model_configuration_is_rejected_before_starting_pi(missing: str) -> None:
    config = {key: value for key, value in _BASE_CONFIG.items() if key != missing}
    with pytest.raises(ProviderConfigError, match=missing):
        PiExtractProvider("pi_extract", config)


def test_api_key_comes_from_the_named_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENCENT_TOKENHUB_API_KEY", "from-env")
    assert _provider(api_key_env="TENCENT_TOKENHUB_API_KEY")._api_key == "from-env"
    assert _provider(api_key_env="TENCENT_TOKENHUB_API_KEY", api_key="direct")._api_key == "direct"


def test_models_json_carries_endpoint_prices_sampling_and_vision() -> None:
    provider = _provider(
        provider_label="tencent-tokenhub",
        api_key="key",
        reasoning_effort="high",
        enable_vision=True,
    )
    entry = provider._build_models_json()["providers"]["tencent-tokenhub"]
    assert entry["baseUrl"] == "http://model-gateway:8080/v1"
    assert entry["api"] == "openai-completions"
    assert entry["apiKey"] == "local-proxy"
    (model,) = entry["models"]
    assert model["id"] == "hy4"
    assert model["input"] == ["text", "image"]
    assert model["samplingParams"] == {"reasoning_effort": "high"}
    assert model["cost"] == {"input": 1.0, "output": 2.0, "cacheRead": 0.1, "cacheWrite": 0}

    (plain,) = _provider()._build_models_json()["providers"]["openai-compatible"]["models"]
    assert plain["input"] == ["text"]
    assert "samplingParams" not in plain


def test_cmd_is_hermetic_and_keeps_the_prompt_out_of_argv() -> None:
    cmd = _provider(provider_label="tencent-tokenhub")._build_cmd()
    assert cmd[0] == "pi"
    assert cmd[cmd.index("--provider") + 1] == "tencent-tokenhub"
    assert cmd[cmd.index("--model") + 1] == "hy4"
    assert cmd[cmd.index("--mode") + 1] == "json"
    assert set(cmd[cmd.index("--tools") + 1].split(",")) == {"bash", "read", "write", "edit"}
    for flag in ("--approve", "--no-session", "--no-skills", "--no-extensions", "--no-prompt-templates"):
        assert flag in cmd
    assert cmd[-1] == "-p"


def test_prompt_adds_evidence_rule_and_extra_instructions() -> None:
    schema = {"type": "object", "properties": {"invoice_number": {"type": "string"}}}
    base = _provider()._build_prompt(schema, "input.pdf")
    evidence = _provider(evidence_mode=True)._build_prompt(schema, "input.pdf")
    assert evidence == base + "\n" + agent_evidence_instruction()
    assert _provider(extra_instructions="Note.")._build_prompt(schema, "input.pdf") == base + "\n\nNote."


def test_summarize_events_sums_assistant_turns_and_tool_failures() -> None:
    lines = [
        json.dumps({"type": "message_end", "message": {"role": "user"}}),
        _assistant_message_end(input=10, cacheRead=2, output=3, reasoning=1, totalTokens=13),
        "not-json",
        _assistant_message_end(input=7, cacheRead=1, output=5, reasoning=2, totalTokens=12),
        json.dumps({"type": "tool_execution_end", "toolName": "read", "isError": False}),
        json.dumps({"type": "tool_execution_end", "toolName": "bash", "isError": True, "args": {}, "result": "x"}),
        _error_message_end("404: model not found"),
    ]
    summary = summarize_pi_events(lines)
    assert summary.usage == {
        "input_tokens": 17,
        "cached_input_tokens": 3,
        "cache_write_tokens": 0,
        "output_tokens": 8,
        "reasoning_output_tokens": 3,
        "total_tokens": 25,
    }
    assert summary.cost["total"] == pytest.approx(0.001105 * 2)
    assert summary.error_messages == ["404: model not found"]
    assert summary.tool_diagnostics["completed"] == 2
    assert summary.tool_diagnostics["failures"] == [{"tool": "bash", "args": {}, "result": "x"}]


@pytest.mark.parametrize(
    ("error_message", "expected", "match"),
    [
        ("429 Too Many Requests: quota exceeded", ProviderRateLimitError, "rate-limited"),
        ("503 Service Unavailable: model overloaded", ProviderTransientError, "transient"),
        ("Provider finish_reason: content_filter", ProviderPermanentError, "CLI exited 0"),
    ],
)
def test_error_events_fail_even_when_pi_exits_zero(error_message: str, expected: type[Exception], match: str) -> None:
    summary = summarize_pi_events([_error_message_end(error_message)])
    with pytest.raises(expected, match=match):
        _provider()._raise_for_status(0, summary)


def _request(tmp_path: Path) -> InferenceRequest:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4 fake")
    return InferenceRequest(
        example_id="invoice",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"invoice_number": {"type": "string"}}},
    )


def _spec(config: dict[str, Any]) -> PipelineSpec:
    return PipelineSpec(
        pipeline_name="pi_test", provider_name="pi_extract", product_type=ProductType.EXTRACT, config=config
    )


def test_reprice_pi_counts_cache_reads_separately_and_reasoning_only_once() -> None:
    provider = _provider(input_price_per_1m=1.5, output_price_per_1m=7.5, cache_read_price_per_1m=0.15)
    summary = summarize_pi_events(
        [
            _assistant_message_end(input=100, cacheRead=900, output=20, reasoning=5, totalTokens=1020),
            _assistant_message_end(input=50, cacheRead=0, cacheWrite=10, output=30, totalTokens=90),
        ]
    )
    saved = {
        "usage": summary.usage,
        "num_pages": 4,
        "cost_usd": summary.cost["total"],
        "_pi_cost_breakdown": summary.cost,
    }

    revised = provider.repriced_output(saved)

    expected = (150 * 1.5 + 900 * 0.15 + 50 * 7.5) / 1e6
    assert revised["cost_usd"] == pytest.approx(expected)
    assert revised["cost_per_page_usd"] == pytest.approx(expected / 4)
    assert revised["pricing"]["cache_read_price_per_1m"] == 0.15
    assert revised["_pi_cost_breakdown"] == saved["_pi_cost_breakdown"]
    assert saved["cost_usd"] == pytest.approx(0.001105 * 2)
    assert provider.repriced_output(revised) == revised


@pytest.mark.parametrize(
    "fields",
    [
        {"proxy": {"observed_usd": 0.30}},
        {"_cost_complete": False},
        {"_cost_usage_observed": False},
        {"usage": None},
        {"usage": {"input_tokens": 10}},
        {"usage": {"input_tokens": 0, "output_tokens": 0}},
        {"usage": {"input_tokens": 5, "cached_input_tokens": -1, "output_tokens": 3}},
        {"usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 20}},
    ],
)
def test_pi_repricing_preserves_metered_bills_and_incomplete_usage(fields: dict[str, Any]) -> None:
    saved = {"cost_usd": 0.30, "usage": {"input_tokens": 10, "output_tokens": 5}, **fields}
    assert _provider().repriced_output(saved) == saved


def test_missing_pi_turn_cost_keeps_other_turns_but_marks_cli_incomplete() -> None:
    missing = json.loads(_assistant_message_end())
    del missing["message"]["usage"]["cost"]
    summary = summarize_pi_events([_assistant_message_end(), json.dumps(missing)])
    assert summary.cost["total"] == pytest.approx(0.001105)
    assert not summary.cost_complete


def test_non_pdf_sources_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "invoice.png"
    source.write_bytes(b"image")
    request = _request(tmp_path).model_copy(update={"source_file_path": str(source)})
    with pytest.raises(ProviderPermanentError, match="PDFs only"):
        _provider().run_inference(_spec(_BASE_CONFIG), request)


def test_null_cost_detail_preserves_the_known_turn_total() -> None:
    message = {"role": "assistant", "usage": {"cost": {"total": 0.001, "cacheRead": None}}}
    summary = summarize_pi_events([json.dumps({"type": "message_end", "message": message})])
    assert summary.cost_observed and summary.cost["total"] == 0.001
    assert not summary.cost_complete
