"""codebuddy_extract runs a local stand-in for the CodeBuddy CLI; no model is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.agents.meter import Meter
from extract_bench.inference.cost_contract import COST_USD, RAW_COST_COMPLETE
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.agent_evidence import agent_evidence_instruction
from extract_bench.inference.providers.extract.codebuddy_extract import (
    CodeBuddyExtractProvider,
    usage_from_events,
)
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType
from extract_bench.utils.model_prices import chat_plan

_BASE_CONFIG = {
    "model": "hy4-flash",
    "url": "https://example.invalid/v1/chat/completions",
    "api_key": "test-key",
    "input_price_per_1m": 1.0,
    "output_price_per_1m": 2.0,
    "cache_read_price_per_1m": 0.1,
}


def _provider(**config: Any) -> CodeBuddyExtractProvider:
    return CodeBuddyExtractProvider("codebuddy_extract", {**_BASE_CONFIG, **config})


def _result_event(*, input_tokens: int = 1000, cache_read: int = 400, output_tokens: int = 50, **extra: Any) -> str:
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "DONE",
            "usage": {
                "input_tokens": input_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": 0,
                "output_tokens": output_tokens,
            },
            **extra,
        }
    )


def _stage_event(stage_id: str, *, input_tokens: int, output_tokens: int, cache_read: int = 0) -> str:
    usage = {"input_tokens": input_tokens, "output_tokens": output_tokens, "cache_read_input_tokens": cache_read}
    return json.dumps(
        {
            "type": "system",
            "subtype": "usage_update",
            "_meta": {"codebuddy.ai/turnUsage": {"kind": "stage", "stage": {"id": stage_id, "usage": usage}}},
        }
    )


@pytest.mark.parametrize(
    ("pipeline", "model", "expected_usd"),
    [
        ("codebuddy_extract_hy4_evidence", "hy4", 0.015041),
        ("codebuddy_extract_hy4_flash_evidence", "hy4-flash", 0.001281),
    ],
)
def test_codebuddy_uses_the_requested_model_and_its_tokenhub_list_prices(
    pipeline: str,
    model: str,
    expected_usd: float,
) -> None:
    spec = get_pipeline(pipeline)
    provider = create_provider(spec)
    assert isinstance(provider, CodeBuddyExtractProvider)
    assert spec.product_type == ProductType.EXTRACT
    assert spec.config["url"] == "https://tokenhub-intl.tencentcloudmaas.com/v1/chat/completions"
    assert spec.config["api_key_env"] == "TENCENT_TOKENHUB_API_KEY"
    assert spec.config["evidence_mode"] is True
    (entry,) = provider._build_models_json()["models"]
    assert entry["id"] == model
    assert entry["supportsImages"] is True

    meter = Meter(chat_plan(spec.config))
    bill = meter.charge({"input": 10_000, "cached": 100_000, "output": 1_000})
    assert bill["cost_usd"] == expected_usd


@pytest.mark.parametrize("missing", ["model", "url", "input_price_per_1m"])
def test_missing_endpoint_model_or_prices_is_a_config_error(missing: str) -> None:
    config = {key: value for key, value in _BASE_CONFIG.items() if key != missing}
    with pytest.raises(ProviderConfigError, match=missing):
        CodeBuddyExtractProvider("codebuddy_extract", config)


def test_models_json_references_the_key_env_var_and_never_holds_the_key() -> None:
    config = _provider(api_key_env="TENCENT_TOKENHUB_API_KEY")._build_models_json()
    (entry,) = config["models"]
    assert entry["id"] == "hy4-flash"
    assert entry["url"] == "http://model-gateway:8080/v1/chat/completions"
    assert entry["apiKey"] == "${TENCENT_TOKENHUB_API_KEY}"
    assert entry["supportsToolCall"] is True
    assert entry["supportsImages"] is True
    assert config["availableModels"] == ["hy4-flash"]
    assert "test-key" not in json.dumps(config)


def test_cmd_blocks_web_tools_and_host_settings() -> None:
    cmd = _provider()._build_cmd(Path("/tmp/mcp.json"))
    assert cmd[:3] == ["codebuddy", "-p", "-y"]
    assert cmd[cmd.index("--model") + 1] == "hy4-flash"
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    assert cmd[cmd.index("--disallowedTools") + 1] == "WebSearch,WebFetch"
    tools = set(cmd[cmd.index("--tools") + 1].split(","))
    assert {"Bash", "Read", "ViewImage", "Write", "Edit", "Grep"} <= tools
    assert tools.isdisjoint({"WebSearch", "WebFetch", "default"})
    assert cmd[cmd.index("--setting-sources") + 1] == "user"
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd


def test_prompt_adds_evidence_rule_and_moves_a_large_schema_to_a_file(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"invoice_number": {"type": "string"}}}
    base = _provider()._build_prompt(schema, "input.pdf")
    assert (
        _provider(evidence_mode=True)._build_prompt(schema, "input.pdf") == base + "\n" + agent_evidence_instruction()
    )

    prompt, delivery = _provider()._stage_prompt(schema, "input.pdf", tmp_path)
    assert (delivery, prompt) == ("inline", base)
    big = {"type": "object", "properties": {f"field_{i:05d}": {"type": "string"} for i in range(5000)}}
    prompt, delivery = _provider()._stage_prompt(big, "input.pdf", tmp_path)
    assert delivery == "file"
    assert "./schema.json" in prompt and "field_00001" not in prompt
    assert json.loads((tmp_path / "schema.json").read_text()) == big


def test_turn_usage_includes_subagent_cache_reads_missing_from_result_usage() -> None:
    total = {"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": 900}
    snapshot = {"kind": "snapshot", "total": {"usage": total}}
    event = json.loads(_result_event(cache_read=400, _meta={"codebuddy.ai/turnUsage": snapshot}))

    usage, observed, complete = usage_from_events([event])

    assert observed and complete
    assert usage["uncached_input_tokens"] == 100
    assert _provider()._estimate_cost(usage) == pytest.approx((100 * 1.0 + 900 * 0.1 + 50 * 2.0) / 1_000_000)


def test_usage_bills_cached_reads_once_and_dedupes_stages() -> None:
    events = [
        json.loads(_stage_event("model:m1", input_tokens=600, output_tokens=30)),
        json.loads(_stage_event("model:m2", input_tokens=400, output_tokens=20, cache_read=400)),
        json.loads(_result_event()),
    ]
    usage, observed, complete = usage_from_events(events)
    assert (observed, complete) == (True, True)
    assert usage["uncached_input_tokens"] == 600
    assert _provider()._estimate_cost(usage) == pytest.approx((600 * 1.0 + 400 * 0.1 + 50 * 2.0) / 1_000_000)

    # Without the terminal result event, repeated stage ids count once.
    partial, observed, complete = usage_from_events(
        [
            json.loads(_stage_event("model:m1", input_tokens=100, output_tokens=10)),
            json.loads(_stage_event("model:m1", input_tokens=600, output_tokens=30)),
        ]
    )
    assert (observed, complete) == (True, False)
    assert partial["input_tokens"] == 600
    assert usage_from_events([])[1] is False


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("429 Too Many Requests", ProviderRateLimitError),
        ("502 Bad Gateway", ProviderTransientError),
        ("402 The free trial quota for the service has been exhausted", ProviderPermanentError),
        ("model refused", ProviderPermanentError),
    ],
)
def test_error_results_are_classified(message: str, expected: type[Exception]) -> None:
    events = [{"type": "result", "is_error": True, "result": message}]
    with pytest.raises(expected):
        CodeBuddyExtractProvider._raise_for_status(1, events, "")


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
        pipeline_name="codebuddy_test",
        provider_name="codebuddy_extract",
        product_type=ProductType.EXTRACT,
        config=config,
    )


@pytest.mark.parametrize("write_output", [True, False])
def test_proxy_charge_survives_missing_output_and_disagreeing_cli(
    tmp_path: Path, agent_cli: Any, vendor_url: Any, write_output: bool
) -> None:
    from urllib.request import urlopen

    def vendor(handler: Any) -> None:
        handler.rfile.read(int(handler.headers["Content-Length"]))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(b'data: {"usage":{"prompt_tokens":1000,"completion_tokens":100}}\n\ndata: [DONE]\n\n')

    def cli(
        url: str, *, workdir: Path, env: dict[str, str], home_files: dict[str, str], lines: list[str], **job: Any
    ) -> tuple[int, str]:
        assert "test-key" not in json.dumps([env, home_files])
        with urlopen(url + "/v1/chat/completions", data=b'{"model":"hy4-flash","stream":true}', timeout=5) as reply:
            reply.read()
        lines.append(_result_event())
        if write_output:
            (workdir / "output.json").write_text('{"invoice_number":"A1"}', encoding="utf-8")
            (workdir / "citations.json").write_text(
                '[{"field_path":"invoice_number","page":1,"bbox":[0.1,0.1,0.2,0.05]}]', encoding="utf-8"
            )
        return 0, ""

    config = {
        **_BASE_CONFIG,
        **agent_cli(cli),
        "url": vendor_url(vendor) + "/v1/chat/completions",
        "evidence_mode": True,
    }
    provider = CodeBuddyExtractProvider("codebuddy_extract", config)
    request = _request(tmp_path).model_copy(update={"artifact_dir": str(tmp_path)})
    if write_output:
        raw = provider.run_inference(_spec(config), request).raw_output
        assert raw["data"] == {"invoice_number": "A1"}
        assert raw["field_citations"][0]["field_path"] == "invoice_number"
        assert raw["proxy"]["agreement"] is False and raw[RAW_COST_COMPLETE]
        assert raw[COST_USD] == pytest.approx(0.0012)
    else:
        with pytest.raises(ProviderPermanentError, match=r"output\.json") as info:
            provider.run_inference(_spec(config), request)
        assert info.value.debug_payload is not None
        assert info.value.debug_payload["cost_accounting"]["known_cost_usd"] == pytest.approx(0.0012)


@pytest.mark.parametrize("bad", [None, 2.5, False])
def test_invalid_terminal_counter_keeps_known_stage_usage(bad: object) -> None:
    usage, observed, complete = usage_from_events(
        [
            json.loads(_stage_event("model:m1", input_tokens=1000, output_tokens=100)),
            {"type": "result", "usage": {"input_tokens": 1000, "output_tokens": bad}},
        ]
    )
    assert observed and not complete
    assert usage["output_tokens"] == 100
