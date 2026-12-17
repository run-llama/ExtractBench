from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.cost_contract import (
    COST_ACCOUNTING,
    KNOWN_COST_USD,
    USAGE,
)
from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract import claude_code_extract
from extract_bench.inference.providers.extract.claude_code_extract import ClaudeCodeExtractProvider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def _large_schema() -> dict[str, Any]:
    fields = {f"field_{i:04d}": {"type": "string", "description": "x" * 100} for i in range(1500)}
    return {"type": "object", "properties": fields}


@pytest.mark.parametrize(("config", "expected"), [({}, True), ({"bare": False}, False)])
def test_bare_by_default_unless_explicitly_disabled(config: dict[str, bool], expected: bool, tmp_path: Path) -> None:
    provider = ClaudeCodeExtractProvider("claude_code_extract", config)
    command = provider._build_cmd("extract", tmp_path / "mcp.json")
    assert {"WebSearch", "WebFetch"} <= set(command[command.index("--disallowedTools") + 1].split())
    assert ("--bare" in command) is expected
    assert provider._config_snapshot()["bare"] is expected


def test_small_schema_stays_inline(tmp_path: Path) -> None:
    provider = ClaudeCodeExtractProvider("claude_code_extract")
    schema = provider._prepare_schema({"type": "object", "properties": {"invoice_number": {"type": "string"}}})
    prompt, delivery = provider._stage_prompt(schema, "input.pdf", tmp_path)
    assert delivery == "inline"
    assert prompt == provider._build_prompt(schema, "input.pdf")
    assert json.dumps(schema, indent=2) in prompt
    assert not (tmp_path / "schema.json").exists()


def test_oversized_schema_moves_to_file(tmp_path: Path) -> None:
    provider = ClaudeCodeExtractProvider("claude_code_extract", {"evidence_mode": True})
    schema = provider._prepare_schema(_large_schema())
    assert len(provider._build_prompt(schema, "input.pdf").encode()) > claude_code_extract._MAX_INLINE_PROMPT_BYTES

    prompt, delivery = provider._stage_prompt(schema, "input.pdf", tmp_path)
    assert delivery == "file"
    assert json.loads((tmp_path / "schema.json").read_text()) == schema
    assert "`./schema.json`" in prompt
    assert "field_0000" not in prompt
    assert len(prompt.encode()) < claude_code_extract._MAX_INLINE_PROMPT_BYTES
    # The rest of the ask, evidence rule included, is unchanged.
    assert prompt.endswith(provider._build_prompt(schema, "input.pdf").split("```\n\n", 1)[1])


@pytest.mark.parametrize("terminal_error", [False, True])
def test_claude_retains_known_terminal_cost_when_output_cannot_be_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal_error: bool, agent_cli: Any, vendor_url: Any
) -> None:
    from urllib.request import urlopen

    def endpoint(request: Any) -> None:
        request.rfile.read(int(request.headers["Content-Length"]))
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.end_headers()
        for event in [
            {"type": "message_start", "message": {"model": "claude-opus-4-8", "usage": {"input_tokens": 1000}}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 100}},
            {"type": "message_stop"},
        ]:
            request.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    def fake_run(url: str, *, lines: list[str], **job: Any) -> tuple[int, str]:
        with urlopen(url + "/v1/messages", data=b'{"model":"claude-opus-4-8","stream":true}', timeout=5) as reply:
            reply.read()
        lines.append(
            json.dumps(
                {
                    "type": "result",
                    "subtype": "error_during_execution" if terminal_error else "success",
                    "is_error": terminal_error,
                    "total_cost_usd": 1.25,
                    "usage": {"input_tokens": 1_000},
                }
            )
        )
        return int(terminal_error), ""

    from extract_bench.inference.agents import runtime

    proxy = runtime.stream_proxy
    endpoint_url = vendor_url(endpoint) + "/v1/messages"
    monkeypatch.setattr(claude_code_extract, "stream_proxy", lambda url, *args: proxy(endpoint_url, *args))
    config = {**agent_cli(fake_run), "api_key": "fixture"}
    monkeypatch.setattr(claude_code_extract, "page_count", lambda _: 1)
    source = tmp_path / "source.pdf"
    source.write_bytes(b"test input")
    pipeline = PipelineSpec(pipeline_name="test", provider_name="claude_code_extract", product_type=ProductType.EXTRACT)
    request = InferenceRequest(
        example_id="test",
        artifact_dir=str(tmp_path),
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"invoice_number": {"type": "string"}}},
    )
    events = []
    with (
        bind_provider_event_sink(lambda name, payload: events.append((name, payload))),
        pytest.raises(ProviderPermanentError, match="error_during_execution|output.json") as excinfo,
    ):
        ClaudeCodeExtractProvider("claude_code_extract", config).run_inference(pipeline, request)

    assert events[-1][1][KNOWN_COST_USD] == pytest.approx(0.0075)
    audit = excinfo.value.debug_payload[COST_ACCOUNTING]
    assert audit[KNOWN_COST_USD] == pytest.approx(0.0075)
    assert audit[USAGE]["proxy"]["cli_usd"] == 1.25


def test_haiku_interruption_keeps_the_latest_tiered_subtotal(tmp_path: Path) -> None:
    from extract_bench.inference.agents.chat import Gateway, message_usage
    from extract_bench.inference.agents.ledger import journal_bill

    provider = ClaudeCodeExtractProvider("claude_code_extract", {"model": "claude-haiku-5-5", "api_key": "test"})
    config = provider._inference_proxy().config
    journal = tmp_path / "calls"
    with Gateway(("127.0.0.1", 0), {**config, "remaining_s": 60}) as gateway, journal.open("wb") as output:
        gateway.journal = output
        gateway.record("a", "start")
        for generated in (1, 100):
            usage = {
                "input_tokens": 1,
                "cache_read_input_tokens": 90000,
                "cache_creation_input_tokens": 10000,
                "cache_creation": {"ephemeral_5m_input_tokens": 3000, "ephemeral_1h_input_tokens": 7000},
                "output_tokens": generated,
            }
            gateway.record("a", "progress", **message_usage(usage))
    audit = journal_bill(journal, None, complete=False)
    expected = 0.5 + 90000 * 0.05 + 3000 * 0.625 + 7000 + 100 * 2.5
    assert audit["observed_usd"] == pytest.approx(expected / 1e6)
    assert not audit["complete"]
