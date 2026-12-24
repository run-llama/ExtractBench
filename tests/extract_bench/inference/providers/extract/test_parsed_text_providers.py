"""Successful two-stage extraction should retain page markers and both charges."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("anthropic", reason="anthropic-claude or runners extra required")
pytest.importorskip("pypdf", reason="anthropic-claude or runners extra required")

from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider
from extract_bench.inference.providers.parse import llamaparse
from extract_bench.schemas.extract_output import ExtractOutput
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def test_parsed_text_provider_sends_numbered_pages_and_preserves_both_stage_costs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"document fixture")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "offline")
    payload = {
        "job": {"id": "job", "project_id": "project", "status": "COMPLETED"},
        "items": {
            "pages": [
                {
                    "page_number": 1,
                    "page_width": 600,
                    "page_height": 800,
                    "success": True,
                    "items": [{"type": "text", "md": "# Invoice", "value": "Invoice"}],
                },
                {"page_number": 2, "page_width": 600, "page_height": 800, "success": True, "items": []},
            ],
        },
        "text": {"pages": [{"page_number": 1, "text": "Invoice"}, {"page_number": 2, "text": "Total: 42"}]},
        "cost_usd": 0.025,
    }
    monkeypatch.setattr(llamaparse.LlamaParseProvider, "_parse_pdf", Mock(return_value=payload))
    complete = Mock(
        return_value=SimpleNamespace(
            stop_reason="end_turn",
            parsed_output={"total": 42},
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        ),
    )
    pipeline = get_pipeline("anthropic_haiku_4_5_extract_twostage_parse_agentic_structured_output_text")
    config = {**pipeline.config, "api_key": "offline", "input_price_per_1m": 1.0, "output_price_per_1m": 2.0}
    provider = AnthropicDirectExtractProvider(pipeline.provider_name, config)
    monkeypatch.setattr(provider._client.messages, "create", complete)
    request = InferenceRequest(
        example_id="invoice",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"total": {"type": "number"}}},
    )

    raw = provider.run_inference(pipeline, request)

    complete.assert_called_once()
    call = complete.call_args.kwargs
    prompt = call["messages"][0]["content"][0]["text"]
    assert "<!-- Page 1 -->\n\n# Invoice\n\n<!-- Page 2 -->\n\nTotal: 42" in prompt
    assert "total" in call["output_config"]["format"]["schema"]["properties"]
    output = provider.normalize(raw).output
    assert isinstance(output, ExtractOutput)
    assert output.extracted_data == {"total": 42}
    assert raw.raw_output["num_pages"] == 2
    assert raw.raw_output["parse_cost_usd"] == pytest.approx(0.025)
    assert raw.raw_output["extract_cost_usd"] == pytest.approx(0.0014)
    assert raw.raw_output["cost_usd"] == pytest.approx(0.0264)
