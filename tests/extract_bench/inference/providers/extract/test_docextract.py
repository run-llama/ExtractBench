import base64
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from extract_bench.inference.providers.extract.docextract import SERVER_REVISION
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult

NAME = "docextract_qwen3_8_27b_fp8"
ENDPOINT = "DOCEXTRACT_SERVER_URL"


def request_for(tmp_path: Path) -> InferenceRequest:
    doc = tmp_path / "source.pdf"
    doc.write_bytes(b"%PDF-1.7")
    return InferenceRequest(
        example_id="test",
        product_type="extract",
        source_file_path=str(doc),
        schema_override={"type": "object", "properties": {"sku": {"type": "string", "default": None}}},
        config_override={"unexpected": "never forward"},
    )


def test_transport_and_saved_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENDPOINT, "http://127.0.0.1:8765/")
    pipeline = get_pipeline(NAME)
    provider = create_provider(pipeline)
    req = request_for(tmp_path)
    box = [0.1, 0.2, 0.3, 0.4]
    response = Mock()
    response.json.return_value = {
        "revision": SERVER_REVISION,
        "data": {"sku": "001"},
        "citations": [{"page": 2, "field_path": "sku", "bbox": box}],
    }
    with patch("requests.post", return_value=response) as post:
        raw = provider.run_inference(pipeline, req)
    assert post.call_count == 1
    assert post.call_args.args == ("http://127.0.0.1:8765/extract",)
    assert post.call_args.kwargs["json"] == {
        "schema": req.schema_override,
        "pdf": base64.b64encode(b"%PDF-1.7").decode(),
    }
    assert 0 < post.call_args.kwargs["timeout"] <= 10800
    Path(req.source_file_path).unlink()
    result = provider.normalize(RawInferenceResult.model_validate_json(raw.model_dump_json()))
    assert result.latency_in_ms == raw.latency_in_ms
    assert result.output.extracted_data == {"sku": "001"}
    (citation,) = result.output.field_citations
    assert (citation.field_path, citation.page, citation.bbox) == ("sku", 2, box)


def test_no_fallback_or_hidden_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = get_pipeline(NAME)
    provider = create_provider(pipeline)
    req = request_for(tmp_path)
    monkeypatch.delenv(ENDPOINT, raising=False)
    with pytest.raises(ProviderConfigError):
        provider.run_inference(pipeline, req)
    monkeypatch.setenv(ENDPOINT, "http://127.0.0.1")
    with pytest.raises(ProviderPermanentError):
        provider.run_inference(pipeline, req.model_copy(update={"schema_override": None}))
    with patch("requests.post", side_effect=requests.Timeout) as post, pytest.raises(ProviderPermanentError):
        provider.run_inference(pipeline, req)
    assert post.call_count == 1
    assert provider.retries_transient_errors is False
    with patch("requests.post") as post, pytest.raises(ProviderConfigError):
        post.return_value.json.return_value = {"revision": "wrong"}
        provider.run_inference(pipeline, req)
