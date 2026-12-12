import json
from pathlib import Path

import httpx
import pytest

from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.schemas.pipeline_io import InferenceRequest


@pytest.mark.parametrize(
    ("pipeline_name", "first_content", "finish_reason", "recovered"),
    [
        (
            "glm_5_3_flash_extract_oneshot_structured_output_file",
            '{"amount": 17, "description":',
            "length",
            {"amount": 17},
        ),
        (
            "glm_5_4_extract_oneshot_structured_output_file",
            "not JSON",
            "stop",
            None,
        ),
    ],
)
def test_glm_saves_reasoning_before_validation_and_preserves_retries(
    tmp_path: Path,
    pipeline_name: str,
    first_content: str,
    finish_reason: str,
    recovered: dict[str, int] | None,
) -> None:
    openai = pytest.importorskip("openai")
    from extract_bench.inference.providers.extract.glm_zai_extract import GLMZaiExtractProvider

    pipeline = get_pipeline(pipeline_name)
    replies = [
        {
            "id": f"glm-{index}",
            "model": pipeline.config["model"],
            "object": "chat.completion",
            "created": 123,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
        for index, (content, reason, reasoning) in enumerate(
            [(first_content, finish_reason, "First attempt reasoning"), ('{"amount": 42}', "stop", "Retry reasoning")]
        )
    ]
    responses = iter(replies)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    document = tmp_path / "invoice.png"
    document.write_bytes(b"mock image")
    trace_root = tmp_path / "traces"
    request = InferenceRequest(
        example_id="medium/invoice",
        source_file_path=str(document),
        product_type="extract",
        schema_override={"type": "object"},
        artifact_dir=str(trace_root),
    )
    provider = GLMZaiExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "fixture-key"})
    provider._client.close()
    with openai.OpenAI(
        api_key="fixture-key",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        provider._client = client
        if recovered is None:
            with pytest.raises(ProviderPermanentError, match="returned non-JSON"):
                provider.run_inference(pipeline, request)
        else:
            first_result = provider.run_inference(pipeline, request)
            assert first_result.raw_output["data"] == recovered
            assert first_result.raw_output["finish_reason"] == "length"
        result = provider.run_inference(pipeline, request)

    assert result.raw_output["data"] == {"amount": 42}
    artifacts = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (trace_root / "model_responses").glob("*.response.json")
    ]
    assert sorted(artifacts, key=lambda row: row["response"]["id"]) == [
        {"example_id": request.example_id, "response": reply} for reply in replies
    ]
