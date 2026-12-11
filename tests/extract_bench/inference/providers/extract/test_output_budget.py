"""Output budgets on the wire for long one-shot extractions."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("pypdf", reason="runners extra required")
pytest.importorskip("openai", reason="runners extra required")

from extract_bench.inference.pipelines import get_pipeline, list_pipelines
from extract_bench.inference.providers.extract.deepseek_oneshot_extract import DeepSeekOneshotExtractProvider
from extract_bench.inference.providers.extract.vllm_extract import VLLMExtractProvider


def completion() -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))],
        usage=None,
    )


def test_deepseek_one_shot_requests_full_non_thinking_output_window(tmp_path: Path) -> None:
    pipeline = get_pipeline("deepseek_v4_1_flash_extract_oneshot_structured_output_file")
    provider = DeepSeekOneshotExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    api = Mock(return_value=completion())
    provider._client.chat.completions.create = api
    image = tmp_path / "page.png"
    image.write_bytes(b"page")

    provider._call_api({}, image)

    assert api.call_args.kwargs["max_tokens"] == 393_216


@pytest.mark.parametrize("prompt_tokens", [900_000, 1_048_576])
def test_deepseek_refits_only_when_the_complete_prompt_leaves_room(tmp_path: Path, prompt_tokens: int) -> None:
    import httpx
    from openai import BadRequestError

    provider = DeepSeekOneshotExtractProvider("deepseek_oneshot_extract", {"api_key": "test"})
    limit = 1_048_576
    message = (
        f"This model's maximum context length is {limit} tokens. However, you requested "
        f"{prompt_tokens + 393_216} tokens ({prompt_tokens} in the messages, 393216 in the completion)."
    )
    error = BadRequestError(
        message, response=httpx.Response(400, request=httpx.Request("POST", "http://test")), body=None
    )
    api = Mock(side_effect=[error, completion()])
    provider._client.chat.completions.create = api
    image = tmp_path / "page.png"
    image.write_bytes(b"page")

    if prompt_tokens == limit:
        with pytest.raises(BadRequestError):
            provider._call_api({}, image)
        assert api.call_count == 1
    else:
        result = provider._call_api({}, image)
        first, retry = [call.kwargs for call in api.call_args_list]
        assert first["messages"] == retry["messages"]
        assert retry["max_tokens"] == result["_config"]["max_tokens"] == limit - prompt_tokens


@pytest.mark.parametrize(
    "pipeline_name",
    [name for name in list_pipelines() if get_pipeline(name).provider_name == "vllm_extract"],
)
def test_registered_vllm_pipeline_leaves_output_budget_to_server(pipeline_name: str) -> None:
    pipeline = get_pipeline(pipeline_name)
    provider = VLLMExtractProvider(pipeline.provider_name, {**pipeline.config, "server_url": "http://unused"})
    api = Mock(return_value=completion())
    provider._client.chat.completions.create = api

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    assert "max_tokens" not in api.call_args.kwargs
    assert api.call_count == 1


@pytest.mark.parametrize(("qualifier", "expected_budget"), [("", 1), ("at least ", None)])
def test_capped_retry_preserves_prompt_and_uses_last_available_token(
    qualifier: str,
    expected_budget: int | None,
) -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test", "max_tokens": 512})
    error = RuntimeError(f"maximum context length is 4096 tokens and your prompt contains {qualifier}4095 input tokens")
    api = Mock(side_effect=[error, completion()])
    provider._client.chat.completions.create = api

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    first, retry = [call.kwargs for call in api.call_args_list]
    assert first["max_tokens"] == 512
    assert retry.get("max_tokens") == expected_budget
    assert retry["messages"] == first["messages"]


def test_vllm_reduces_rejected_input_and_credits_first_short_completion() -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
    error = RuntimeError("maximum context length is 4096 tokens, prompt contains at least 4097 input tokens")
    response = completion()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = '{"a":"A",'
    api = Mock(side_effect=[error, response])
    provider._client.chat.completions.create = api
    schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}

    raw = provider._call_api_fitting_context(schema, ["Zm9v"] * 17)

    assert [len(call.kwargs["messages"][1]["content"][:-1]) for call in api.call_args_list] == [17, 12]
    assert raw["pages_truncated"] == 5
    assert raw["full_input_error"] == str(error)
    assert raw["data"] == {"a": "A"}
    assert raw["finish_reason"] == "length"


def test_deepinfra_counts_same_multimodal_prompt_when_overflow_omits_counts(tmp_path: Path) -> None:
    import json

    import httpx
    from openai import OpenAI

    from extract_bench.inference.providers.extract.glm_zai_extract import GLMDeepInfraExtractProvider

    requests = []

    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {"message": "Request exceeds context length"}})
        if request.url.path == "/v1/tokenize":
            return httpx.Response(200, json={"count": 300_000, "max_model_len": 1_048_576})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
            },
        )

    spec = get_pipeline("glm_5_3_flash_deepinfra_extract_oneshot_structured_output_file")
    provider = GLMDeepInfraExtractProvider(spec.provider_name, {**spec.config, "api_key": "test"})
    image = tmp_path / "page.png"
    image.write_bytes(b"page")
    with OpenAI(
        base_url="https://api.deepinfra.com/v1/openai",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(serve)),
    ) as client:
        provider._client = client
        result = provider._call_api({}, image)

    (first_path, first), (count_path, count), (retry_path, retry) = requests
    assert first_path == retry_path == "/v1/openai/chat/completions"
    assert count_path == "/v1/tokenize"
    assert count["add_generation_prompt"] is True
    assert first["messages"] == count["messages"] == retry["messages"]
    assert first["max_tokens"] == 1_048_576
    assert retry["max_tokens"] == result["_config"]["max_tokens"] == 748_576


@pytest.mark.parametrize("content", ['{"name":"A"}', '{"name":"A",'])
@pytest.mark.parametrize("adapter", ["vllm", "kimi"])
def test_length_stop_credits_original_response_without_a_retry(content: str, adapter: str) -> None:
    if adapter == "vllm":
        provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
        generate = provider._call_api_fitting_context
    else:
        from extract_bench.inference.providers.extract.kimi_extract import KimiExtractProvider

        provider = KimiExtractProvider("kimi_extract", {"api_key": "test"})
        generate = provider._call_api
    response = completion()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = content
    api = Mock(return_value=response)
    provider._client.chat.completions.create = api
    raw = generate({}, ["a"])
    assert raw["data"] == {"name": "A"}
    assert raw["finish_reason"] == "length"
    assert raw["content"] == content
    assert api.call_count == 1
