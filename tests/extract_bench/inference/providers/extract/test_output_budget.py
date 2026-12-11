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


def test_lower_bound_retry_reinstates_explicit_cap_after_shortening_input() -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test", "max_tokens": 512})
    api = Mock(
        side_effect=[
            RuntimeError("maximum context length is 4096 tokens, prompt contains at least 3585 input tokens"),
            RuntimeError("maximum context length is 4096 tokens, prompt contains at least 4097 input tokens"),
            completion(),
        ]
    )
    provider._client.chat.completions.create = api

    result = provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    assert [call.kwargs.get("max_tokens") for call in api.call_args_list] == [512, None, 512]
    assert result["pages_sent"] < 17
