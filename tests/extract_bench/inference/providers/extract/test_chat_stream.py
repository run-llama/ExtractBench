"""Exercise streamed JSON through the real SDK transport and provider parser."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

pytest.importorskip("pypdf", reason="runners extra required")
pytest.importorskip("openai", reason="runners extra required")

from openai import APIConnectionError, OpenAI

from extract_bench.inference.providers.extract.deepseek_oneshot_extract import DeepSeekOneshotExtractProvider
from extract_bench.inference.providers.extract.glm_zai_extract import GLMDeepInfraExtractProvider, GLMZaiExtractProvider
from extract_bench.inference.providers.extract.kimi_extract import KimiExtractProvider
from extract_bench.inference.providers.extract.vllm_extract import VLLMExtractProvider


def _event(choice: dict[str, Any] | None, usage: dict[str, int] | None = None) -> bytes:
    chunk = {
        "id": "mock-response",
        "created": 1,
        "model": "mock-model",
        "object": "chat.completion.chunk",
        "choices": [choice] if choice is not None else [],
        "usage": usage,
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


@pytest.mark.parametrize(
    ("provider_class", "usage_on_finish"),
    [
        (KimiExtractProvider, False),
        (DeepSeekOneshotExtractProvider, True),
        (GLMZaiExtractProvider, True),
        (GLMDeepInfraExtractProvider, False),
    ],
)
def test_streamed_length_stop_keeps_json_values_reasoning_and_terminal_usage(
    provider_class: type[KimiExtractProvider | DeepSeekOneshotExtractProvider | GLMZaiExtractProvider],
    usage_on_finish: bool,
) -> None:
    requests: list[dict[str, Any]] = []
    usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        first = _event({"index": 0, "delta": {"reasoning_content": "reason"}, "finish_reason": None})
        final = _event(
            {"index": 0, "delta": {"content": '{"first":"complete",'}, "finish_reason": "length"},
            usage if usage_on_finish else None,
        )
        body = first + final
        if not usage_on_finish:
            body += _event(None, usage)
        body += b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    provider = provider_class("test", {"api_key": "test", "input_price_per_1m": 1, "output_price_per_1m": 1})
    provider._client.close()
    with OpenAI(
        base_url="https://mock.invalid/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        provider._client = client
        result = provider._call_api({}, ["cGFnZQ=="])

    (request,) = requests
    assert request["stream"] is True
    if provider_class is GLMZaiExtractProvider:
        assert "stream_options" not in request
    else:
        assert request["stream_options"]["include_usage"] is True
    assert result["data"] == {"first": "complete"}
    assert result["finish_reason"] == "length"
    assert result["reasoning_content"] == "reason"
    assert result["usage"]["total_tokens"] == 18
    assert result["cost_usd"] == pytest.approx(18 / 1_000_000)


class _InterruptedBody(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield _event({"index": 0, "delta": {"reasoning": "vLLM reasoning"}, "finish_reason": None})
        yield _event({"index": 0, "delta": {"content": '{"first":"complete",'}, "finish_reason": None})
        raise httpx.ReadTimeout("stream stalled after output")


def test_interrupted_stream_preserves_partial_output_without_retry_or_imputing_zero_cost() -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_InterruptedBody())

    provider = VLLMExtractProvider(
        "vllm_extract", {"server_url": "http://unused", "model": "mock-model", "input_price_per_1m": 1}
    )
    provider._client.close()
    with OpenAI(
        base_url="https://mock.invalid/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        provider._client = client
        result = provider._call_api_fitting_context({}, ["cGFnZQ=="])

    assert len(requests) == 1
    assert result["data"] == {"first": "complete"}
    assert result["truncated"] is True
    assert result["finish_reason"] == "stream_interrupted"
    assert result["stream_error"] == "stream stalled after output"
    assert result["reasoning_content"] == "vLLM reasoning"
    assert result["cost_usd"] is None


class _TimedOutBeforeOutput(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield _event({"index": 0, "delta": {"role": "assistant"}, "finish_reason": None})
        raise httpx.ReadTimeout("timed out before the first generated token")


def test_stream_timeout_before_generation_preserves_retryable_connection_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_TimedOutBeforeOutput())

    provider = KimiExtractProvider("test", {"api_key": "test"})
    provider._client.close()
    with OpenAI(
        base_url="https://mock.invalid/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        provider._client = client
        with pytest.raises(APIConnectionError, match="timed out before the first generated token"):
            provider._call_api({}, ["cGFnZQ=="])


def test_malformed_event_after_answer_delta_preserves_partial_json() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        content = _event({"index": 0, "delta": {"content": '{"first":"complete",'}, "finish_reason": None})
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=content + b"data: {bad event}\n\n"
        )

    provider = KimiExtractProvider("test", {"api_key": "test"})
    provider._client.close()
    with OpenAI(
        base_url="https://mock.invalid/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        provider._client = client
        result = provider._call_api({}, ["cGFnZQ=="])

    assert result["data"] == {"first": "complete"}
    assert result["finish_reason"] == "stream_interrupted"
    assert result["stream_error"] is not None
