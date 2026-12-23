"""Output budgets on the wire for long one-shot extractions."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("pypdf", reason="runners extra required")
pytest.importorskip("openai", reason="runners extra required")

from extract_bench.inference.pipelines import get_pipeline, list_pipelines
from extract_bench.inference.providers.extract.deepseek_oneshot_extract import DeepSeekOneshotExtractProvider
from extract_bench.inference.providers.extract.kimi_extract import KimiMoonshotExtractProvider
from extract_bench.inference.providers.extract.vllm_extract import VLLMExtractProvider
from extract_bench.schemas.product import ProductType


def completion() -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))],
        usage=None,
    )


def test_deepseek_one_shot_requests_full_non_thinking_output_window(
    tmp_path: Path,
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = get_pipeline("deepseek_v4_1_flash_extract_oneshot_structured_output_file")
    provider = DeepSeekOneshotExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    api = Mock(return_value=chat_stream(completion()))
    monkeypatch.setattr(provider._client.chat.completions, "create", api)
    image = tmp_path / "page.png"
    image.write_bytes(b"page")

    provider._call_api({}, image)

    assert api.call_args.kwargs["max_tokens"] == 393_216
    assert api.call_args.kwargs["extra_body"]["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("prompt_tokens", [900_000, 1_048_576])
def test_deepseek_refits_only_when_the_complete_prompt_leaves_room(
    tmp_path: Path,
    prompt_tokens: int,
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    api = Mock(side_effect=[error, chat_stream(completion())])
    monkeypatch.setattr(provider._client.chat.completions, "create", api)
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
def test_registered_vllm_pipeline_leaves_output_budget_to_server(
    pipeline_name: str,
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = get_pipeline(pipeline_name)
    provider = VLLMExtractProvider(pipeline.provider_name, {**pipeline.config, "server_url": "http://unused"})
    api = Mock(return_value=chat_stream(completion()))
    monkeypatch.setattr(provider._client.chat.completions, "create", api)

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    assert "max_tokens" not in api.call_args.kwargs
    assert api.call_count == 1


@pytest.mark.parametrize(("qualifier", "expected_budget"), [("", 1), ("at least ", None)])
def test_capped_retry_preserves_prompt_and_uses_last_available_token(
    qualifier: str,
    expected_budget: int | None,
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test", "max_tokens": 512})
    error = RuntimeError(f"maximum context length is 4096 tokens and your prompt contains {qualifier}4095 input tokens")
    api = Mock(side_effect=[error, chat_stream(completion())])
    monkeypatch.setattr(provider._client.chat.completions, "create", api)

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    first, retry = [call.kwargs for call in api.call_args_list]
    assert first["max_tokens"] == 512
    assert retry.get("max_tokens") == expected_budget
    assert retry["messages"] == first["messages"]


def test_vllm_reduces_rejected_input_and_credits_first_short_completion(
    chat_stream: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
    error = RuntimeError("maximum context length is 4096 tokens, prompt contains at least 4097 input tokens")
    response = completion()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = '{"a":"A",'
    api = Mock(side_effect=[error, chat_stream(response)])
    monkeypatch.setattr(provider._client.chat.completions, "create", api)
    schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}

    raw = provider._call_api_fitting_context(schema, ["Zm9v"] * 17)

    assert [len(call.kwargs["messages"][1]["content"][:-1]) for call in api.call_args_list] == [17, 12]
    assert raw["pages_truncated"] == 5
    assert raw["full_input_error"] == str(error)
    assert raw["data"] == {"a": "A"}
    assert raw["finish_reason"] == "length"


@pytest.mark.parametrize("content", ['{"name":"A"}', '{"name":"A",'])
@pytest.mark.parametrize("adapter", ["vllm", "kimi"])
def test_length_stop_credits_original_response_without_a_retry(
    content: str,
    adapter: str,
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider: VLLMExtractProvider | KimiMoonshotExtractProvider
    if adapter == "vllm":
        provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
    else:
        provider = KimiMoonshotExtractProvider("kimi_moonshot_extract", {"api_key": "test"})
    response = completion()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = content
    api = Mock(return_value=chat_stream(response))
    monkeypatch.setattr(provider._client.chat.completions, "create", api)
    raw = provider._call_api_fitting_context({}, ["a"])
    assert raw["data"] == {"name": "A"}
    assert raw["finish_reason"] == "length"
    assert raw["content"] == content
    assert api.call_count == 1


def test_hosted_pdf_retries_page_limit_then_stops_on_first_partial_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")

    import base64
    import io

    from pypdf import PdfReader, PdfWriter

    from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider
    from extract_bench.schemas.pipeline_io import InferenceRequest

    source = tmp_path / "pages.pdf"
    writer = PdfWriter()
    for width in (110, 120, 130):
        writer.add_blank_page(width, 200)
    writer.write(source)
    original = source.read_bytes()
    provider = AnthropicDirectExtractProvider("anthropic_extract", {"api_key": "test"})
    response = SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text='{"a":1,')])
    api = Mock(side_effect=[RuntimeError("At most 2 pages are allowed"), response])
    monkeypatch.setattr(provider._client.beta.messages, "create", api)
    raw = provider.run_inference(
        get_pipeline("anthropic_haiku_4_5_extract_oneshot_structured_output_file"),
        InferenceRequest(
            example_id="doc",
            product_type=ProductType.EXTRACT,
            source_file_path=str(source),
            schema_override={"type": "object", "properties": {"a": {"type": "integer"}}},
        ),
    ).raw_output
    widths = []
    for call in api.call_args_list:
        payload = call.kwargs["messages"][0]["content"][0]["source"]["data"]
        widths.append([page.mediabox.width for page in PdfReader(io.BytesIO(base64.b64decode(payload))).pages])
    assert widths == [[110, 120, 130], [110, 120]]
    assert source.read_bytes() == original
    assert raw["data"] == {"a": 1}
    assert raw["pages_truncated"] == 1
    assert raw["num_pages"] == 3


@pytest.mark.parametrize("family, input_price, output_price", [("opus", 4, 20), ("sonnet", 2, 10)])
@pytest.mark.parametrize("interrupted", [False, True])
def test_claude_stream_preserves_answer_and_only_bills_confirmed_usage(
    tmp_path: Path,
    family: str,
    input_price: int,
    output_price: int,
    interrupted: bool,
) -> None:
    import base64
    import json

    import httpx

    anthropic = pytest.importorskip("anthropic")
    from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider

    pipeline = get_pipeline(f"anthropic_{family}_5_6_extract_oneshot_structured_output_file")
    provider = AnthropicDirectExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == f"claude-{family}-5-6"
        assert body["stream"] and body["max_tokens"] == 128_000
        assert "temperature" not in body
        assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert body["output_config"]["format"]["type"] == "json_schema"
        document = body["messages"][0]["content"][0]
        assert document["type"] == "document"
        assert base64.b64decode(document["source"]["data"]) == pdf.read_bytes()

        message = {
            "type": "message",
            "id": "msg_test",
            "role": "assistant",
            "model": body["model"],
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 1000, "output_tokens": 1},
        }
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": message},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "summary"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": '{"a":1,'}},
        ]
        if not interrupted:
            events.extend(
                [
                    {"type": "content_block_stop", "index": 1},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
                        "usage": {"output_tokens": 128_000},
                    },
                    {"type": "message_stop"},
                ]
            )
        sse = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})

    with anthropic.Anthropic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        provider._client = client
        raw = provider._call_api({"type": "object"}, source_path=pdf)

    assert raw["data"] == {"a": 1}
    assert raw["reasoning_content"] == "summary"
    assert raw["finish_reason"] == ("stream_interrupted" if interrupted else "max_tokens")
    assert raw["_cost_complete"] is not interrupted
    output_tokens = 0 if interrupted else 128_000
    assert raw["cost_usd"] == pytest.approx((1000 * input_price + output_tokens * output_price) / 1_000_000)


@pytest.mark.parametrize(
    "scenario", ["overload", "billed_overload", "empty_block_eof", "read_timeout", "invalid_request", "thinking_only"]
)
def test_claude_retries_only_transient_interruptions_before_output_and_retains_input_bill(
    tmp_path: Path,
    scenario: str,
) -> None:
    import json

    import httpx

    anthropic = pytest.importorskip("anthropic")
    from extract_bench.inference.cost_contract import COMPLETE, COST_ACCOUNTING, KNOWN_COST_USD
    from extract_bench.inference.providers.base import ProviderPermanentError, ProviderTransientError
    from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider
    from extract_bench.schemas.pipeline_io import InferenceRequest

    pipeline = get_pipeline("anthropic_opus_5_6_extract_oneshot_structured_output_file")
    provider = AnthropicDirectExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    provider._client.close()
    image = tmp_path / "page.png"
    image.write_bytes(b"image")
    request = InferenceRequest(
        example_id="doc",
        product_type=ProductType.EXTRACT,
        source_file_path=str(image),
        schema_override={"type": "object"},
    )

    def event(kind: str, **fields: Any) -> bytes:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n".encode()

    class Body(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            if scenario != "overload":
                yield event(
                    "message_start",
                    message={
                        "type": "message",
                        "id": "msg_1",
                        "model": "claude-opus-5-6",
                        "role": "assistant",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 30_000, "output_tokens": 1},
                    },
                )
            if scenario in ("empty_block_eof", "read_timeout"):
                yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
                if scenario == "read_timeout":
                    raise httpx.ReadTimeout("lost connection")
                return
            if scenario == "thinking_only":
                yield event(
                    "content_block_start", index=0, content_block={"type": "thinking", "thinking": "", "signature": ""}
                )
                yield event("content_block_delta", index=0, delta={"type": "thinking_delta", "thinking": "summary"})
            error_type = "invalid_request_error" if scenario == "invalid_request" else "overloaded_error"
            yield event("error", error={"type": error_type, "message": "stream failed"})

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body())

    expected = ProviderPermanentError if scenario in ("invalid_request", "thinking_only") else ProviderTransientError
    with anthropic.Anthropic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        provider._client = client
        with pytest.raises(expected) as error:
            provider.run_inference(pipeline, request)
    if scenario != "overload":
        assert error.value.debug_payload is not None
        bill = error.value.debug_payload[COST_ACCOUNTING]
        assert bill[KNOWN_COST_USD] == pytest.approx(0.12)
        assert bill[COMPLETE] is False


def test_text_rejection_reuses_parse_and_remaining_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")

    from extract_bench.inference.limits import ExecutionBudget
    from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider
    from extract_bench.inference.providers.extract.parsed_text_source import ParsedDocumentText, render_paged_markdown
    from extract_bench.schemas.pipeline_io import InferenceRequest

    pipeline = get_pipeline("anthropic_haiku_4_5_extract_twostage_parse_agentic_structured_output_text")
    provider = AnthropicDirectExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    source = tmp_path / "doc.pdf"
    source.touch()
    text = render_paged_markdown([(1, "alpha"), (2, "beta")])
    parse = Mock(return_value=ParsedDocumentText(text, 2, 0.5))
    assert provider._parse_text_source is not None
    monkeypatch.setattr(provider._parse_text_source, "parse", parse)
    response = SimpleNamespace(stop_reason="end_turn", parsed_output={"a": "A"}, usage=None)
    api = Mock(side_effect=[RuntimeError("Input token count exceeds the maximum"), response])
    monkeypatch.setattr(provider._client.messages, "create", api)
    with ExecutionBudget(30).activate():
        raw = provider.run_inference(
            pipeline,
            InferenceRequest(
                example_id="doc",
                product_type=ProductType.EXTRACT,
                source_file_path=str(source),
                schema_override={"type": "object"},
            ),
        ).raw_output
    assert parse.call_count == 1
    first, second = [call.kwargs for call in api.call_args_list]
    assert text == first["messages"][0]["content"][0]["text"]
    remaining = second["messages"][0]["content"][0]["text"]
    assert "alpha" in remaining and "beta" not in remaining
    assert 0 < second["timeout"].read <= first["timeout"].read <= 30
    assert raw["pages_truncated"] == 1
    assert raw["parsed_text"] == text


@pytest.mark.parametrize("status", [400, 429, 503])
def test_sdk_does_not_retry_or_shrink_on_non_size_errors(tmp_path: Path, status: int) -> None:
    import httpx

    from extract_bench.inference.providers.base import ProviderPermanentError, ProviderTransientError
    from extract_bench.schemas.pipeline_io import InferenceRequest

    pipeline = get_pipeline("deepseek_v4_1_flash_extract_oneshot_structured_output_file")
    provider = DeepSeekOneshotExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    source = tmp_path / "doc.png"
    source.write_bytes(b"page")
    message = "invalid schema at property 503" if status == 400 else "temporary context window service error"

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": message}})

    handler = Mock(side_effect=serve)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider._client = provider._client.with_options(http_client=client)
        with pytest.raises(ProviderPermanentError if status == 400 else ProviderTransientError):
            provider.run_inference(
                pipeline,
                InferenceRequest(
                    example_id="doc",
                    product_type=ProductType.EXTRACT,
                    source_file_path=str(source),
                    schema_override={"type": "object"},
                ),
            )
    assert handler.call_count == 1


@pytest.mark.parametrize(
    ("message", "expected_pages"),
    [
        ("Prompt exceeds max length", 75),
        ("image tokens exceed the request limit: got 1331520, max is 1048576", 75),
        ("Failed to buffer the request body: length limit exceeded", 75),
        ("Failed to download file. File urls cannot be larger than 32MB.", 75),
        ("Too many images were provided, we currently limit the number of images per conversation to 60", 60),
    ],
)
def test_hosted_size_rejections_shrink_inputs_and_respect_exact_image_caps(message: str, expected_pages: int) -> None:
    import httpx
    from openai import BadRequestError

    from extract_bench.inference.providers.extract.input_fitting import fit_input

    error = BadRequestError(
        message,
        response=httpx.Response(400, request=httpx.Request("POST", "http://test")),
        body=None,
    )
    send = Mock(side_effect=[error, {"data": {"amount": 12}}])
    pages = [str(i) for i in range(100)]
    raw = fit_input({}, pages, send)
    first, second = send.call_args_list
    assert first.args[1] == pages
    assert second.args[1] == pages[:expected_pages]
    assert raw["pages_sent"] == expected_pages
