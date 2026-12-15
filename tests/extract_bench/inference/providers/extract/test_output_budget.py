"""Output budgets on the wire for long one-shot extractions."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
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


def test_deepseek_one_shot_requests_full_non_thinking_output_window(tmp_path: Path, chat_stream: Any) -> None:
    pipeline = get_pipeline("deepseek_v4_1_flash_extract_oneshot_structured_output_file")
    provider = DeepSeekOneshotExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    api = Mock(return_value=chat_stream(completion()))
    provider._client.chat.completions.create = api
    image = tmp_path / "page.png"
    image.write_bytes(b"page")

    provider._call_api({}, image)

    assert api.call_args.kwargs["max_tokens"] == 393_216


@pytest.mark.parametrize("prompt_tokens", [900_000, 1_048_576])
def test_deepseek_refits_only_when_the_complete_prompt_leaves_room(
    tmp_path: Path, prompt_tokens: int, chat_stream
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
def test_registered_vllm_pipeline_leaves_output_budget_to_server(pipeline_name: str, chat_stream: Any) -> None:
    pipeline = get_pipeline(pipeline_name)
    provider = VLLMExtractProvider(pipeline.provider_name, {**pipeline.config, "server_url": "http://unused"})
    api = Mock(return_value=chat_stream(completion()))
    provider._client.chat.completions.create = api

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    assert "max_tokens" not in api.call_args.kwargs
    assert api.call_count == 1


@pytest.mark.parametrize(("qualifier", "expected_budget"), [("", 1), ("at least ", None)])
def test_capped_retry_preserves_prompt_and_uses_last_available_token(
    qualifier: str,
    expected_budget: int | None,
    chat_stream: Any,
) -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test", "max_tokens": 512})
    error = RuntimeError(f"maximum context length is 4096 tokens and your prompt contains {qualifier}4095 input tokens")
    api = Mock(side_effect=[error, chat_stream(completion())])
    provider._client.chat.completions.create = api

    provider._call_api_fitting_context({}, ["Zm9v"] * 17)

    first, retry = [call.kwargs for call in api.call_args_list]
    assert first["max_tokens"] == 512
    assert retry.get("max_tokens") == expected_budget
    assert retry["messages"] == first["messages"]


def test_vllm_reduces_rejected_input_and_credits_first_short_completion(chat_stream) -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
    error = RuntimeError("maximum context length is 4096 tokens, prompt contains at least 4097 input tokens")
    response = completion()
    response.choices[0].finish_reason = "length"
    response.choices[0].message.content = '{"a":"A",'
    api = Mock(side_effect=[error, chat_stream(response)])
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
            headers={"Content-Type": "text/event-stream"},
            text='data: {"id":"mock","choices":[{"index":0,"delta":{"content":"{}"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n",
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
def test_length_stop_credits_original_response_without_a_retry(content: str, adapter: str, chat_stream: Any) -> None:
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
    api = Mock(return_value=chat_stream(response))
    provider._client.chat.completions.create = api
    raw = generate({}, ["a"])
    assert raw["data"] == {"name": "A"}
    assert raw["finish_reason"] == "length"
    assert raw["content"] == content
    assert api.call_count == 1


def test_hosted_pdf_retries_page_limit_then_stops_on_first_partial_answer(tmp_path: Path) -> None:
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
    provider._client.beta.messages.create = api
    raw = provider.run_inference(
        get_pipeline("anthropic_haiku_4_5_extract_oneshot_structured_output_file"),
        InferenceRequest(
            example_id="doc",
            product_type="extract",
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


def test_text_rejection_reuses_parse_and_remaining_deadline(tmp_path: Path, chat_stream: Any) -> None:
    from extract_bench.inference.limits import ExecutionBudget
    from extract_bench.inference.providers.extract.deepseek_extract import DeepSeekExtractProvider
    from extract_bench.inference.providers.extract.parsed_text_source import ParsedDocumentText, render_paged_markdown
    from extract_bench.schemas.pipeline_io import InferenceRequest

    provider = DeepSeekExtractProvider("deepseek_extract", {"api_key": "test"})
    source = tmp_path / "doc.pdf"
    source.touch()
    text = render_paged_markdown([(1, "alpha"), (2, "beta")])
    parse = Mock(return_value=ParsedDocumentText(text, 2, 0.5))
    provider._parse_text_source.parse = parse
    api = Mock(side_effect=[RuntimeError("Input token count exceeds the maximum"), chat_stream(completion())])
    provider._client.chat.completions.create = api
    with ExecutionBudget(30).activate():
        raw = provider.run_inference(
            get_pipeline("deepseek_v4_pro_extract_twostage_parse_agentic_structured_output_text"),
            InferenceRequest(
                example_id="doc",
                product_type="extract",
                source_file_path=str(source),
                schema_override={"type": "object"},
            ),
        ).raw_output
    assert parse.call_count == 1
    first, second = [call.kwargs for call in api.call_args_list]
    assert text in first["messages"][1]["content"]
    assert "alpha" in second["messages"][1]["content"] and "beta" not in second["messages"][1]["content"]
    assert 0 < second["timeout"] <= first["timeout"] <= 30
    assert raw["pages_truncated"] == 1
    assert raw["parsed_text"] == text


@pytest.mark.parametrize("status", [400, 429, 503])
def test_sdk_does_not_retry_or_shrink_on_non_size_errors(tmp_path: Path, status: int) -> None:
    import httpx

    from extract_bench.inference.providers.base import ProviderPermanentError, ProviderTransientError
    from extract_bench.inference.providers.extract.deepseek_extract import DeepSeekExtractProvider
    from extract_bench.inference.providers.extract.parsed_text_source import ParsedDocumentText
    from extract_bench.schemas.pipeline_io import InferenceRequest

    provider = DeepSeekExtractProvider("deepseek_extract", {"api_key": "test"})
    source = tmp_path / "doc.pdf"
    source.touch()
    provider._parse_text_source.parse = Mock(return_value=ParsedDocumentText("first part and more", 1, 0.1))
    message = "invalid schema at property 503" if status == 400 else "temporary context window service error"

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": message}})

    handler = Mock(side_effect=serve)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider._client = provider._client.with_options(http_client=client)
        with pytest.raises(ProviderPermanentError if status == 400 else ProviderTransientError):
            provider.run_inference(
                get_pipeline("deepseek_v4_pro_extract_twostage_parse_agentic_structured_output_text"),
                InferenceRequest(
                    example_id="doc",
                    product_type="extract",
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
