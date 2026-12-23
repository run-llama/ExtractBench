"""Exercise streamed JSON through the real SDK transport and provider parser."""

import base64
import gzip
import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="runners extra required")
pytest.importorskip("openai", reason="runners extra required")

import httpx2 as httpx
from openai import APITimeoutError, OpenAI
from pypdf import PdfReader, PdfWriter

from extract_bench.inference.limits import ExecutionBudget, execution_budget
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract import chat_extract
from extract_bench.inference.providers.extract.deepseek_oneshot_extract import DeepSeekPDFExtractProvider
from extract_bench.inference.providers.extract.glm_zai_extract import GLMZaiExtractProvider
from extract_bench.inference.providers.extract.kimi_extract import KimiMoonshotExtractProvider
from extract_bench.inference.providers.extract.vllm_extract import VLLMExtractProvider
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.extract_output import ExtractOutput
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def _event(choice: dict[str, Any] | None, usage: dict[str, Any] | None = None) -> bytes:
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
    ("model", "answer", "finish", "expected_cost"),
    [
        ("glm-5.3-flash", '{"amount":17, "missing":', "length", 0.00014),
        ("glm-5.4", "not JSON", "stop", 0.00127),
        ("glm-5.4", '{"amount":17,', None, None),
    ],
)
def test_glm_preserves_stream_before_repair_and_across_attempts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: str,
    answer: str,
    finish: str | None,
    expected_cost: float | None,
) -> None:
    from extract_bench.inference.cost_contract import COST_ACCOUNTING, KNOWN_COST_USD

    monkeypatch.setenv("GLM_ZAI_API_KEY", "fixture-zai-key")
    name = model.replace("-", "_").replace(".", "_")
    pipeline = get_pipeline(f"{name}_extract_oneshot_structured_output_file")
    document = tmp_path / "doc.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(document)
    request = InferenceRequest(
        example_id="medium/doc",
        source_file_path=str(document),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object"},
        artifact_dir=str(tmp_path / "traces"),
    )
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 500}}
    attempts = iter([(answer, finish), ('{"amount":42}', "stop")])

    def handle(req: httpx.Request) -> httpx.Response:
        assert req.url == "https://api.z.ai/api/paas/v4/chat/completions"
        body = json.loads(req.content)
        assert body["model"] == model and body["stream"] is True
        assert body["response_format"]["type"] == "json_object"
        assert "stream_options" not in body
        if model == "glm-5.4":
            assert body["reasoning_effort"] == "max" and body["temperature"] == 1
        else:
            assert "reasoning_effort" not in body
        url = body["messages"][1]["content"][0]["file_url"]["url"]
        assert base64.b64decode(url.split(",")[1]) == document.read_bytes()
        content, reason = next(attempts)
        first = _event({"index": 0, "delta": {"reasoning_content": "steps"}, "finish_reason": None})
        last = _event({"index": 0, "delta": {"content": content}, "finish_reason": reason}, usage if reason else None)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=first + last)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=client, **kwargs))
        provider = create_provider(pipeline)
        if answer == "not JSON":
            with pytest.raises(ProviderPermanentError, match="non-JSON") as exc:
                provider.run_inference(pipeline, request)
            assert exc.value.debug_payload is not None
            assert exc.value.debug_payload[COST_ACCOUNTING][KNOWN_COST_USD] == pytest.approx(expected_cost)
        else:
            raw = provider.run_inference(pipeline, request).raw_output
            assert raw["data"] == {"amount": 17}
            if expected_cost is None:
                assert raw["cost_usd"] is None
            else:
                assert raw["cost_usd"] == pytest.approx(expected_cost)
        retry = provider.run_inference(pipeline, request).raw_output
        assert retry["data"] == {"amount": 42}
        assert retry["_config"]["pricing_basis"] == f"{name}_zai_list"

    paths = list((tmp_path / "traces" / "model_responses").glob("*.response.json"))
    assert len(paths) == 2
    answers = {}
    for path in paths:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        assert artifact["example_id"] == request.example_id
        response = artifact["response"]
        choice = response["choices"][0]
        message = choice["message"]
        answers[message["content"]] = choice["finish_reason"]
        assert message["reasoning_content"] == "steps"
        wire = path.with_suffix(".wire.jsonl.gz")
        assert (wire.stat().st_mode | path.stat().st_mode) & 0o077 == 0
        first, last = [json.loads(line) for line in gzip.decompress(wire.read_bytes()).splitlines()]
        assert first["request_id"] == last["request_id"] == path.name.split(".")[0]
        assert first["body"]["choices"][0]["delta"]["reasoning_content"] == "steps"
        assert last["body"]["choices"][0]["delta"]["content"] == message["content"]
        assert response["usage"] == last["body"]["usage"]
    assert answers == {answer: finish or "stream_interrupted", '{"amount":42}': "stop"}


@pytest.mark.parametrize("terminal_usage", [True, False])
def test_glm_deadline_retains_trace_identity_and_received_bill_without_accepting_late_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    terminal_usage: bool,
) -> None:
    from extract_bench.inference.cost_contract import COST_COMPLETE, TOTAL_COST_USD
    from extract_bench.inference.runner import InferenceRunner

    monkeypatch.setenv("GLM_ZAI_API_KEY", "fixture-key")
    pipeline = get_pipeline("glm_5_4_extract_oneshot_structured_output_file")
    image = tmp_path / "doc.png"
    image.write_bytes(b"image")
    request = InferenceRequest(
        example_id="medium/doc",
        product_type=ProductType.EXTRACT,
        source_file_path=str(image),
        schema_override={"type": "object"},
    )

    class Body(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield _event({"index": 0, "delta": {"content": '{"amount":42}'}, "finish_reason": None})
            execution_budget().cancel()
            if terminal_usage:
                yield _event(None, {"prompt_tokens": 12000, "completion_tokens": 9000, "total_tokens": 21000})
            else:
                yield _event({"index": 0, "delta": {"content": " "}, "finish_reason": None})
            pytest.fail("stream consumed another chunk after the deadline")

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body())

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=client, **kwargs))
        runner = InferenceRunner(create_provider(pipeline), pipeline, tmp_path, use_rich=False)
        try:
            with pytest.raises(ProviderPermanentError, match="deadline exceeded"):
                runner._run_provider_inference(request)
        finally:
            runner.shutdown()

    (wire,) = (tmp_path / "traces" / "model_responses").glob("*.wire.jsonl.gz")
    first, last = [json.loads(line) for line in gzip.decompress(wire.read_bytes()).splitlines()]
    assert first["example_id"] == request.example_id
    assert first["request_id"] == last["request_id"]
    bill = json.loads((tmp_path / "medium/doc.cost.json").read_bytes())
    assert bill[COST_COMPLETE] is terminal_usage
    if terminal_usage:
        assert bill[TOTAL_COST_USD] == pytest.approx(0.0564)
    else:
        assert bill[TOTAL_COST_USD] is None


def test_moonshot_uses_its_own_key_and_full_completion_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOONSHOT_API_KEY", "moonshot-only")

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.moonshot.ai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer moonshot-only"
        body = json.loads(request.content)
        assert body["max_completion_tokens"] == 1_048_576
        assert "max_tokens" not in body
        assert "temperature" not in body
        event = _event({"index": 0, "delta": {"content": '{"amount":42}'}, "finish_reason": "stop"})
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 500}}
        stream = event + _event(None, usage) + b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=stream)

    pipeline = get_pipeline("kimi_k3_moonshot_extract_oneshot_structured_output_file")
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=client, **kwargs))
        provider = create_provider(pipeline)
        assert isinstance(provider, chat_extract.ChatExtractProvider)
        result = provider._call_api({}, ["cGFnZQ=="])
    assert result["cost_usd"] == pytest.approx(0.00315)
    assert result["_config"]["max_tokens"] == 1_048_576


@pytest.mark.parametrize(
    ("provider_class", "usage_on_finish"),
    [
        (KimiMoonshotExtractProvider, False),
        (DeepSeekPDFExtractProvider, True),
        (GLMZaiExtractProvider, True),
    ],
)
def test_streamed_length_stop_keeps_json_values_reasoning_and_terminal_usage(
    provider_class: type[KimiMoonshotExtractProvider | DeepSeekPDFExtractProvider | GLMZaiExtractProvider],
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


@pytest.mark.parametrize(
    ("variant", "expected_cost", "finish_reason"),
    [
        ("flash", 0.000535, "stop"),
        ("nano", 0.0002675, "model_length"),
        pytest.param("flash", 0.000535, "error", id="server-error-after-parseable-json"),
    ],
)
def test_mistral_pipeline_streams_original_pdf_and_prices_cached_usage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    variant: str,
    expected_cost: float,
    finish_reason: str,
) -> None:
    pdf_path = tmp_path / "invoice.pdf"
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(width=612, height=792)
    writer.write(pdf_path)

    requests: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.mistral.ai/v1/chat/completions"
        assert request.headers["Accept"] == "text/event-stream"
        assert request.headers["Authorization"] == "Bearer test-key"
        requests.append(json.loads(request.content))
        usage = {
            "prompt_tokens": 2000,
            "prompt_tokens_details": {"cached_tokens": 1000},
            "completion_tokens": 500,
            "total_tokens": 2500,
        }
        thinking = {"type": "thinking", "thinking": [{"type": "text", "text": "Read totals."}]}
        answer = {"type": "text", "text": '{"amount":'}
        body = (
            _event({"index": 0, "delta": {"content": [thinking]}, "finish_reason": None})
            + _event({"index": 0, "delta": {"content": [answer]}, "finish_reason": None})
            + _event({"index": 0, "delta": {"content": "12}"}, "finish_reason": finish_reason}, usage)
            + b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=http_client, **kwargs))
        pipeline = get_pipeline(f"mistral_5_{variant}_extract_oneshot_structured_output_file")
        provider = create_provider(pipeline)
        raw = provider.run_inference(
            pipeline,
            InferenceRequest(
                example_id="invoice",
                source_file_path=str(pdf_path),
                product_type=ProductType.EXTRACT,
                schema_override={
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                    "required": ["amount"],
                },
            ),
        )

    (request,) = requests
    assert request["stream"] is True
    assert "stream_options" not in request
    assert "max_tokens" not in request
    assert "temperature" not in request
    user_blocks = request["messages"][1]["content"]
    assert sorted(block["type"] for block in user_blocks) == ["document_url", "text"]
    (document,) = (block["document_url"] for block in user_blocks if block["type"] == "document_url")
    media_type, encoded_pdf = document.split(",", 1)
    assert media_type == "data:application/pdf;base64"
    assert base64.b64decode(encoded_pdf, validate=True) == pdf_path.read_bytes()
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"]["required"] == ["amount"]
    output = provider.normalize(raw).output
    assert isinstance(output, ExtractOutput)
    assert output.extracted_data == {"amount": 12}
    assert raw.raw_output["cost_usd"] == pytest.approx(expected_cost)
    assert raw.raw_output["cost_per_page_usd"] == pytest.approx(expected_cost / 2)
    assert raw.raw_output["reasoning_content"] == "Read totals."
    assert raw.raw_output["truncated"] is (finish_reason != "stop")


@pytest.mark.parametrize(
    ("pipeline_name", "key"),
    [
        ("mistral_5_flash_extract_oneshot_structured_output_file", "MISTRAL_API_KEY"),
        ("deepseek_v4_1_flash_native_pdf_extract_oneshot_structured_output_file", "DEEPSEEK_API_KEY"),
    ],
)
def test_size_rejection_retries_with_the_full_compressed_pdf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline_name: str,
    key: str,
) -> None:
    pikepdf = pytest.importorskip("pikepdf", reason="PDF preparation dependencies required")
    pdf_path = tmp_path / "oversized.pdf"
    with pikepdf.Pdf.new() as pdf:
        for _ in range(3):
            page = pdf.add_blank_page()
            page.Contents = pikepdf.Stream(pdf, b"q Q\n" * 4000)
        pdf.save(pdf_path, compress_streams=False)
    attempts: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files":
            # The file is the last part of the multipart upload.
            body = request.content[request.content.index(b"%PDF-") :]
            attempts.append(body.rsplit(b"\r\n--", 1)[0])
        else:
            blocks = json.loads(request.content)["messages"][1]["content"]
            (document,) = (block["document_url"] for block in blocks if block["type"] == "document_url")
            attempts.append(base64.b64decode(document.split(",", 1)[1], validate=True))
        return httpx.Response(413, json={"message": "Document too large"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
        monkeypatch.setenv(key, "test-key")
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=http_client, **kwargs))
        pipeline = get_pipeline(pipeline_name)
        provider = create_provider(pipeline)
        with pytest.raises(ProviderPermanentError, match="Document too large"):
            provider.run_inference(
                pipeline,
                InferenceRequest(
                    example_id="oversized",
                    source_file_path=str(pdf_path),
                    product_type=ProductType.EXTRACT,
                    schema_override={"type": "object", "properties": {"amount": {"type": "number"}}},
                ),
            )
    original, repacked = attempts
    assert original == pdf_path.read_bytes()
    assert len(repacked) < len(original)
    assert len(PdfReader(BytesIO(repacked)).pages) == 3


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

    provider = KimiMoonshotExtractProvider("test", {"api_key": "test"})
    provider._client.close()
    with OpenAI(
        base_url="https://mock.invalid/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        provider._client = client
        with pytest.raises(APITimeoutError) as error:
            provider._call_api({}, ["cGFnZQ=="])
        assert isinstance(error.value.__cause__, httpx.ReadTimeout)
        assert chat_extract.is_transient(error.value)


def test_malformed_event_after_answer_delta_preserves_partial_json() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        content = _event({"index": 0, "delta": {"content": '{"first":"complete",'}, "finish_reason": None})
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=content + b"data: {bad event}\n\n"
        )

    provider = KimiMoonshotExtractProvider("test", {"api_key": "test"})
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


@pytest.mark.parametrize("outcome", ["success", "invalid", "missing_usage", "rejected", "slow_delete", "empty_delete"])
def test_deepseek_native_pdf_reuses_paid_upload_and_counts_parse_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outcome: str,
) -> None:
    pdf = tmp_path / "report.pdf"
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(width=72, height=72)
    writer.write(pdf)
    calls: list[str] = []

    budget = ExecutionBudget()
    now = datetime(2026, 1, 1)

    class Clock:
        @staticmethod
        def now() -> datetime:
            return now

    monkeypatch.setattr(chat_extract, "datetime", Clock)

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal now
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/files":
            assert request.content.index(b"rich_layout_recognition") < request.content.index(pdf.read_bytes())
            return httpx.Response(
                200, json={"id": "file-api-test", "object": "file", "purpose": "rich_layout_recognition"}
            )
        if request.method == "DELETE":
            if outcome == "slow_delete":
                now += timedelta(seconds=2)
                budget.cancel()
            if outcome in ("empty_delete", "invalid"):
                return httpx.Response(204, headers={"Content-Type": "application/json"})
            return httpx.Response(200, json={"id": "file-api-test", "deleted": True, "object": "file"})
        body = json.loads(request.content)
        assert body["messages"][1]["content"][0] == {"type": "file", "file_id": "file-api-test"}
        assert body["thinking"] == {"type": "enabled"}
        if len(calls) == 2:
            assert body["max_tokens"] == 393_216
            error = (
                "maximum context length is 400000 tokens. However, you requested 403216 tokens "
                "(10000 in the messages, 393216 in the completion)"
            )
            return httpx.Response(400, json={"error": {"message": error}})
        assert body["max_tokens"] == 390000
        if outcome == "rejected":
            return httpx.Response(413, json={"error": {"message": "chat payload rejected"}})
        usage = (
            None
            if outcome == "missing_usage"
            else {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        )
        now += timedelta(seconds=1799)
        answer = "invalid" if outcome == "invalid" else '{"amount":42}'
        event = _event({"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}, usage)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=event + b"data: [DONE]\n\n")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    pipeline = get_pipeline("deepseek_v4_1_flash_native_pdf_extract_oneshot_structured_output_file")
    request = InferenceRequest.model_validate(
        {
            "example_id": "report",
            "source_file_path": str(pdf),
            "product_type": ProductType.EXTRACT,
            "schema_override": {"type": "object", "properties": {"amount": {"type": "integer"}}},
        }
    )
    with budget.activate(), httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(chat_extract, "OpenAI", lambda **kwargs: OpenAI(http_client=client, **kwargs))
        provider = create_provider(pipeline)
        if outcome in ("invalid", "rejected"):
            with pytest.raises(ProviderPermanentError) as failure:
                provider.run_inference(pipeline, request)
            assert failure.value.debug_payload is not None
            cost = failure.value.debug_payload["cost_accounting"]
            assert cost["known_cost_usd"] == pytest.approx(0.00135 if outcome == "invalid" else 0.00045)
            assert cost["complete"] is (outcome == "invalid")
        else:
            result = provider.run_inference(pipeline, request)
            if outcome == "slow_delete":
                assert result.latency_in_ms == 1_799_000
                assert budget.inference_completed and not budget.cancelled.is_set()
            raw = result.raw_output
            assert raw["data"] == {"amount": 42}
            assert raw["parse_cost_usd"] == pytest.approx(0.00045)
            assert raw["cost_usd"] == pytest.approx(0.00045 if outcome == "missing_usage" else 0.00135)
            assert raw["_cost_complete"] is (outcome != "missing_usage")
    assert calls == ["POST /files", "POST /chat/completions", "POST /chat/completions", "DELETE /files/file-api-test"]


@pytest.mark.parametrize("provider_class", [KimiMoonshotExtractProvider, VLLMExtractProvider])
def test_page_image_route_keeps_jpeg_media_type(
    tmp_path: Path,
    provider_class: type[chat_extract.ChatExtractProvider],
    chat_stream: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    image = tmp_path / "input.jpg"
    image.write_bytes(b"\xff\xd8\xff\xd9")
    provider = provider_class("test", {"server_url": "http://unused", "api_key": "fixture", "model": "kimi-k3"})
    answer = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))], usage=None
    )
    api = Mock(return_value=chat_stream(answer))
    monkeypatch.setattr(provider._client.chat.completions, "create", api)
    pipeline = get_pipeline("kimi_k3_moonshot_extract_oneshot_structured_output_file")
    request = InferenceRequest.model_validate(
        {
            "example_id": "image",
            "source_file_path": str(image),
            "product_type": ProductType.EXTRACT,
            "schema_override": {"type": "object"},
        }
    )
    provider.run_inference(pipeline, request)
    url = api.call_args.kwargs["messages"][1]["content"][0]["image_url"]["url"]
    assert url == "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
