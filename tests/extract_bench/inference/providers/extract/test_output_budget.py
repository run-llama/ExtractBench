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


def test_vllm_full_input_overflow_surfaces_without_grading_a_subset() -> None:
    provider = VLLMExtractProvider("vllm_extract", {"server_url": "http://unused", "model": "test"})
    error = RuntimeError("maximum context length is 4096 tokens, prompt contains at least 4097 input tokens")
    api = Mock(side_effect=[error, completion()])
    provider._client.chat.completions.create = api
    schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}

    with pytest.raises(RuntimeError, match="4097 input tokens"):
        provider._call_api_fitting_context(schema, ["Zm9v"] * 17)

    assert api.call_count == 1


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
def test_length_stop_scores_recoverable_values_only_in_partial_mode(content: str, adapter: str) -> None:
    from extract_bench.inference.providers.base import ProviderPermanentError

    for partial in (False, True):
        if adapter == "vllm":
            provider = VLLMExtractProvider(
                "vllm_extract", {"server_url": "http://unused", "model": "test", "partial_credit": partial}
            )
            generate = provider._call_api_fitting_context
        else:
            from extract_bench.inference.providers.extract.kimi_extract import KimiExtractProvider

            provider = KimiExtractProvider("kimi_extract", {"api_key": "test", "partial_credit": partial})
            generate = provider._call_api
        response = completion()
        response.choices[0].finish_reason = "length"
        response.choices[0].message.content = content
        api = Mock(return_value=response)
        provider._client.chat.completions.create = api
        if partial:
            raw = generate({}, ["a"])
            assert raw["data"] == {"name": "A"}
            assert raw["strict_failure"] == "output token limit"
            assert raw["content"] == content
        else:
            with pytest.raises(ProviderPermanentError, match="output token limit"):
                generate({}, ["a"])
        assert api.call_count == 1


def test_paired_cli_reuses_complete_predictions_and_separates_partial_credit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from collections import Counter

    from extract_bench.inference.cli import InferenceCLI
    from extract_bench.inference.providers.extract import vllm_extract

    pipeline = "internvl3_5_14b_vllm_extract_oneshot_structured_output_file"
    cases = tmp_path / "cases"
    cases.mkdir()
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    for name in ["complete", "cut", "oversize", "unavailable"]:
        (cases / f"{name}.pdf").write_text(name, encoding="utf-8")
        (cases / f"{name}.test.json").write_text(json.dumps({"data_schema": schema, "expected_output": {"name": "A"}}))
    monkeypatch.setenv("INTERNVL35_14B_SERVER_URL", "http://unused")
    monkeypatch.setattr(
        VLLMExtractProvider,
        "_render_page_images",
        lambda self, p: [p.read_text(encoding="utf-8")] * 20,
    )
    counts = Counter()

    def generate(**kwargs):
        images = kwargs["messages"][1]["content"][:-1]
        name = images[0]["image_url"]["url"].split(",")[-1]
        counts[name] += 1
        if name == "unavailable":
            raise ValueError("unsupported request")
        if name == "oversize" and len(images) == 20:
            raise ValueError("maximum context length exceeded")
        response = completion()
        response.choices[0].message.content = '{"name":"A"}'
        if name == "cut":
            response.choices[0].finish_reason = "length"
            response.choices[0].message.content = '{"name":"A",'
        return response

    client = Mock()
    client.chat.completions.create.side_effect = generate
    monkeypatch.setattr(vllm_extract, "OpenAI", lambda **kwargs: client)
    out = tmp_path / "comparison"
    assert (
        InferenceCLI().run(
            pipeline,
            input_dir=cases,
            output_dir=out,
            partial_credit=True,
            max_concurrent=1,
            no_rich=True,
            force_exit_on_completion=False,
        )
        == 0
    )
    assert counts == {"complete": 1, "cut": 1, "oversize": 2, "unavailable": 1}
    strict, partial = (out / view / pipeline for view in ("strict", "partial"))
    assert {p.name for p in strict.rglob("*.result.json")} == {"complete.result.json"}
    assert {p.name for p in partial.rglob("*.result.json")} == {
        "complete.result.json",
        "cut.result.json",
        "oversize.result.json",
    }
    assert (
        next(strict.rglob("complete.result.json")).read_bytes()
        == next(partial.rglob("complete.result.json")).read_bytes()
    )
    assert {Path(e["example_id"]).name for e in json.loads((strict / "_errors.json").read_text())} == {
        "oversize",
        "cut",
        "unavailable",
    }
    assert json.loads(next(partial.rglob("cut.result.json")).read_text())["output"]["extracted_data"] == {"name": "A"}
