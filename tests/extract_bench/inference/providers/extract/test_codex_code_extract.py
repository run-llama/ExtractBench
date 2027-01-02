from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from extract_bench.inference.agents.meter import Meter
from extract_bench.utils.model_prices import codex_plan

pytest.importorskip("pypdf", reason="dev and runners extras required; run: uv sync --extra dev --extra runners")

from extract_bench.inference.cost_contract import (
    COST_USD,
    RAW_COST_COMPLETE,
    RAW_COST_USAGE_OBSERVED,
)
from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.providers.extract import codex_code_extract
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType

Provider = codex_code_extract.CodexCodeExtractProvider


def _pipeline() -> PipelineSpec:
    return PipelineSpec(
        pipeline_name="codex_code_extract_gpt_5_4_low",
        provider_name="codex_code_extract",
        product_type=ProductType.EXTRACT,
        config={"model": "gpt-5.4", "reasoning_effort": "low"},
    )


def _request(source_file_path: str, example_id: str = "example-1") -> InferenceRequest:
    return InferenceRequest(
        example_id=example_id,
        source_file_path=source_file_path,
        product_type=ProductType.EXTRACT,
        schema_override={
            "type": "object",
            "properties": {"invoice_number": {"type": "string"}},
        },
    )


def _turn_completed(**usage_overrides: int) -> str:
    usage = {
        "input_tokens": 1000,
        "cached_input_tokens": 100,
        "output_tokens": 20,
        "reasoning_output_tokens": 5,
        **usage_overrides,
    }
    return json.dumps({"type": "turn.completed", "usage": usage})


def _png(tmp_path: Path) -> Path:
    source = tmp_path / "invoice.png"
    source.write_bytes(b"fake-image")
    return source


def test_build_cmd_has_expected_flags(tmp_path: Path) -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.4", "reasoning_effort": "low"})
    cmd = provider._build_cmd(
        workdir=tmp_path,
        last_message_path=tmp_path / "last_message.txt",
    )

    assert cmd[0] == "codex"
    assert cmd[cmd.index("--ask-for-approval") + 1] == "never"
    assert cmd[cmd.index("--sandbox") + 1] == "danger-full-access"
    assert cmd[cmd.index("--cd") + 1] == str(tmp_path)
    assert 'web_search="disabled"' in cmd
    assert "--disable" in cmd
    assert "plugins" in cmd
    assert "exec" in cmd
    assert "--json" in cmd
    assert "--ephemeral" in cmd
    assert "--ignore-user-config" in cmd
    assert "--ignore-rules" in cmd
    assert cmd[cmd.index("--model") + 1] == "gpt-5.4"
    assert cmd[cmd.index("-c") + 1] == 'model_reasoning_effort="low"'
    assert "--output-schema" not in cmd
    assert cmd[cmd.index("--output-last-message") + 1] == str(tmp_path / "last_message.txt")
    assert cmd[-1] == "-"


def test_usage_from_events_sums_turns() -> None:
    lines = [
        json.dumps({"type": "thread.started", "thread_id": "t"}),
        _turn_completed(input_tokens=10, cached_input_tokens=2, output_tokens=3, reasoning_output_tokens=1),
        "not-json",
        _turn_completed(
            input_tokens=7,
            cached_input_tokens=1,
            cache_write_input_tokens=4,
            output_tokens=5,
            reasoning_output_tokens=2,
        ),
    ]

    assert codex_code_extract.codex_usage_accounting(Provider._json_events(lines))[0] == {
        "input_tokens": 17,
        "max_turn_input_tokens": 10,
        "cached_input_tokens": 3,
        "cache_write_input_tokens": 4,
        "output_tokens": 8,
        "reasoning_output_tokens": 3,
        "total_tokens": 25,
    }


def test_cache_write_tokens_bill_at_the_cache_write_rate() -> None:
    usage = {
        "input_tokens": 1_000_000,
        "cached_input_tokens": 600_000,
        "cache_write_input_tokens": 300_000,
        "output_tokens": 100_000,
    }

    # gpt-6-sol: 100K fresh x $2.00 + 300K writes x $2.50 + 600K cached x $0.20 + 100K out x $10.00.
    sol = Provider("codex_code_extract", {"model": "gpt-6-sol"})
    assert sol._estimate_cost_usd(usage) == pytest.approx(0.20 + 0.75 + 0.12 + 1.00)

    # A model with no cache-write row prices writes as plain uncached input, as before.
    gpt55 = Provider("codex_code_extract", {"model": "gpt-5.5"})
    assert gpt55._estimate_cost_usd(usage) == pytest.approx(
        gpt55._estimate_cost_usd({**usage, "cache_write_input_tokens": 0})
    )


def test_prepare_schema_preserves_required_fields_by_default() -> None:
    provider = Provider("codex_code_extract", {})
    schema = provider._prepare_schema(
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"type": ["integer", "null"]},
                        },
                    },
                }
            },
        }
    )

    assert "required" not in schema
    assert schema["additionalProperties"] is False
    assert "required" not in schema["properties"]["rows"]["items"]
    assert schema["properties"]["rows"]["items"]["additionalProperties"] is False


def test_estimate_cost_uses_cached_input_discount() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.4"})
    cost = provider._estimate_cost_usd(
        {
            "input_tokens": 1000,
            "cached_input_tokens": 100,
            "output_tokens": 20,
            "reasoning_output_tokens": 5,
            "total_tokens": 1020,
        }
    )

    expected = 900 / 1_000_000 * 2.50 + 100 / 1_000_000 * 0.25 + 20 / 1_000_000 * 15.00
    assert cost == pytest.approx(expected)


def test_estimate_cost_uses_gpt_5_5_rates() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.5"})
    cost = provider._estimate_cost_usd(
        {
            "input_tokens": 1000,
            "cached_input_tokens": 100,
            "output_tokens": 20,
            "reasoning_output_tokens": 5,
            "total_tokens": 1020,
        }
    )

    expected = 900 / 1_000_000 * 5.00 + 100 / 1_000_000 * 0.50 + 20 / 1_000_000 * 30.00
    assert cost == pytest.approx(expected)


def test_estimate_cost_uses_gpt_5_6_sol_rates() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.6-sol"})
    usage = {
        "input_tokens": 1000,
        "cached_input_tokens": 100,
        "output_tokens": 20,
        "reasoning_output_tokens": 5,
        "total_tokens": 1020,
    }

    cost = provider._estimate_cost_usd(usage)

    expected = 900 / 1_000_000 * 5.00 + 100 / 1_000_000 * 0.50 + 20 / 1_000_000 * 30.00
    assert cost == pytest.approx(expected)


def test_estimate_cost_applies_long_context_uplift() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.4"})
    usage = {
        "input_tokens": 300_000,
        "cached_input_tokens": 250_000,
        "output_tokens": 10_000,
        "reasoning_output_tokens": 1_000,
        "total_tokens": 310_000,
    }

    cost = provider._estimate_cost_usd(usage)

    expected = 50_000 / 1_000_000 * 5.00 + 250_000 / 1_000_000 * 0.50 + 10_000 / 1_000_000 * 22.50
    assert cost == pytest.approx(expected)


def test_every_registered_codex_pipeline_has_a_pricing_row() -> None:

    from extract_bench.inference.pipelines import get_pipeline, list_pipelines

    unpriced = []
    for name in list_pipelines():
        spec = get_pipeline(name)
        if spec.provider_name != "codex_code_extract":
            continue
        model = spec.config["model"]
        if codex_plan(spec.provider_name, model, spec.config).rates["input"] <= 0:
            unpriced.append(f"{name} (model={model})")

    assert not unpriced, "codex pipelines whose model has no pricing row (would report $0.00): " + ", ".join(unpriced)


def test_recompute_cost_reprices_a_saved_codex_run_from_recorded_usage() -> None:
    """An explicit rate override also applies when recomputing a saved CLI estimate."""
    provider = Provider(
        "codex_code_extract",
        {
            "model": "gpt-5.6-sol",
            "input_price_per_1m": 4.00,
            "cached_input_price_per_1m": 0.40,
            "output_price_per_1m": 20.00,
        },
    )
    usage = {
        "input_tokens": 20_000,
        "cached_input_tokens": 2_000,
        "output_tokens": 1_000,
        "reasoning_output_tokens": 100,
        "total_tokens": 21_000,
    }
    raw_output = {
        "data": {"invoice_number": "INV-001"},
        "usage": usage,
        "num_pages": 4,
        "cost_usd": (18_000 * 5.00 + 2_000 * 0.50 + 1_000 * 30.00) / 1_000_000,
        "cost_per_page_usd": 0.0,
    }

    repriced = provider.repriced_output(raw_output)

    expected = provider._estimate_cost_usd(usage)
    assert expected == pytest.approx((18_000 * 4.00 + 2_000 * 0.40 + 1_000 * 20.00) / 1_000_000)
    assert repriced["cost_usd"] == pytest.approx(expected)
    assert repriced["cost_per_page_usd"] == pytest.approx(expected / 4)
    pricing = repriced["pricing"]
    assert isinstance(pricing, dict)
    assert pricing["input_price_per_1m"] == 4.00
    assert raw_output["cost_per_page_usd"] == 0.0


def test_recompute_cost_leaves_codex_cost_alone_without_usage() -> None:
    """Re-pricing an artifact that predates usage accounting would zero a real cost."""
    provider = Provider("codex_code_extract", {"model": "gpt-5.6-sol"})
    raw_output = {"data": {}, "cost_usd": 1.23}
    assert provider.repriced_output(raw_output) == {"data": {}, "cost_usd": 1.23}


@pytest.mark.parametrize(("vendor", "metered"), [("deepseek", True), ("glm", True), ("glm", False)])
def test_translated_proxy_bills_upstream_once_even_when_codex_has_no_usage(
    agent_cli: Any,
    vendor: str,
    metered: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vendor_url: Any,
) -> None:
    import gzip
    from urllib.request import urlopen

    pytest.importorskip("openai")
    from extract_bench.inference.providers.extract.codex_deepseek_extract import (
        CodexDeepSeekExtractProvider,
        CodexGLMExtractProvider,
    )

    requests = []

    def upstream(handler: Any) -> None:
        body = json.loads(handler.rfile.read(int(handler.headers["content-length"])))
        requests.append(body)
        reply = {
            "model": "deepseek-flash" if vendor == "deepseek" else body["model"],
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 400, "completion_tokens": 100},
        }
        if not metered:
            del reply["usage"]
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps(reply).encode())

    provider_cls = CodexDeepSeekExtractProvider if vendor == "deepseek" else CodexGLMExtractProvider

    def run(url: str, *, cmd: list[str], workdir: Path, lines: list[str], **kwargs: Any) -> tuple[int, str]:
        assert any("model-gateway" in arg for arg in cmd)
        base = url + "/v1"
        with urlopen(base + "/models", timeout=5) as response:
            model = json.load(response)["models"][0]["slug"]
        data = json.dumps({"model": model, "input": "test", "stream": True}).encode()
        with urlopen(base + "/responses", data=data, timeout=5) as response:
            payload = response.read()
            assert b"response.completed" in payload and b"hello" in payload
        if not metered:
            from urllib.error import HTTPError

            with pytest.raises(HTTPError, match="409"):
                urlopen(base + "/responses", data=data, timeout=5)
        # Invalid CLI cache counters must leave both the prediction and proxy bill usable.
        lines.append(_turn_completed(input_tokens=20, cached_input_tokens=30))
        (workdir / "output.json").write_text("{}", encoding="utf-8")
        return 0, ""

    provider = provider_cls(
        f"codex_{vendor}_extract",
        {**agent_cli(run), "api_key": "fixture-key", "base_url": vendor_url(upstream), "thinking_type": "enabled"},
    )
    request = _request(str(_png(tmp_path))).model_copy(update={"artifact_dir": str(tmp_path)})
    raw = provider.run_inference(_pipeline(), request).raw_output
    raw = provider.repriced_output(raw)
    proxy = raw["proxy"]
    assert isinstance(proxy, dict)
    assert proxy["cli_usd"] is None and raw[RAW_COST_COMPLETE] is metered
    assert raw[RAW_COST_USAGE_OBSERVED] is metered and proxy["requests"] == 1
    if metered:
        assert raw[COST_USD] == pytest.approx(0.0003024 if vendor == "deepseek" else 0.001384)
    else:
        assert raw[COST_USD] is None
    assert requests[0]["messages"][0]["content"] == "test"
    assert ("thinking" in requests[0]) == (vendor == "deepseek")
    (path,) = tmp_path.glob("*.wire.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as trace:
        sent, received = map(json.loads, trace)
    assert sent["body"] == requests[0] and received["body"]["choices"][0]["message"]["content"] == "hello"
    (journal,) = tmp_path.glob("*.requests.jsonl")
    end = json.loads(journal.read_text(encoding="utf-8").splitlines()[-1])
    assert end["headers_ms"] <= end["first_output_ms"] <= end["elapsed_ms"]


def test_deepseek_alias_is_billed_but_unrelated_model_keeps_only_counters(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Any,
) -> None:
    from urllib.error import HTTPError
    from urllib.request import urlopen

    from extract_bench.inference.agents.ledger import journal_bill
    from extract_bench.inference.providers.extract.codex_deepseek_extract import CodexDeepSeekExtractProvider

    models = iter(("deepseek-flash", "deepseek-flash-other"))

    def upstream(request: Any) -> None:
        request.rfile.read(int(request.headers["content-length"]))
        request.send_response(200)
        request.end_headers()
        request.wfile.write(
            json.dumps(
                {
                    "model": next(models),
                    "choices": [{"message": {"content": "hello"}}],
                    "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 400, "completion_tokens": 100},
                }
            ).encode()
        )

    model = "deepseek-v4-flash"
    provider = CodexDeepSeekExtractProvider(
        "codex_deepseek_extract",
        {"api_key": "fixture", "base_url": vendor_url(upstream), "model": model},
    )
    journal = tmp_path / "calls"
    data = json.dumps({"model": model, "stream": True, "input": "test"}).encode()
    with local_proxy(provider._inference_proxy(), journal) as url:
        with urlopen(url + "/v1/responses", data=data, timeout=5) as response:
            assert b"response.completed" in response.read()
        with pytest.raises(HTTPError, match="502"):
            urlopen(url + "/v1/responses", data=data, timeout=5)
        with pytest.raises(HTTPError, match="409"):
            urlopen(url + "/v1/responses", data=data, timeout=5)
    audit = journal_bill(journal, None, complete=False)
    assert audit["observed_usd"] == pytest.approx(0.0003024)
    assert audit["unresolved"] == 1 and not audit["complete"]
    rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
    assert rows[-1]["reason"] == "unexpected_model"
    assert rows[-2]["response_model"] == "deepseek-flash-other"
    assert rows[-2]["tokens"] == {"input": 600, "cached": 400, "output": 100}
    replay = journal_bill(journal, None, complete=False, reprice=provider._plan)
    assert replay["observed_usd"] == pytest.approx(0.0006048) and not replay["complete"]


def test_codex_native_estimate_does_not_sum_short_turns_for_the_tier() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.4"})
    turn = _turn_completed(input_tokens=140000, cached_input_tokens=0, output_tokens=1000)
    usage, _, _ = provider._usage_accounting([turn, turn])
    assert provider._estimate_cost_usd(usage) == pytest.approx(0.73)


def test_deepinfra_glm_bills_cached_tokens_without_using_fireworks_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.inference.providers.extract.codex_deepseek_extract import CodexGLMExtractProvider

    monkeypatch.setenv("GLM_API_KEY", "fireworks")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "deepinfra")
    provider = CodexGLMExtractProvider("codex_glm_extract", {"model": "zai-org/GLM-5.3-Flash"})
    config = provider._inference_proxy().config
    assert config["url"] == "https://api.deepinfra.com/v1/openai/chat/completions"
    assert config["key"] == "deepinfra"
    bill = Meter(provider._plan).charge({"input": 1000, "cached": 500, "output": 200})
    assert bill["cost_usd"] == pytest.approx(0.000265)


def test_translated_call_can_wait_until_the_document_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from extract_bench.inference.agents import chat
    from extract_bench.inference.providers.extract.codex_deepseek_extract import CodexGLMExtractProvider

    provider = CodexGLMExtractProvider("codex_glm_extract", {"api_key": "fixture"})
    config = provider._inference_proxy().config
    with chat.Gateway(("127.0.0.1", 0), {**config, "remaining_s": 10800}) as gateway:
        monkeypatch.setattr(chat, "time", SimpleNamespace(monotonic=lambda: gateway.deadline - 900))
        conn = gateway.acquire()
        assert conn is not None and conn.timeout == 900
        conn.close()


def test_translated_charge_after_cli_exit_reaches_the_attempt_journal(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from urllib.request import urlopen

    from extract_bench.inference.agents.chat import Gateway

    pytest.importorskip("openai")
    from extract_bench.inference.providers.extract.codex_deepseek_extract import CodexDeepSeekExtractProvider

    entered, release = threading.Event(), threading.Event()

    def upstream(request: Any) -> None:
        request.rfile.read(int(request.headers["content-length"]))
        entered.set()
        assert release.wait(5)
        request.send_response(200)
        request.end_headers()
        request.wfile.write(
            b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1000,"completion_tokens":100}}'
        )

    shutdown = Gateway.shutdown

    def closing(gateway: Gateway) -> None:
        release.set()
        shutdown(gateway)

    monkeypatch.setattr(Gateway, "shutdown", closing)
    provider = CodexDeepSeekExtractProvider(
        "codex_deepseek_extract", {"api_key": "fixture", "base_url": vendor_url(upstream)}
    )
    events: list[Mapping[str, Any]] = []

    def call(url: str) -> None:
        body = json.dumps({"model": provider.DEFAULT_MODEL, "stream": True, "input": "test"}).encode()
        with urlopen(url + "/v1/responses", data=body, timeout=7) as response:
            response.read()

    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        bind_provider_event_sink(lambda name, payload: events.append(payload)),
    ):
        with local_proxy(provider._inference_proxy(), tmp_path / "attempt.requests.jsonl") as url:
            pending = pool.submit(call, url)
            assert entered.wait(4)
        pending.result()
    assert events[-1]["known_cost_usd"] == pytest.approx(0.00042)


@pytest.mark.parametrize(
    ("model", "factor"), [("gpt-6.1-sol", 1), ("gpt-6.2-sol", 1), ("gpt-6.2-astra", 4), ("gpt-6.3-astra", 4)]
)
def test_openai_per_request_tier_counts_all_cache_buckets_without_repricing_short_calls(
    tmp_path: Path, model: str, factor: int
) -> None:
    from extract_bench.inference.agents.chat import Gateway, response_usage
    from extract_bench.inference.agents.ledger import journal_bill

    provider = Provider("codex_code_extract", {"model": model, "api_key": "test"})
    config = provider._inference_proxy().config
    journal = tmp_path / "calls"
    with Gateway(("127.0.0.1", 0), {**config, "remaining_s": 60}) as gateway, journal.open("wb") as output:
        gateway.journal = output
        for prompt in (272_000, 272_001):
            usage = {
                "input_tokens": prompt,
                "input_tokens_details": {
                    "cached_tokens": 260_000,
                    "cache_write_tokens": 10_000,
                    "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 7000},
                },
                "output_tokens": 100,
            }
            gateway.record(str(prompt), "start")
            gateway.record(str(prompt), "usage", **response_usage(usage))
            gateway.record(str(prompt), "end", reason=None)
    audit = journal_bill(journal, None, complete=False)
    short = 2000 * 2 + 260000 * 0.1 + 3000 * 2.5 + 7000 * 5 + 100 * 10
    long = 2001 * 4 + 260000 * 0.2 + 3000 * 5 + 7000 * 10 + 100 * 15
    assert audit["observed_usd"] == pytest.approx(factor * (short + long) / 1e6)
    assert audit["long_context_requests"] == 1 and audit["complete"]
    replay = journal_bill(journal, None, complete=False, reprice=codex_plan("codex_code_extract", model, {}))
    assert replay == audit


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-5.4-2026-03-05"])
def test_snapshot_and_alias_both_charge_session_premium(model: str) -> None:
    meter = Meter(codex_plan("codex_code_extract", model, {}))
    bill = meter.charge({"input": 300000, "output": 1000})
    assert bill["cost_usd"] == pytest.approx(1.5225)


def test_renormalization_cannot_replace_a_proxy_bill_or_infer_a_tier_from_turn_totals() -> None:
    provider = Provider("codex_code_extract", {"model": "gpt-5.6-sol"})
    for raw in [
        {"cost_usd": 3.045, "usage": {"input_tokens": 300000, "output_tokens": 1000}},
        {"cost_usd": 3.045, "proxy": {}, "usage": {"input_tokens": 1, "output_tokens": 1}},
    ]:
        assert provider.repriced_output(raw)["cost_usd"] == 3.045
