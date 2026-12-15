import json
from datetime import datetime
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")

from extract_bench.inference.pipelines import get_pipeline  # noqa: E402
from extract_bench.inference.providers.extract import llamaextract_v2_api as module  # noqa: E402
from extract_bench.schemas.pipeline import PipelineSpec  # noqa: E402
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult  # noqa: E402
from extract_bench.schemas.product import ProductType  # noqa: E402


@pytest.mark.parametrize(
    "telemetry",
    [
        {"latency": {"parse_ms": 1000}, "metadata_state_transitions": [{"status": "COMPLETED"}]},
        {},
        {"latency": None, "metadata_state_transitions": None},
    ],
)
def test_poll_retains_optional_service_telemetry(monkeypatch, telemetry):
    provider = module.LlamaExtractV2Provider("llamaextract_v2", {"api_key": "offline"})
    calls = []
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)

    def handler(request):
        calls.append(request)
        assert request.url.params["project_id"] == "project"
        assert set(request.url.params.get_list("expand")) == {
            "metadata",
            "extract_metadata",
            "usage",
            "latency",
            "metadata_state_transitions",
        }
        status = "RUNNING" if len(calls) == 1 else "COMPLETED"
        return httpx.Response(
            200,
            json={
                "status": status,
                "extract_result": {"amount": 12},
                "metadata": {"usage": {"num_pages_extracted": 1}},
                "extract_metadata": {"parse_job_id": "parse-1"},
                "usage": {"extract_credits": 0, "parse_credits": 0},
                **telemetry,
            },
        )

    with httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        result = provider._poll_job(client, "job-1", {"project_id": "project"})
    assert len(calls) == 2
    assert result["latency"] == telemetry.get("latency")
    assert result["metadata_state_transitions"] == telemetry.get("metadata_state_transitions")
    assert result["metadata"]["usage"]["num_pages_extracted"] == 1
    assert result["spawned_parse_job_id"] == "parse-1"
    assert result["data"] == {"amount": 12}
    pipeline = PipelineSpec(
        pipeline_name="fixture", provider_name="llamaextract_v2", product_type=ProductType.EXTRACT, config={}
    )
    raw = RawInferenceResult(
        request=InferenceRequest(example_id="one", source_file_path="one.pdf", product_type=ProductType.EXTRACT),
        pipeline=pipeline,
        pipeline_name="fixture",
        product_type=ProductType.EXTRACT,
        raw_output=result,
        started_at=datetime(2026, 1, 1),
        completed_at=datetime(2026, 1, 1),
        latency_in_ms=0,
    )
    normalized = provider.normalize(raw)
    saved = normalized.model_dump(mode="json")
    assert saved["raw_output"]["latency"] == telemetry.get("latency")
    assert saved["raw_output"]["metadata_state_transitions"] == telemetry.get("metadata_state_transitions")


@pytest.mark.parametrize(
    ("billed_usage", "expected_cost"),
    [
        ({"extract_credits": 800, "parse_credits": 20}, 1.025),
        (None, None),
        ({"extract_credits": 800, "parse_credits": None}, 1.0),
        ({"extract_credits": 0, "parse_credits": 0}, 0.0),
    ],
)
def test_registered_max_request_preserves_billed_model_cost_or_unknown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    billed_usage: dict[str, int | None] | None,
    expected_cost: float | None,
) -> None:
    """Dropping effort or billed usage must not silently price Max as ordinary Plus."""
    pipeline = get_pipeline("llamaextract_agentic_plus_max_effort")
    source = tmp_path / "document.txt"
    source.write_text("A synthetic invoice", encoding="utf-8")
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    submitted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/beta/files":
            return httpx.Response(200, json={"id": "file-1"})
        if request.method == "POST" and request.url.path == "/api/v2/extract":
            submitted.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job-1"})
        assert request.url.path == "/api/v2/extract/job-1"
        usage = billed_usage if "usage" in request.url.params.get_list("expand") else None
        return httpx.Response(
            200,
            json={
                "status": "COMPLETED",
                "extract_result": {"amount": 12},
                "metadata": {"usage": {"num_pages_extracted": 2, "num_pages_billed": 10}},
                "usage": usage,
                "extract_metadata": {"parse_job_id": "parse-1"},
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        module.httpx, "Client", lambda **kwargs: real_client(**kwargs, transport=httpx.MockTransport(handler))
    )
    provider = module.LlamaExtractV2Provider("llamaextract_v2", {"api_key": "offline", **pipeline.config})
    request = InferenceRequest(
        example_id="one",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"amount": {"type": "number"}}},
    )
    raw = provider.run_inference(pipeline, request)
    assert submitted[0]["configuration"]["tier"] == "agentic_plus"
    assert submitted[0]["configuration"]["effort"] == "max"
    normalized = provider.normalize(raw)
    assert normalized.raw_output["usage"] == billed_usage
    assert normalized.raw_output.get("cost_usd") == expected_cost

    # A later read without settled usage must clear an earlier derived charge.
    raw.raw_output["usage"] = None
    repriced = provider.normalize(raw)
    assert repriced.raw_output.get("cost_usd") is None
    assert repriced.raw_output.get("credits_used") is None


@pytest.mark.parametrize(
    ("usage", "expected_cost", "complete", "source"),
    [
        ({"extract_credits": 800, "parse_credits": 20}, 1.025, True, "reported_credits"),
        ({"extract_credits": 800, "parse_credits": None}, 1.0, False, "partial_reported_credits"),
        ({"extract_credits": 0, "parse_credits": 0}, 0.0, True, "reported_credits"),
        (None, 0.1375, True, "page_estimate"),
    ],
)
def test_returned_credits_override_page_estimates_without_filling_missing_charges(
    usage: dict[str, int | None] | None,
    expected_cost: float,
    complete: bool,
    source: str,
) -> None:
    from extract_bench.inference.providers.extract.llamaextract_pricing import apply_pricing_fields

    raw = {
        "usage": usage,
        "metadata": {"usage": {"num_pages_extracted": 2, "num_pages_billed": 6}},
    }
    apply_pricing_fields(raw, {"tier": "agentic"})
    assert raw["cost_usd"] == expected_cost
    assert raw["_cost_complete"] is complete
    assert raw["cost_source"] == source


@pytest.mark.parametrize("id_in_response", [True, False])
def test_reused_parse_bill_is_counted_once_across_extract_jobs(id_in_response: bool) -> None:
    from extract_bench.inference.cost_accounting import AttemptCost
    from extract_bench.inference.events import bind_provider_event_sink

    provider = module.LlamaExtractV2Provider("llamaextract_v2", {"api_key": "offline"})
    response = {
        "status": "COMPLETED",
        "usage": {"extract_credits": 12, "parse_credits": 8},
        "extract_metadata": {"parse_job_id": "parse-shared"} if id_in_response else {},
    }
    accounting = AttemptCost()
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response)),
            base_url="https://example.test",
        ) as client,
        bind_provider_event_sink(accounting.observe),
    ):
        for job in ("extract-one", "extract-two"):
            provider._poll_job(client, job, {}, parse_job_id=None if id_in_response else "parse-shared")
    assert accounting.known_cost_usd == pytest.approx(0.04)
    assert len(accounting.components) == 3


@pytest.mark.parametrize(
    ("effort_config", "billed_pages", "late_credits", "expected_cost"),
    [
        pytest.param({}, 6, None, 0.4, id="fixed-rate"),
        pytest.param({"effort": "max"}, 6, None, None, id="max-effort"),
        pytest.param({}, None, None, None, id="unreported-billed-pages"),
        pytest.param({"effort": "max"}, 6, 800, 1.025, id="late-max-overage"),
    ],
)
def test_runner_uses_late_extract_charge_before_estimating_fixed_rates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    effort_config: dict[str, str],
    billed_pages: int | None,
    late_credits: int | None,
    expected_cost: float | None,
) -> None:
    from extract_bench.evaluation.stats import build_operational_stats
    from extract_bench.inference.cost_contract import COST_COMPLETE, COST_IS_ESTIMATE, COST_USD
    from extract_bench.inference.runner import InferenceRunner

    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    refreshes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes
        if request.url.path == "/api/v1/beta/files":
            return httpx.Response(200, json={"id": "file-1"})
        if request.method == "POST" and request.url.path == "/api/v2/extract":
            return httpx.Response(200, json={"id": "job-1"})
        assert request.method == "GET" and request.url.path == "/api/v2/extract/job-1"
        if request.url.params.get_list("expand") == ["usage"]:
            refreshes += 1
            if refreshes == 1:
                raise httpx.ReadTimeout("Billing temporarily unavailable")
            return httpx.Response(200, json={"usage": {"extract_credits": late_credits, "parse_credits": None}})
        return httpx.Response(
            200,
            json={
                "status": "COMPLETED",
                "extract_result": {"amount": 12},
                "metadata": {"usage": {"num_pages_extracted": 2, "num_pages_billed": billed_pages}},
                "usage": {"extract_credits": None, "parse_credits": 20},
                "extract_metadata": {"parse_job_id": "parse-1"},
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        module.httpx, "Client", lambda **kwargs: real_client(**kwargs, transport=httpx.MockTransport(handler))
    )
    source = tmp_path / "document.txt"
    source.write_text("A synthetic invoice", encoding="utf-8")
    request = InferenceRequest(
        example_id="one",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"amount": {"type": "number"}}},
    )
    config = {"tier": "agentic_plus", **effort_config}
    pipeline = PipelineSpec(
        pipeline_name="fixture", provider_name="llamaextract_v2", product_type=ProductType.EXTRACT, config=config
    )
    provider = module.LlamaExtractV2Provider("llamaextract_v2", {"api_key": "offline"})
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path / "output", use_rich=False)
    try:
        raw = runner._run_provider_inference(request)
        stats = {stat.name: stat.value for stat in build_operational_stats(provider.normalize(raw))}
    finally:
        runner.shutdown()

    if late_credits is not None:
        assert refreshes == 2
        assert raw.raw_output["data"] == {"amount": 12}
        assert raw.completed_at == datetime.fromisoformat(raw.raw_output["poll_completed_at"])
    assert stats[COST_COMPLETE] == float(expected_cost is not None)
    if expected_cost is None:
        assert COST_USD not in stats
        assert COST_IS_ESTIMATE not in stats
    else:
        assert stats[COST_USD] == pytest.approx(expected_cost)
        if late_credits is None:
            assert stats[COST_IS_ESTIMATE] == 1
        else:
            assert COST_IS_ESTIMATE not in stats


def test_supplied_parse_does_not_wait_for_separately_billed_credits() -> None:
    provider = module.LlamaExtractV2Provider("llamaextract_v2", {"api_key": "offline"})

    def handler(request: httpx.Request) -> httpx.Response:
        assert "metadata" in request.url.params.get_list("expand")
        return httpx.Response(200, json={"status": "COMPLETED", "usage": {"extract_credits": 0}})

    with httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        result = provider._poll_job(client, "job-1", {}, parse_job_id="parse-shared")
    assert result["usage"] == {"extract_credits": 0}
