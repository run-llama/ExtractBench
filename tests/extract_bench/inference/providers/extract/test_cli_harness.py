"""Verify mandatory image and CLI pins without inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="runners extra required")

from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract import cli_harness
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest


@pytest.mark.parametrize("version", ["latest", "^2.1.280", "2.1", "", 2.1])
def test_nonexact_pins_are_rejected(version: Any) -> None:
    with pytest.raises(ProviderConfigError, match="exact version"):
        cli_harness.CliHarness("test", "test", version)


@pytest.mark.parametrize("single_file", [True, False])
def test_cli_pin_overrides_registry_config_without_mutating_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_file: bool,
) -> None:
    from extract_bench.cli import BenchCLI
    from extract_bench.inference import cli as inference_cli
    from extract_bench.test_cases.schema import ExtractTestCase

    source = tmp_path / "doc.png"
    source.write_bytes(b"image")
    source.with_suffix(".test.json").write_text('{"schema":{"type":"object"}}', encoding="utf-8")
    registered = PipelineSpec.model_validate(
        {
            "pipeline_name": "pinned_cli",
            "provider_name": "claude_code_extract",
            "product_type": "extract",
            "config": {"model": "claude-opus-4-8", "harness_version": "2.1.279"},
        }
    )
    case = ExtractTestCase.model_validate(
        {
            "test_id": "doc",
            "group": "test",
            "file_path": source,
            "schema": {"type": "object"},
        }
    )
    captured = []

    def capture(spec: PipelineSpec) -> None:
        captured.append(spec)
        raise ProviderConfigError("stop before inference")

    monkeypatch.setattr(inference_cli, "get_pipeline", lambda name: registered)
    monkeypatch.setattr(inference_cli, "load_test_cases", lambda **kwargs: [case])
    monkeypatch.setattr(inference_cli, "create_provider", capture)
    monkeypatch.setattr("extract_bench.inference.agents.runtime.resolve_image", lambda _: "sha256:fixture")
    inputs = {"file": source} if single_file else {"input_dir": tmp_path}
    assert (
        BenchCLI().run(
            "pinned_cli",
            **inputs,
            output_dir=tmp_path / "output",
            harness_version="2.1.280",
            open_report=False,
        )
        == 1
    )
    assert captured[0].config == {
        "model": "claude-opus-4-8",
        "harness_version": "2.1.280",
    }
    assert registered.config["harness_version"] == "2.1.279"


@pytest.mark.parametrize("override", [{"max_cost_usd": 5}, {"extra_flags": ["--search"]}, {"isolated_image": "custom"}])
def test_reject_unregistered_controls_before_inference(override: dict[str, Any]) -> None:
    from extract_bench.inference.providers.extract.codex_code_extract import CodexCodeExtractProvider

    with pytest.raises(ProviderConfigError, match="Unsupported"):
        CodexCodeExtractProvider("codex_code_extract", override)


def test_missing_installation_fails_before_probe(tmp_path: Path) -> None:
    pipeline = PipelineSpec(pipeline_name="test", provider_name="codex_code_extract", product_type="extract")
    request = InferenceRequest(
        example_id="doc", source_file_path="doc.pdf", product_type="extract", artifact_dir=str(tmp_path)
    )
    with pytest.raises(ProviderConfigError, match="managed installation"):
        cli_harness.CliHarness("codex", "codex", "1.0.0").prepare_attempt(pipeline, request)


def test_failed_probe_preserves_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.inference.agents import runtime

    monkeypatch.setattr(runtime, "resolve_image", lambda _: "digest")
    monkeypatch.setattr(runtime.IsolatedAgent, "probe", lambda *_: "codex-cli 1.2.4")
    pipeline = PipelineSpec(pipeline_name="test", provider_name="codex_code_extract", product_type="extract")
    request = InferenceRequest(
        example_id="doc", source_file_path="doc.pdf", product_type="extract", artifact_dir=str(tmp_path)
    )
    harness = cli_harness.CliHarness("codex", "codex", "1.2.3")
    harness.installation = runtime.Installation("image", "cli", "digest")
    with pytest.raises(ProviderConfigError, match=r"1\.2\.4"):
        harness.prepare_attempt(pipeline, request)
    (receipt,) = (tmp_path / "codex").glob("*.harness.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["version"] == "1.2.4" and saved["requested_version"] == "1.2.3" and "error" in saved


def test_changed_effort_cannot_reuse_a_registered_pipeline_name() -> None:
    from extract_bench.inference.pipelines import get_pipeline
    from extract_bench.inference.providers.registry import create_provider

    pipeline = get_pipeline("codex_code_extract_gpt_5_5_low")
    pipeline.config["reasoning_effort"] = "high"
    with pytest.raises(ProviderConfigError, match="new pipeline name"):
        create_provider(pipeline)
    create_provider(pipeline.model_copy(update={"pipeline_name": "different_effort"}))
