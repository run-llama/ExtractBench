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
            isolated_image="fixture",
            open_report=False,
        )
        == 1
    )
    assert captured[0].config == {
        "model": "claude-opus-4-8",
        "harness_version": "2.1.280",
        "isolated_image": "sha256:fixture",
    }
    assert registered.config["harness_version"] == "2.1.279"


@pytest.mark.parametrize(("image", "version"), [(None, "1.0.0"), ("fixture", None), (None, None)])
def test_missing_pin_fails_before_probe(image: str | None, version: str | None, tmp_path: Path) -> None:
    pipeline = PipelineSpec(pipeline_name="test", provider_name="codex_code_extract", product_type="extract")
    request = InferenceRequest(
        example_id="doc", source_file_path="doc.pdf", product_type="extract", artifact_dir=str(tmp_path)
    )
    with pytest.raises(ProviderConfigError, match="--isolated_image"):
        cli_harness.CliHarness("codex", "codex", version).prepare_attempt(pipeline, request, image)


def test_failed_probe_preserves_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.inference.agents import runtime

    monkeypatch.setattr(runtime, "resolve_image", lambda _: "digest")
    monkeypatch.setattr(runtime.IsolatedAgent, "probe", lambda *_: "codex-cli 1.2.4")
    pipeline = PipelineSpec(pipeline_name="test", provider_name="codex_code_extract", product_type="extract")
    request = InferenceRequest(
        example_id="doc", source_file_path="doc.pdf", product_type="extract", artifact_dir=str(tmp_path)
    )
    with pytest.raises(ProviderConfigError, match="1.2.4"):
        cli_harness.CliHarness("codex", "codex", "1.2.3").prepare_attempt(pipeline, request, "image")
    (receipt,) = (tmp_path / "codex").glob("*.harness.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["version"] == "1.2.4" and saved["requested_version"] == "1.2.3" and "error" in saved
