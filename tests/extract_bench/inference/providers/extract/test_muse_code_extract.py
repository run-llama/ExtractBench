"""Muse Code extraction: per-call pricing tiers, the effort that reaches the CLI, and the version probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pypdf", reason="runners extra required")

from extract_bench.inference.agents.runtime import BASE_URL
from extract_bench.inference.pipelines import get_pipeline, list_pipelines
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract.muse_code_extract import (
    MuseCodeExtractProvider,
    _call_usages_from_export,
)
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest

MUSE_PIPELINES = sorted(name for name in list_pipelines() if get_pipeline(name).provider_name == "muse_code_extract")


@pytest.fixture(autouse=True)
def meta_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_API_KEY", "test-key")


def _usage_record(input_tokens: int, cached: int, output: int) -> dict:
    return {
        "envelope": {
            "payload": {
                "event": {
                    "kind": "goal_usage_attribution",
                    "record": {
                        "usage_family": "provider",
                        "quantity": {
                            "unit": "tokens",
                            "input_tokens": input_tokens,
                            "cached_tokens": cached,
                            "output_tokens": output,
                            "reasoning_tokens": 0,
                        },
                    },
                }
            }
        }
    }


def _lines(*calls: tuple[int, int, int]) -> list[str]:
    export = {"events": [_usage_record(*call) for call in calls]}
    return [json.dumps({"payload_type": "bench.muse_call_usage", "calls": _call_usages_from_export(export)})]


def test_each_ember_1_0_call_is_priced_in_its_own_tier() -> None:
    """Pricing by the session total would bill every call at the long-context rates once the run passes 200K
    input tokens; a call over 200K must take the long rates and the others the short ones."""
    provider = MuseCodeExtractProvider("muse_code_extract", {"model": "muse-ember-1.0"})
    lines = _lines((150_000, 100_000, 1_000), (150_000, 140_000, 1_000), (250_000, 200_000, 2_000), (20_000, 0, 300))

    usage, observed, complete = provider._usage_accounting(lines)

    short = ((50_000 + 10_000 + 20_000) * 0.10 + 240_000 * 0.004 + 2_300 * 0.50) / 1_000_000
    long = (50_000 * 0.30 + 200_000 * 0.012 + 2_000 * 1.50) / 1_000_000
    assert (usage["calls"], observed, complete) == (4, True, True)
    assert provider._estimate_cost_usd(usage) == pytest.approx(short + long)


def test_ember_1_1_bills_an_over_200k_call_at_the_flat_rate() -> None:
    """Ember 1.1 has one rate at every prompt length; carrying Ember 1.0's 3x tier over would triple the cost."""
    provider = MuseCodeExtractProvider("muse_code_extract", {"model": "muse-ember-1.1"})

    usage, _, _ = provider._usage_accounting(_lines((250_000, 200_000, 2_000)))

    assert provider._estimate_cost_usd(usage) == pytest.approx((50_000 * 0.07 + 200_000 * 0.002 + 2_000 * 0.35) / 1e6)


def test_a_failed_usage_export_leaves_the_cost_incomplete() -> None:
    """Without the export the cost is unknown; reporting the zero tokens seen as a complete $0 would hide that."""
    provider = MuseCodeExtractProvider("muse_code_extract", {"model": "muse-ember-1.1"})
    lines = [json.dumps({"payload_type": "bench.muse_call_usage", "error": "export failed"})]

    _, observed, complete = provider._usage_accounting(lines)

    assert (observed, complete) == (False, False)


@pytest.mark.parametrize("name", MUSE_PIPELINES)
def test_each_pipeline_runs_the_model_and_effort_in_its_name(name: str, tmp_path: Path) -> None:
    """The leaderboard labels a row by the pipeline name, so a name that disagrees with the config, or an effort
    that never reaches the CLI, publishes a result under the wrong reasoning level."""
    spec = get_pipeline(name)
    model, effort = spec.config["model"], spec.config["reasoning_effort"]
    assert (
        name == f"muse_code_extract_{model.removeprefix('muse-').replace('-', '_').replace('.', '_')}_{effort}_evidence"
    )

    provider = MuseCodeExtractProvider(spec.provider_name, spec.config)
    cmd = provider._build_cmd(workdir=tmp_path, last_message_path=tmp_path / "last.txt")

    assert cmd[cmd.index("--model") + 1] == model
    assert cmd[cmd.index("--reasoning-effort") + 1] == effort
    assert "--disable-web-tools" in cmd


def test_isolated_muse_resolves_max_effort_without_a_catalog_endpoint(tmp_path: Path) -> None:
    spec = get_pipeline("muse_code_extract_ember_1_1_max_evidence")
    provider = MuseCodeExtractProvider(spec.provider_name, {**spec.config, "isolated_image": "fixture"})
    cmd = provider._build_cmd(workdir=tmp_path, last_message_path=tmp_path / "last.txt")
    settings = dict(cmd[i + 1].split("=", 1) for i, arg in enumerate(cmd) if arg == "-c")

    (model,) = json.loads(settings["model_catalog"])
    assert model["model_id"] == spec.config["model"]
    assert spec.config["reasoning_effort"] in {v["tier"] for v in model["reasoning_effort_variants"]}
    assert json.loads(settings["endpoint_transport"]) == {"base_url": BASE_URL, "auth": "bearer"}


def test_version_probe_reads_muse_output_and_enforces_the_pin(tmp_path: Path) -> None:
    """The probe must accept ``muse --version`` output (Codex's pattern rejects it), run Muse rather than Codex,
    and keep the CLI from updating itself mid-benchmark."""
    executable = tmp_path / "muse"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert os.environ['MUSE_NO_AUTO_UPDATE'] == '1'\n"
        "assert sys.argv[1:] == ['--version']\n"
        "print('Muse Code 1.4.28 (1.4.28-R10562.1)')\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    config = {"muse_bin": str(executable), "harness_version": "1.4.28"}
    provider = MuseCodeExtractProvider("muse_code_extract", config)
    pipeline = PipelineSpec.model_validate(
        {"pipeline_name": "t", "provider_name": "muse_code_extract", "product_type": "extract", "config": config}
    )
    request = InferenceRequest.model_validate(
        {
            "example_id": "doc",
            "source_file_path": str(tmp_path / "doc.pdf"),
            "product_type": "extract",
            "schema_override": {"type": "object"},
        }
    )

    assert provider._harness.prepare(pipeline, request)["version"] == "1.4.28"

    provider._harness.version = "1.4.14"
    with pytest.raises(ProviderConfigError, match="version mismatch"):
        provider._harness.prepare(pipeline, request)
