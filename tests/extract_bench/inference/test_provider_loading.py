"""Registration stays lazy across the extension, helper and provider-factory seams."""

import subprocess
import sys
import textwrap
from importlib.metadata import metadata
from pathlib import Path

import pytest

from extract_bench.inference.cli import InferenceCLI
from extract_bench.inference.pipelines.extract import register_extract_pipelines
from extract_bench.inference.providers import registry
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract import PROVIDER_EXTRAS
from extract_bench.schemas.pipeline import PipelineSpec


def test_unavailable_builtin_recommends_its_install_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    registry.load_providers()
    monkeypatch.delitem(registry._PROVIDER_REGISTRY, "deepseek_pdf_extract", raising=False)
    pipeline = PipelineSpec(
        pipeline_name="missing_sdk",
        provider_name="deepseek_pdf_extract",
        product_type="extract",
        config={},
    )
    with pytest.raises(ProviderConfigError) as error:
        registry.create_provider(pipeline)
    assert 'pip install "llama-extract-bench[deepseek]"' in str(error.value)


@pytest.mark.parametrize(("missing", "page_limit"), [("pdf2image", None), ("pypdf", 10)])
def test_missing_pdf_dependency_reports_install_before_scheduling(
    missing: str,
    page_limit: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NUEXTRACT3_SERVER_URL", "https://example.invalid")
    monkeypatch.setitem(sys.modules, missing, None)
    (tmp_path / "doc.pdf").touch()
    (tmp_path / "doc.test.json").write_text(
        '{"data_schema":{"type":"object","properties":{"a":{"type":"string"}}},'
        '"expected_output":{"a":"test"},"test_rules":[]}',
        encoding="utf-8",
    )
    status = InferenceCLI().run(
        "nuextract3_extract",
        input_dir=tmp_path,
        output_dir=tmp_path,
        max_concurrent_pages=page_limit,
        force_exit_on_completion=False,
    )
    assert status == 1
    error = capsys.readouterr().err
    assert missing in error
    assert 'pip install "llama-extract-bench[nuextract3]"' in error
    assert not (tmp_path / "nuextract3_extract" / "_submission_order.json").exists()


def test_every_builtin_provider_has_a_published_install_extra() -> None:
    pipelines: list[PipelineSpec] = []
    register_extract_pipelines(pipelines.append)
    providers = {pipeline.provider_name for pipeline in pipelines}
    assert providers == PROVIDER_EXTRAS.keys()
    published = metadata("llama-extract-bench").get_all("Provides-Extra", [])
    assert set(PROVIDER_EXTRAS.values()) <= set(published)


def test_helpers_do_not_load_providers_and_factory_loads_builtins_once() -> None:
    """Catch eager SDK imports, missing factory registration and repeated missing-SDK imports."""
    probe = textwrap.dedent(
        """
        import importlib
        import sys
        from unittest.mock import patch

        import extract_bench.extensions
        from extract_bench.inference.providers import extract
        from extract_bench.inference.providers.registry import create_provider
        from extract_bench.schemas.pipeline import PipelineSpec

        implementation_modules = {
            f"{extract.__name__}.{module}"
            for module in extract._PROVIDER_MODULES
        }
        loaded = sorted(implementation_modules.intersection(sys.modules))
        assert loaded == [], loaded

        pipeline = PipelineSpec(
            pipeline_name="lazy_registration_probe",
            provider_name="azure_content_understanding",
            product_type="extract",
            config={"api_key": "test", "endpoint": "https://example.invalid"},
        )
        with patch(
            "extract_bench.inference.providers.extract.importlib.import_module",
            wraps=importlib.import_module,
        ) as imports:
            provider = create_provider(pipeline)
            assert type(provider).__name__ == "AzureContentUnderstandingProvider"
            first_load_calls = imports.call_count
            assert first_load_calls > 0
            assert type(create_provider(pipeline)) is type(provider)
            assert imports.call_count == first_load_calls
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
