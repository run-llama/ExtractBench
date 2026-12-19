"""Registration stays lazy across the extension, helper and provider-factory seams."""

import subprocess
import sys
import textwrap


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
