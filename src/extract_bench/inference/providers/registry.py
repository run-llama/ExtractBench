from collections.abc import Callable, Iterable
from importlib.util import find_spec
from pathlib import Path

from extract_bench.inference.providers.base import Provider, ProviderConfigError
from extract_bench.inference.providers.extract import PROVIDER_EXTRAS, load_providers
from extract_bench.schemas.pipeline import PipelineSpec

_PROVIDER_REGISTRY: dict[str, type[Provider]] = {}


def register_provider(provider_name: str) -> Callable[[type[Provider]], type[Provider]]:
    """
    Decorator to register a Provider class for a given vendor.

    Example:

        @register_provider("llama")
        class LlamaProvider(Provider):
            ...

    Then later:

        provider = create_provider(pipeline_spec)
    """

    def decorator(cls: type[Provider]) -> type[Provider]:
        if provider_name in _PROVIDER_REGISTRY:
            raise ValueError(f"Provider already registered for '{provider_name}'")
        _PROVIDER_REGISTRY[provider_name] = cls
        return cls

    return decorator


def unavailable_provider_error(provider_name: str, *, missing_module: str | None = None) -> ProviderConfigError:
    extra = PROVIDER_EXTRAS.get(provider_name)
    if extra is None:
        return ProviderConfigError(f"No provider registered for '{provider_name}'")
    message = f"Missing module {missing_module!r}. " if missing_module is not None else ""
    return ProviderConfigError(
        f'{message}Install the provider dependencies with pip install "llama-extract-bench[{extra}]"'
    )


def check_run_dependencies(
    provider: Provider,
    pipeline: PipelineSpec,
    inputs: Iterable[Path],
    *,
    max_concurrent_pages: int | None,
) -> None:
    """Check optional imports needed by this run before scheduling any documents."""
    if pipeline.provider_name not in PROVIDER_EXTRAS:
        return
    required = []
    if max_concurrent_pages is not None:
        required.append("pypdf")
    if provider.PAGE_DPI is not None and any(path.suffix.lower() == ".pdf" for path in inputs):
        required.append("pdf2image")
    if pipeline.config.get("input_mode") == "parsed_text":
        required.append("llama_cloud")
    for module in required:
        if find_spec(module) is None:
            raise unavailable_provider_error(pipeline.provider_name, missing_module=module)


def create_provider(pipeline: PipelineSpec) -> Provider:
    """
    Instantiate a Provider for the given PipelineSpec.

    :param pipeline: PipelineSpec with provider, product_type, and config
    :return: Concrete Provider instance
    :raises ProviderConfigError: If provider is not registered
    """
    load_providers()
    provider_name = pipeline.provider_name
    provider_cls = _PROVIDER_REGISTRY.get(provider_name)
    if provider_cls is None:
        raise unavailable_provider_error(provider_name)

    from extract_bench.inference.pipelines import get_pipeline, list_pipelines
    from extract_bench.inference.providers.extract.cli_harness import AGENTS, HARNESS_VERSION

    if provider_name in AGENTS and pipeline.pipeline_name in list_pipelines():
        registered = get_pipeline(pipeline.pipeline_name)
        variant = dict(pipeline.config)
        variant.pop(HARNESS_VERSION, None)
        variant.pop("api_key", None)
        if registered.provider_name != provider_name or registered.config != variant:
            raise ProviderConfigError("Register a new pipeline name for different coding-agent settings")

    return provider_cls(
        provider_name=provider_name,
        base_config=pipeline.config,
    )
