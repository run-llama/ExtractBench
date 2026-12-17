import functools
import importlib
from collections.abc import Callable

from extract_bench.inference.providers.base import Provider, ProviderConfigError
from extract_bench.schemas.pipeline import PipelineSpec

_PROVIDER_REGISTRY: dict[str, type[Provider]] = {}

_BUILTIN_PROVIDER_PACKAGES = ("extract", "layoutdet", "parse")


@functools.cache
def load_builtin_providers() -> None:
    """Register built-in providers on first use, keeping helper imports free of SDKs.

    Successful loading is cached so unavailable optional SDKs are not retried on
    every factory call. Individual provider modules retain import-time registration.
    """
    for package in _BUILTIN_PROVIDER_PACKAGES:
        importlib.import_module(f"extract_bench.inference.providers.{package}").load_providers()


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


def create_provider(pipeline: PipelineSpec) -> Provider:
    """
    Instantiate a Provider for the given PipelineSpec.

    :param pipeline: PipelineSpec with provider, product_type, and config
    :return: Concrete Provider instance
    :raises ProviderConfigError: If provider is not registered
    """
    load_builtin_providers()
    provider_name = pipeline.provider_name
    provider_cls = _PROVIDER_REGISTRY.get(provider_name)
    if provider_cls is None:
        raise ProviderConfigError(f"No provider registered for '{provider_name}'")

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
