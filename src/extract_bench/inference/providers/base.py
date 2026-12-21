import asyncio
import concurrent.futures
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from functools import cached_property
from typing import Any

from extract_bench.inference.limits import DEFAULT_POLL_INTERVAL_S
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)


class ProviderError(Exception):
    """Base exception for provider-related failures."""

    def __init__(
        self,
        message: str,
        *,
        debug_payload: dict[str, Any] | None = None,
        job_id: str | None = None,
    ):
        super().__init__(message)
        self.debug_payload = debug_payload
        self.job_id = job_id


class ProviderConfigError(ProviderError):
    """Raised when a provider is misconfigured (missing API keys, bad endpoint, etc.)."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider hits rate limits or quota issues."""


class ProviderTransientError(ProviderError):
    """
    Raised for transient errors that may succeed on retry
    (e.g. network issues, 5xx responses).
    """


class ProviderPermanentError(ProviderError):
    """
    Raised for permanent errors that are not expected to succeed on retry
    (e.g. unsupported file type, invalid request, 4xx errors).
    """


class ProviderTerminalCheckpointError(ProviderPermanentError):
    """A remote checkpoint job is terminal and cannot be resumed.

    This distinct exception replaces mutable invalidation flags on generic
    provider errors.  A harness that resumes remote jobs may retire a matching
    checkpoint only for this explicit terminal signal; other failures retain
    their resume token.  extract-bench itself does not checkpoint, so it treats
    this as any other permanent error; the type is here so a downstream harness
    and the providers it shares with this package agree on the signal.
    """

    def __init__(
        self,
        message: str,
        *,
        debug_payload: dict[str, Any] | None = None,
        job_id: str | None = None,
        remote_terminal_locator: Any | None = None,
        stage_role: str | None = None,
        endpoint: str | None = None,
        intent_id: str | None = None,
        path: str | None = None,
    ) -> None:
        super().__init__(message, debug_payload=debug_payload, job_id=job_id)
        self.remote_terminal_locator = remote_terminal_locator
        self.stage_role = stage_role
        self.endpoint = endpoint
        self.intent_id = intent_id
        self.path = path


class Provider(ABC):
    """Abstract base class for document parsing providers."""

    #: Whether the runner retries a document after a transient or rate-limit error. A provider that
    #: sets this False gets one run per document: an error fails it, and only the run's per-file
    #: timeout limits how long it takes.
    retries_transient_errors: bool = True

    # Polling providers inherit one cadence; subclasses can retain their API's
    # config key or an explicit latency-experiment default.
    _poll_interval_config_key: str = "poll_interval"
    _default_poll_interval_s: float = DEFAULT_POLL_INTERVAL_S

    def __init__(
        self,
        provider_name: str,
        base_config: dict[str, Any] | None = None,
    ):
        """
        Initialize a provider.

        :param provider_name: Name of the provider
        :param base_config: Optional shared configuration dictionary.
            May include provider-specific environment options (e.g. `use_europe`).
        """
        self._provider_name = provider_name
        self._base_config = base_config or {}

    @cached_property
    def _poll_interval(self) -> float:
        """Resolve polling config only for providers that actually use it."""
        value = self._base_config.get(self._poll_interval_config_key)
        if value is None:
            return self._default_poll_interval_s
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ProviderConfigError(f"{self._poll_interval_config_key} must be a number or None") from exc

    @property
    def provider_name(self) -> str:
        """Return the provider name."""
        return self._provider_name

    @property
    def base_config(self) -> dict[str, Any]:
        """Return the base configuration."""
        return self._base_config

    @property
    def credit_rate_usd(self) -> float | None:
        """USD cost per credit. Override in subclasses that charge credits."""
        return None

    @staticmethod
    def run_async_from_sync(coro: Coroutine[Any, Any, Any]) -> Any:
        """
        Run an async coroutine from a synchronous context.

        This helper handles both cases:
        - If there's no running event loop, uses asyncio.run()
        - If there's a running event loop, runs the coroutine in a new thread with a new event loop

        :param coro: The coroutine to run
        :return: The result of the coroutine
        """
        try:
            # Try to get the current event loop
            # If we get here, there's a running loop, so we need to run in a thread
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()
        except RuntimeError:
            # No running event loop, we can use asyncio.run() directly
            return asyncio.run(coro)

    @abstractmethod
    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        """
        Run inference for a single request and return raw results.

        This method should only fetch raw data from the provider API.
        Normalization is handled separately by the normalize() method.

        :param pipeline: Pipeline specification
        :param request: Inference request
        :return: Raw inference result (before normalization)
        :raises ProviderError: For any provider-related failures
        """
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        """
        Normalize raw inference result to produce structured output.

        This method converts the raw API response into a structured
        format (ParseOutput or ExtractOutput) while preserving the
        raw output for potential re-normalization.

        Note: Each provider implementation is product-type specific
        and will return either ParseOutput or ExtractOutput, not both.

        :param raw_result: Raw inference result from run_inference()
        :return: Inference result with both raw and normalized outputs
        :raises ProviderError: For any normalization failures
        """
        raise NotImplementedError("Subclasses must implement this method")

    def recompute_cost(self, raw_output: dict[str, Any]) -> None:  # noqa: B027
        """Re-derive the cost fields in ``raw_output`` from the usage it already
        records, using this provider's current pricing.

        This is the single generic seam the re-normalization path calls for every
        provider (see ``inference/renormalize.py``), so correcting a pricing table
        and re-running ``extract-bench inference renormalize`` re-prices saved runs
        with no fresh (expensive) inference. The call site never names a provider.

        What is irreducibly provider-specific is the rate card -- only this
        provider knows what it charges for a cached token, a cache write, a tool
        container, or a long-context tier -- so the base implementation is a no-op
        and a provider that can re-price overrides this one method. A provider
        whose cost came from an upstream credits field (not tokens we hold) simply
        does not override it and keeps what it recorded.

        Contract for overrides: mutate ``raw_output`` in place, derive everything
        from what is already there (so it works on a saved ``.raw.json``), be
        idempotent, and never call the API. Leave cost untouched when the recorded
        usage is missing -- re-pricing a usage-less artifact would overwrite a real
        number with a zero.
        """
        pass  # noqa: PIE790

    def cancel(self, example_id: str) -> bool:
        """
        Cancel any in-flight inference work for the given ``example_id``.

        Default implementation is a no-op for providers that do not spawn
        external resources (subprocesses, remote jobs) that need explicit
        teardown. Providers that fork subprocesses or hold network handles
        should override this to actually terminate the work — otherwise
        per-file timeouts in the runner will only release the calling
        thread while the underlying work continues to run, racing the
        retry attempt and producing duplicate / zombie processes.

        :param example_id: The ``InferenceRequest.example_id`` for the
            in-flight request that should be cancelled.
        :return: True if a matching in-flight request was found and a
            cancellation signal was issued; False otherwise.
        """
        return False

    def run_inference_normalized(self, pipeline: PipelineSpec, request: InferenceRequest) -> InferenceResult:
        """
        Run inference and normalize in one step (convenience method).

        This is a convenience method that combines run_inference() and
        normalize() for backward compatibility and simple use cases.

        :param pipeline: Pipeline specification
        :param request: Inference request
        :return: Inference result with both raw and normalized outputs
        :raises ProviderError: For any provider-related failures
        """
        raw_result = self.run_inference(pipeline, request)
        return self.normalize(raw_result)
