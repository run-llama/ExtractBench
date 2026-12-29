"""Context-local provider events for callers that persist progress before failure."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from extract_bench.inference.cost_contract import (
    COST_ACCOUNTING,
    COST_ATTEMPT_EVENT,
    COST_COMPONENT_EVENT,
    VENDOR_USAGE_EVENT,
)
from extract_bench.inference.providers.base import ProviderConfigError, ProviderError, ProviderPermanentError

ProviderEventSink = Callable[[str, Mapping[str, Any]], None]
_sink: ContextVar[ProviderEventSink | None] = ContextVar("provider_event_sink", default=None)


class ProviderEventError(ProviderPermanentError):
    """Event persistence failed; repeating paid extraction cannot repair the journal."""


@dataclass
class ProviderEventCapture:
    failure: ProviderEventError | None = None


@contextmanager
def bind_provider_event_sink(sink: ProviderEventSink) -> Iterator[ProviderEventCapture]:
    """Defer sink failures until vendor polling and cancellation have finished.

    Preserve an existing provider error, attaching the first failed event as
    diagnostics. Otherwise fail permanently at the caller boundary so a storage
    error cannot trigger another paid extraction.
    """
    capture = ProviderEventCapture()

    def record(event: str, payload: Mapping[str, Any]) -> None:
        try:
            sink(event, payload)
        except Exception as error:  # noqa: BLE001 - defer arbitrary sink failures until polling finishes
            if capture.failure is None:
                capture.failure = ProviderEventError(
                    f"Provider event {event} could not be persisted: {error}",
                    debug_payload={"provider_event_failure": {"event": event, "payload": dict(payload)}},
                )
                capture.failure.__cause__ = error

    token = _sink.set(record)
    try:
        yield capture
    except BaseException as error:
        if capture.failure is not None:
            error.add_note(str(capture.failure))
            if isinstance(error, ProviderError):
                error.debug_payload = {**(error.debug_payload or {}), **(capture.failure.debug_payload or {})}
        raise
    else:
        if capture.failure is not None:
            raise capture.failure
    finally:
        _sink.reset(token)


@contextmanager
def disallow_callback_billing() -> Iterator[None]:
    """A stage reports its cost by return value. Only the provider can bill the attempt."""
    parent = _sink.get()
    message = "Callbacks must return cost_usd and leave billing to the provider."

    def forward(event: str, payload: Mapping[str, object]) -> None:
        if event in {COST_COMPONENT_EVENT, COST_ATTEMPT_EVENT, VENDOR_USAGE_EVENT}:
            raise ProviderConfigError(message)
        if parent is not None:
            parent(event, payload)

    token = _sink.set(forward)
    try:
        yield
    except ProviderError as error:
        # The runner would interpret a stage's error bill as the whole attempt.
        if error.debug_payload is not None and COST_ACCOUNTING in error.debug_payload:
            raise ProviderConfigError(message) from error
        raise
    finally:
        _sink.reset(token)


def emit_provider_event(event: str, **payload: Any) -> None:
    sink = _sink.get()
    if sink is not None:
        sink(event, payload)
