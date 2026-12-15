from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace

import pytest


@pytest.fixture
def chat_stream() -> Callable[[SimpleNamespace], AbstractContextManager[tuple[SimpleNamespace, ...]]]:
    """Adapt existing completion fixtures to one terminal SSE chunk."""

    def from_completion(response: SimpleNamespace) -> AbstractContextManager[tuple[SimpleNamespace, ...]]:
        chunk = SimpleNamespace(
            id=getattr(response, "id", None),
            choices=[
                SimpleNamespace(index=0, delta=choice.message, finish_reason=choice.finish_reason)
                for choice in response.choices
            ],
            usage=getattr(response, "usage", None),
        )
        return nullcontext((chunk,))

    return from_completion
