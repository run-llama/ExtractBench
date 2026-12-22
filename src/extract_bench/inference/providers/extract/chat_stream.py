"""Consume one chat completion stream for extraction."""

import gzip
import json
from contextlib import ExitStack
from dataclasses import dataclass
from json import JSONDecodeError
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIError, OpenAI
from openai.types.chat import ChatCompletionChunk, ChatCompletionStreamOptionsParam
from openai.types.completion_usage import CompletionUsage

from extract_bench.inference.agents.chat import wire_frame
from extract_bench.inference.agents.runtime import private_trace, wire_path
from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract.response_json import STREAM_INTERRUPTED

STREAM_USAGE_OPTIONS: ChatCompletionStreamOptionsParam = {"include_usage": True}


@dataclass(frozen=True)
class ChatStreamResult:
    id: str | None
    content: str
    reasoning_content: str
    finish_reason: str
    usage: CompletionUsage | None
    stream_error: str | None

    def evidence(self) -> dict[str, Any]:
        return {
            "reasoning_content": self.reasoning_content or None,
            "stream_error": self.stream_error,
        }


class ChatTrace:
    """One runner attempt. Stream chunks to disk and finalize the answer before parsing."""

    def __init__(self, root: Path, example_id: str, cleanup: ExitStack) -> None:
        self.example_id = example_id
        self.call = uuid4().hex
        self.path = root / "model_responses" / f"{self.call}.response.json"
        self.files = cleanup.enter_context(ExitStack())
        self.wire: gzip.GzipFile | None = None
        self.metadata: dict[str, Any] = {}
        self.failure: OSError | None = None
        self.started = monotonic()

    def record(self, chunk: ChatCompletionChunk, key: str) -> None:
        if self.failure is not None:
            return
        try:
            first = self.wire is None
            if self.wire is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.wire = self.files.enter_context(private_trace(wire_path(self.path)))
                self.metadata = chunk.model_dump(mode="json", exclude={"choices", "usage"}, exclude_unset=True)
            payload = chunk.model_dump_json(exclude_unset=True).encode()
            self.wire.write(
                wire_frame(
                    self.call,
                    "event",
                    payload,
                    (monotonic() - self.started) * 1000,
                    key,
                    example_id=self.example_id if first else None,
                )
            )
            if first:
                # The assembled response may never be written if the worker is interrupted.
                self.wire.flush()
        except OSError as exc:
            # Drain the paid response so the terminal usage is recorded even on disk failure.
            self.failure = exc

    def save(self, result: ChatStreamResult, key: str) -> None:
        try:
            self.files.close()
            if self.failure is not None:
                raise self.failure
            if self.wire is None:
                return
            message = {"role": "assistant", "content": result.content}
            if result.reasoning_content != "":
                message["reasoning_content"] = result.reasoning_content
            response = {
                **self.metadata,
                "id": result.id,
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": result.finish_reason, "message": message}],
                "usage": result.usage.model_dump(mode="json", exclude_unset=True) if result.usage is not None else None,
            }
            data = json.dumps({"example_id": self.example_id, "response": response}, ensure_ascii=False)
            if len(key) > 0 and key in data:
                raise ProviderPermanentError("Refusing to save model response containing an API key")
            tmp = NamedTemporaryFile(dir=self.path.parent, delete=False)
            try:
                with tmp:
                    tmp.write(data.encode())
                Path(tmp.name).replace(self.path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        except OSError as exc:
            raise ProviderPermanentError(f"Could not save model response to {self.path}: {exc}") from exc


def read_chat_stream(
    client: OpenAI, budget: ExecutionBudget, /, *, trace: ChatTrace | None = None, **kwargs: Any
) -> ChatStreamResult:
    """Keep accumulated deltas when a started response loses its connection."""

    content: list[str] = []
    reasoning: list[str] = []
    response_id = None
    finish_reason = None
    usage = None
    stream_error = None
    with client.chat.completions.create(stream=True, **kwargs) as stream:
        try:
            for chunk in stream:
                if trace is not None:
                    trace.record(chunk, client.api_key)
                if response_id is None:
                    response_id = chunk.id or None
                for choice in chunk.choices:
                    if choice.index != 0:
                        continue
                    delta_content: object = choice.delta.content
                    if isinstance(delta_content, str) and delta_content != "":
                        content.append(delta_content)
                    elif isinstance(delta_content, list):
                        # Native Mistral chat carries answer and reasoning text in separate blocks.
                        for part in delta_content:
                            match part:
                                case {"type": "text", "text": str(answer)} if answer != "":
                                    content.append(answer)
                                case {"type": "thinking", "thinking": list(thoughts)}:
                                    for thought in thoughts:
                                        match thought:
                                            case {"type": "text", "text": str(text)} if text != "":
                                                reasoning.append(text)
                    reasoning_delta = getattr(choice.delta, "reasoning_content", None)
                    if reasoning_delta is None:
                        reasoning_delta = getattr(choice.delta, "reasoning", None)
                    if isinstance(reasoning_delta, str) and reasoning_delta != "":
                        reasoning.append(reasoning_delta)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
                # Providers put final usage on the finish chunk or on a
                # subsequent chunk with no choices.
                if chunk.usage is not None and (finish_reason is not None or len(chunk.choices) == 0):
                    usage = chunk.usage
                # The last received frame can contain the bill. Stop reading now and let
                # the provider enforce the deadline after recording that usage.
                try:
                    budget.remaining()
                except TimeoutError:
                    break
        except (APIError, httpx.TransportError, JSONDecodeError) as exc:
            if len(content) == 0 and len(reasoning) == 0 and finish_reason is None and usage is None:
                if isinstance(exc, httpx.TransportError):
                    raise APIConnectionError(
                        message=f"Connection lost before model output: {exc}", request=stream.response.request
                    ) from exc
                raise
            stream_error = str(exc) or type(exc).__name__

    return ChatStreamResult(
        id=response_id,
        content="".join(content),
        reasoning_content="".join(reasoning),
        finish_reason=finish_reason or STREAM_INTERRUPTED,
        usage=usage,
        stream_error=stream_error,
    )
