"""Consume one chat completion stream for extraction."""

from dataclasses import dataclass
from json import JSONDecodeError
from typing import Any

import httpx
from openai import APIConnectionError, APIError, OpenAI
from openai.types.chat import ChatCompletionStreamOptionsParam
from openai.types.completion_usage import CompletionUsage

from extract_bench.inference.limits import ExecutionBudget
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


def read_chat_stream(client: OpenAI, budget: ExecutionBudget, /, **kwargs: Any) -> ChatStreamResult:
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
                budget.remaining()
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
