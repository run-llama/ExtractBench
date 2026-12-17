"""Codex Responses protocol for non-streaming Chat Completions providers."""

from __future__ import annotations

import json
import time
from typing import Any

_SUPPORTED_CODEX_TOOL_NAMES = {"exec_command", "write_stdin"}


def catalog(options: dict[str, Any]) -> dict[str, Any]:
    return {
        "models": [
            {
                "slug": options["model"],
                "display_name": options["display_name"],
                "description": options["description"],
                "default_reasoning_level": "none",
                "supported_reasoning_levels": [],
                "shell_type": "shell_command",
                "visibility": "list",
                "supported_in_api": True,
                "priority": 0,
                "additional_speed_tiers": [],
                "service_tiers": [],
                "availability_nux": {"message": ""},
                "upgrade": None,
                "base_instructions": "",
                "model_messages": {},
                "supports_reasoning_summaries": False,
                "default_reasoning_summary": "none",
                "support_verbosity": False,
                "default_verbosity": "low",
                "apply_patch_tool_type": "freeform",
                "web_search_tool_type": "text_and_image",
                "truncation_policy": {"mode": "tokens", "limit": 10000},
                "supports_parallel_tool_calls": False,
                "supports_image_detail_original": False,
                "context_window": options["context_window"],
                "max_context_window": options["context_window"],
                "comp_hash": options["comp_hash"],
                "effective_context_window_percent": 95,
                "experimental_supported_tools": [],
                "input_modalities": ["text"],
                "supports_search_tool": False,
                "use_responses_lite": False,
                "id": options["model"],
            }
        ]
    }


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(p for p in parts if p)


def _responses_input_to_chat_messages(instructions: str | None, input_items: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})

    if not isinstance(input_items, list):
        if input_items:
            messages.append({"role": "user", "content": str(input_items)})
        return messages

    for item in input_items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "message":
            role = item.get("role")
            if role in ("developer", "system"):
                role = "system"
            elif role not in ("user", "assistant"):
                role = "user"
            messages.append({"role": role, "content": _extract_text(item.get("content"))})
        elif item_type == "function_call":
            call_id = str(item.get("call_id") or item.get("id") or f"call_{len(messages)}")
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": item.get("name") or "",
                                "arguments": item.get("arguments") or "{}",
                            },
                        }
                    ],
                }
            )
        elif item_type == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                    "content": _extract_text(item.get("output") or item.get("content")),
                }
            )

    return messages


def _responses_tools_to_chat_tools(tools: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(tools, list):
        return out
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        if tool.get("name") not in _SUPPORTED_CODEX_TOOL_NAMES:
            continue
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name") or "",
                    "description": tool.get("description") or "",
                    "parameters": parameters,
                },
            }
        )
    return out


def request(body: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    messages = _responses_input_to_chat_messages(body.get("instructions"), body.get("input"))
    tools = _responses_tools_to_chat_tools(body.get("tools"))
    result = {"model": options["model"], "messages": messages, "temperature": 0, **options["parameters"]}
    if len(tools) > 0:
        result.update(tools=tools, tool_choice="auto")
    return result


def counters(usage: dict[str, Any]) -> dict[str, Any]:
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", details.get("cached_input_tokens", usage.get("prompt_cache_hit_tokens", 0)))
    return {
        "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def events(reply: dict[str, Any], model: str, tokens: dict[str, int] | None) -> bytes:
    """Wrap the completed Chat reply in the item and argument events expected by Codex."""
    message = reply["choices"][0]["message"]
    response = {"id": reply.get("id") or f"resp_{time.time_ns()}", "object": "response", "model": model}
    frames: list[bytes] = []

    def emit(kind: str, **fields: Any) -> None:
        data = json.dumps({"type": kind, **fields}, ensure_ascii=False)
        frames.append(f"event: {kind}\ndata: {data}\n\n".encode())

    emit("response.created", response={**response, "status": "in_progress", "output": []})
    items = []
    for index, call in enumerate(message.get("tool_calls") or []):
        call_id = call.get("id") or f"call_{index}"
        function = call["function"]
        item = {
            "id": f"fc_{call_id}",
            "call_id": call_id,
            "type": "function_call",
            "status": "completed",
            "name": function["name"],
            "arguments": function["arguments"],
        }
        emit("response.output_item.added", output_index=index, item={**item, "status": "in_progress", "arguments": ""})
        emit("response.function_call_arguments.delta", output_index=index, item_id=item["id"], delta=item["arguments"])
        emit(
            "response.function_call_arguments.done", output_index=index, item_id=item["id"], arguments=item["arguments"]
        )
        emit("response.output_item.done", output_index=index, item=item)
        items.append(item)
    if len(items) == 0:
        text = message.get("content") or ""
        part = {"type": "output_text", "text": text}
        item = {
            "id": f"msg_{time.time_ns()}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part],
        }
        emit("response.output_item.added", output_index=0, item={**item, "status": "in_progress", "content": []})
        location = {"output_index": 0, "item_id": item["id"], "content_index": 0}
        emit("response.content_part.added", **location, part={**part, "text": ""})
        emit("response.output_text.delta", **location, delta=text)
        emit("response.output_text.done", **location, text=text)
        emit("response.content_part.done", **location, part=part)
        emit("response.output_item.done", output_index=0, item=item)
        items.append(item)
    native = None
    if tokens is not None:
        usage = reply["usage"]
        details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        native = {
            "input_tokens": tokens["input"] + tokens["cached"],
            "output_tokens": tokens["output"],
            "total_tokens": sum(tokens.values()),
            "input_tokens_details": {"cached_tokens": tokens["cached"]},
            "output_tokens_details": {"reasoning_tokens": details.get("reasoning_tokens", 0)},
        }
    emit("response.completed", response={**response, "status": "completed", "output": items, "usage": native})
    return b"".join(frames) + b"data: [DONE]\n\n"
