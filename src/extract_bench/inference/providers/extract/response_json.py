"""Local recovery of values from a single model response."""

import json
import re
from collections.abc import Mapping
from typing import Any

from extract_bench.inference.providers.base import ProviderPermanentError

STREAM_INTERRUPTED = "stream_interrupted"


def _scan_json_structure(s: str) -> tuple[bool, list[str]]:
    """Return (inside_string, stack_of_expected_closers) for a JSON prefix."""
    in_str, stack, _ = _scan_json_structure_detail(s)
    return in_str, stack


def _scan_json_structure_detail(s: str) -> tuple[bool, list[str], int]:
    """As ``_scan_json_structure``, plus where the trailing open string began.

    The third element is the index of the opening quote of the string still
    unterminated at the end of ``s`` (-1 when the prefix does not end inside a
    string). Cutting there discards the half-written value in one step, instead
    of trimming back one comma at a time through a string that may contain
    thousands of them.
    """
    stack: list[str] = []
    in_str = False
    esc = False
    str_start = -1
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                str_start = -1
            continue
        if ch == '"':
            in_str = True
            str_start = i
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]":
            if stack:
                stack.pop()
    return in_str, stack, str_start


def salvage_truncated_json(text: str, max_trims: int = 512) -> Any | None:
    """Best-effort parse of possibly-truncated JSON.

    A vision model that hits ``max_tokens`` returns syntactically incomplete
    JSON (``finish_reason == "length"``). Rather than drop the whole document,
    close the still-open structures — and, if the tail is a half-written
    element, trim back to the last complete one — so the fields that did finish
    still score. Returns ``None`` only when nothing parseable can be recovered.
    """
    s = text.strip()
    if not s:
        return None
    # Strip a leading ```json fence and trailing ``` if present.
    if s.startswith("```"):
        nl = s.find("\n")
        s = s[nl + 1 :] if nl != -1 else s[3:]
        s = s.strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    cur = s
    for _ in range(max_trims):
        cur = cur.rstrip()
        if not cur:
            return None
        in_str, _ = _scan_json_structure(cur)
        c = cur + ('"' if in_str else "")
        c = c.rstrip()
        if not in_str:
            # A trailing number may be cut mid-literal; drop it rather than keep a wrong value.
            c = re.sub(r"[-+.eE\d]*\d[-+.eE\d]*$", "", c).rstrip()
        # Drop a trailing comma or a dangling ``"key":`` (value never arrived).
        if c.endswith(","):
            c = c[:-1].rstrip()
        if c.endswith(":"):
            pos = max(c.rfind(","), c.rfind("{"))
            c = c[: pos + 1] if pos != -1 and c[pos] == "{" else (c[:pos] if pos != -1 else c)
            c = c.rstrip()
        # If dropping the dangling key emptied the last element (now a bare
        # opener) and it was a later array/object element (preceded by a comma),
        # drop that element rather than emit a phantom {} / [].
        if c.endswith("{") or c.endswith("["):
            head = c[:-1].rstrip()
            if head.endswith(","):
                c = head[:-1].rstrip()
        # Recompute the closer stack from the ADJUSTED string so it always matches.
        _, stack = _scan_json_structure(c)
        try:
            return json.loads(c + "".join(reversed(stack)))
        except json.JSONDecodeError:
            body = cur.rstrip().rstrip(",")
            # If the tail is a half-written string, drop it whole. Nibbling back
            # comma by comma through a long truncated string burns the trim
            # budget and gives up on output that is otherwise recoverable.
            in_str_now, _, str_start = _scan_json_structure_detail(body)
            if in_str_now and str_start > 0:
                cur = body[:str_start]
                continue
            comma = body.rfind(",")
            opener = max(body.rfind("{"), body.rfind("["))
            if comma > opener:
                cur = body[:comma]
            elif opener != -1:
                cur = body[: opener + 1]
            else:
                return None
    return None


def prune_excess_depth(value: Any, max_depth: int = 100) -> tuple[Any, int]:
    """Replace containers nested deeper than ``max_depth`` with ``None``.

    A degenerate decode (e.g. a bracket loop) can produce parseable JSON nested
    hundreds of levels deep; pydantic-core's serializer then fails the whole
    document with "Circular reference detected (depth exceeded)" at persist
    time. Real extract schemas are at most a dozen levels deep, so pruning far
    below the serializer's guard loses nothing genuine. Returns the pruned
    value and the number of pruned subtrees.
    """
    pruned = 0

    def rec(v: Any, d: int) -> Any:
        nonlocal pruned
        if isinstance(v, (dict, list)) and d >= max_depth:
            pruned += 1
            return None
        if isinstance(v, dict):
            return {k: rec(x, d + 1) for k, x in v.items()}
        if isinstance(v, list):
            return [rec(x, d + 1) for x in v]
        return v

    return rec(value, 0), pruned


def parse_model_json(
    content: str,
    finish_reason: str | None,
    *,
    original: str | None = None,
    usage: dict[str, Any] | None = None,
    stream_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recover values from one completion without issuing another request."""
    evidence = {
        **(stream_evidence or {}),
        "content": content if original is None else original,
        "finish_reason": finish_reason,
    }
    repaired = False
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        repaired = True
        data = salvage_truncated_json(content)
        if data is None:
            raise ProviderPermanentError(
                "Model returned non-JSON output with no recoverable values", debug_payload={**evidence, "usage": usage}
            ) from exc
    data, deep_pruned = prune_excess_depth(data)
    return {
        **evidence,
        "data": data,
        "json_repaired": repaired,
        "truncated": repaired
        or deep_pruned > 0
        or finish_reason
        in {"error", "length", "model_length", "max_tokens", "MAX_TOKENS", "max_output_tokens", STREAM_INTERRUPTED},
    }
